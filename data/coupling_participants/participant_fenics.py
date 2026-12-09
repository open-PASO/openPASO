"""FEniCSx (dolfinx) participant for the openPASO `couple` driver.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

Physics: steady conduction  -div(K grad T) = F_SRC  on one 2-D subdomain:
the mesh your solve builds (a box, a box with cells removed, joined boxes).
The problem's data come from config.json alone (no value of the problem is
in this file); the interface config.json declares may bend (IFACE_SEGMENTS),
and the outer data (config.json "outer") say which outer edges are held, and
at what: your solve holds exactly those.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import dolfinx                # the MODULE, for dolfinx.log.set_log_level(...): `from dolfinx
                              # import fem` alone leaves `dolfinx` undefined
import ufl
from dolfinx import default_scalar_type, fem, mesh as dmesh
from dolfinx.fem import petsc as _fp
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
#    As shipped this is the LEFT / Dirichlet side; the payload that served
#    this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import T, export flux) | "neumann"
PARTNER   = "right"       # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 46, 26        # SETTING: this subdomain's OWN mesh (config.json's nx, ny set it per level)
T_INIT    = 310.0         # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides NX, NY, DEGREE and names the level; the per-level
#    dumps below carry that level so the coarse levels survive the fine ones.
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
    raise SystemExit(f"DEGREE {DEGREE}: served: 1, 2")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is the
#    one reader: each datum under the problem file's key, in its form; a datum this contract needs that config.json does
#    not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the box x0 .. y1), K
#    (k, one number for the whole side), F_SRC (source_expr as a function of NumPy arrays x, y returning one array of
#    their shape) and T_OUTER (outer, read in its form by the outer-data block below). F_SRC enters a FEniCSx
#    form interpolated, f_h.interpolate(lambda X: F_SRC(X[0], X[1])) then f_h * v * dx, or called on the components
#    of ufl.SpatialCoordinate, on which it returns the source as a UFL expression (the sentence that ends this
#    block). The interface is config.json's own declaration (the block below). A DOMAIN STATED BY "regions" (a union of
#    boxes, k and the source per region) is read too: X0 .. Y1 are then the box around the union, which your mesh fills
#    less what no region holds, and K and F_SRC give each region's own k and source at a point (Regional;
#    openpaso_interface.coefficient_at reads the same: the first declared box that holds the point). Take them per
#    cell, k at each cell's midpoint and the source on each region's own cells, since a point on a face two regions
#    share belongs to the first of them; the interface file takes each cell's k by its centroid.
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
_cfg_all = _cfg   # config.json and OPENPASO_CONFIG_JSON, read and checked by the level rule above
from openpaso_interface import problem_data      # the one reader of the problem's data
try:
    _D = problem_data(_cfg_all, need=("box", "k", "source_expr", "outer"), regions=True)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, F_SRC, T_OUTER = _D["k"], _D["source"], _cfg_all.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge of its box (box_edge: IFACE_AXIS
#    and IFACE_X below), or on a chain of axis-parallel straight legs (IFACE_SEGMENTS: a bent interface, or part of
#    an edge), each ("x"|"y", position, from, to) in the declared order; both sides declare the SAME legs in the SAME
#    order, and the exchange is matched by distance along them (iface_dofs are then every boundary dof on the legs,
#    y_if their (x, y)). NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It
#    reads no imports.json and writes no exports.json and no interface file; its export self-check does not apply and
#    prints NO_INTERFACE in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every
#    other self-check runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg_all)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X, IFACE_SEGMENTS = "x", None, ()   # a coupled side's interface: one whole edge, or its legs
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg_all.get("print_digits"))
        IFACE_AXIS = "xy"[_ax]
    except ValueError as _e_edge:
        if not all(_p.get("kind") == "segment" and _p.get("axis") in (0, 1) for _p in _GAMMA["pieces"]):
            raise SystemExit(f"{_e_edge}, and not a chain of axis-parallel straight legs either (the two forms this "
                             f"contract couples on). Nothing was solved")
        from openpaso_interface import coord_tol   # the legs lie in this side's box (the shape inside it)
        _tb = coord_tol(_cfg_all.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
        _out = [_q for _p in _GAMMA["pieces"] for _q in (_p["p0"], _p["p1"])
                if not (X0 - _tb <= _q[0] <= X1 + _tb and Y0 - _tb <= _q[1] <= Y1 + _tb)]
        if _out:
            raise SystemExit(f"{_e_edge}; as a chain of legs it leaves this side's box [{X0:g}, {X1:g}] x [{Y0:g}, "
                             f"{Y1:g}] at {tuple(_out[0])}: the interface lies on this side. Nothing was solved")
        IFACE_SEGMENTS = tuple(("xy"[_p["axis"]], float(_p["value"]), float(_p["p0"][1 - _p["axis"]]),
                                float(_p["p1"][1 - _p["axis"]])) for _p in _GAMMA["pieces"])
AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
OUTER_X = S = None                         # a straight interface's opposite face and normal (coupled only)
if IFACE_X is not None:
    OUTER_X = LO if abs(IFACE_X - HI) < abs(IFACE_X - LO) else HI
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S * e_AX

# ── THE OUTER DATA (served) ─ keep this block. config.json "outer" (T_OUTER) in the problem file's form: a
#    number or an expression in x and y holds every outer edge of this side, its box's edges less the interface; per
#    edge {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (OUTER_PIECES, the names left, right, bottom, top) to a function of (x, y), or
#    to None where the edge is natural; an edge the per-edge data do not name stops this script, it is never guessed.
#    Your solve holds exactly the edges OUTER holds, each at its data (outer_dofs: every dof it holds).
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg_all.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items())
      + " (from config.json)")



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
    """imports.json is {partner_name: InterfaceData}; `{}` on iteration 1,
    so the caller must fall back to an initial guess. InterfaceData is the partner's exports.json block: "coordinates" (its interface nodes), "values" and
    "normal_fluxes" (one row per node), "degree" and "cells" (node index lists into "coordinates", VTK order:
    a degree-2 cell [end, end, middle]; the cells tile the interface from its first node to its last)."""
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        return _partner_block(json.loads(p.read_text()))
    except json.JSONDecodeError:
        return None


from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL_IF = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares


def arc_length(pts):
    """Distance along the interface, from its start, for each point of `pts` (an (n, 2) array).

    A single coordinate is not monotone along a BENT interface's legs; with IFACE_SEGMENTS empty
    this is the coordinate along the straight line."""
    pts = np.atleast_2d(np.asarray(pts, float))
    if not IFACE_SEGMENTS:
        return pts[:, AL]
    s_out = np.full(len(pts), np.nan)
    base = 0.0
    for axis, pos, a, b in IFACE_SEGMENTS:
        ax = 0 if axis == "x" else 1
        al = 1 - ax
        lo, hi = (a, b) if a <= b else (b, a)
        on = ((np.abs(pts[:, ax] - pos) < TOL_IF) & (pts[:, al] >= lo - TOL_IF)
              & (pts[:, al] <= hi + TOL_IF) & np.isnan(s_out))
        s_out[on] = base + np.abs(pts[on, al] - a)
        base += abs(b - a)
    return np.where(np.isnan(s_out), 0.0, s_out)


def sample(imp, key, fallback, where, cells):
    """The partner's samples at THIS side's interface points (the driver does no interpolation):
    `where` is the coordinate along a straight interface, or the (n, 2) POINTS of a bent one,
    matched by distance along IFACE_SEGMENTS; `cells` this side's interface cells, the partner's its own."""
    where = np.asarray(where, float)
    bent = where.ndim == 2
    n = len(where)
    if not imp or not imp.get("coordinates"):
        return np.full(n, float(fallback))
    pc = np.atleast_2d(np.asarray(imp["coordinates"], float))
    ys = arc_length(pc) if bent else pc[:, AL]
    target = arc_length(where) if bent else where
    vs = np.asarray(imp.get(key, []), float).ravel()
    if vs.size != ys.size:
        return np.full(n, float(fallback))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(target, ys, vs, DEGREE, imp["degree"], key == "values", cells, imp["cells"]),
                      float)


def _vtk_cells(V):
    """V's cells in VTK order (vtk_permutation of its basix element's reference points), as rows of
    V.tabulate_dof_coordinates()."""
    from openpaso_interface import vtk_permutation
    p = vtk_permutation(V.element.basix_element.points.tolist())
    return [[int(c[i]) for i in p] for c in np.asarray(V.dofmap.list)]


def _facet_cells(V, facets, rows):
    """The facets `facets` of V's mesh as VTK line cells, each dof as rows[dof] (its position in this side's
    interface list): a facet's closure dofs in V's basix element list its two vertices before its midpoint,
    VTK's [end0, end1(, mid)]."""
    msh = V.mesh
    td = msh.topology.dim
    msh.topology.create_connectivity(td - 1, td)
    msh.topology.create_connectivity(td, td - 1)
    f2c, c2f = msh.topology.connectivity(td - 1, td), msh.topology.connectivity(td, td - 1)
    out = []
    for f in facets:
        c = int(f2c.links(f)[0])
        loc = V.element.basix_element.entity_closure_dofs[td - 1][int(np.flatnonzero(c2f.links(c) == f)[0])]
        out.append([rows[int(V.dofmap.cell_dofs(c)[i])] for i in loc])
    return out


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO)

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE (1: triangles, 2: quadrilaterals), K, F_SRC, OUTER, FACE_OF, TOL_IF,
#   COUPLED and IFACE_X.
# Leaves:
#   `V`  a FunctionSpace, the Lagrange space of DEGREE on the box's mesh: the served lines read its dofs and where
#     they sit.
#   `v`  the test function of V: the Neumann role's lines add the partner's flux with it.
#   `a`  the bilinear form of conduction with K, a UFL form with no condition in it.
#   `L_vol`  the linear form of the source alone, in v: the served lines start the load from it, and the recovery
#     subtracts it.
#   `bcs`  a list of dirichletbc holding OUTER's data on exactly the dofs of the edges OUTER holds: the Dirichlet
#     role's lines append the interface's, and the served lines read which dofs it holds, at which values.
#   `ds_if`  a Measure over exactly the interface facets (over no facet with no interface): the Neumann role's lines
#     integrate the partner's flux with it.
#   `xy`  the coordinates of V's dofs, one row (x, y, z) per dof, in dof order: the served lines write the field at
#     them.
#   `outer_dofs`  an integer array of the dofs of the edges OUTER holds.
# The lines after it stop when this side's nodes do not cover the declared interface from end to end, once, or when a
# node is held or free otherwise than the data say, or held at another value than the outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1))
if DEGREE == 2:                     # Q2: quadrilaterals, degree 2
    domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                    [NX, NY], dmesh.CellType.quadrilateral)
    V = fem.functionspace(domain, ("Lagrange", 2))
fdim = domain.topology.dim - 1
domain.topology.create_connectivity(fdim, domain.topology.dim)

xy = V.tabulate_dof_coordinates()

u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = fem.Constant(domain, default_scalar_type(K)) * \
    ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx

# SOURCE. F_SRC is INTERPOLATED into a Function, not wrapped in a
# fem.Constant. A Constant is one number for the whole subdomain, so the
# moment F_SRC varies with position — which is the normal case, a manufactured
# solution's source is a polynomial — `Constant(domain, F_SRC(x, y))` cannot
# even be built (F_SRC returns an array), and the constant that used to sit
# here silently solved a different problem. The interpolant lives in the
# solution space, so the source's error is O(h^(k+1)), the same order as
# the discretization error itself. F_SRC called on the components of
# ufl.SpatialCoordinate is the other route (the served block above): the
# source itself as a UFL expression.
f_src = fem.Function(V)
f_src.interpolate(lambda X: np.zeros(X.shape[1]) + F_SRC(X[0], X[1]))
# KEPT SEPARATE FROM L ON PURPOSE. The flux recovery below subtracts the
# VOLUME load alone, on both sides; adding the interface term into the same
# form is what made the reaction look like zero on the Neumann side.
L_vol = f_src * v * ufl.dx

# THE OUTER EDGES OUTER HOLDS, each at its data (an edge OUTER maps to None is natural: nothing to do there)
_held = {_p: fem.locate_dofs_topological(V, fdim, dmesh.locate_entities_boundary(
             domain, fdim, lambda x, a=FACE_OF[_p][0], at=((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]:
             np.abs(x[a] - at) <= TOL_IF)) for _p, _g in OUTER.items() if _g is not None}
outer_dofs = np.unique(np.concatenate([np.asarray(_d, np.int32) for _d in _held.values()]
                                      or [np.zeros(0, np.int32)])).astype(np.int32)
_one = {getattr(OUTER[_p], "constant", None) for _p in _held}
if len(_one) == 1 and None not in _one:            # one number on every held edge
    bcs = [fem.dirichletbc(default_scalar_type(_one.pop()), outer_dofs, V)]
else:
    _g_out = fem.Function(V)
    for _p, _d in _held.items():
        _g_out.x.array[_d] = OUTER[_p](xy[_d, 0], xy[_d, 1])
    bcs = [fem.dirichletbc(_g_out, outer_dofs)]

# One definition of the interface measure, used by the Neumann branch to APPLY
# the partner's flux and by the Dirichlet branch to RECOVER its own.
facets_if = (dmesh.locate_entities_boundary(domain, fdim, lambda x: np.abs(x[0] - IFACE_X) <= TOL_IF)
             if COUPLED else np.zeros(0, np.int32))            # n = 1: no interface, a measure over no facet
tags_if = dmesh.meshtags(domain, fdim, np.sort(facets_if),
                         np.full(len(facets_if), 7, dtype=np.int32))
ds_if = ufl.Measure("ds", domain=domain, subdomain_data=tags_if)(7)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this
#    block. Which dofs lie on the interface is the coupling's bookkeeping, not the solve's: every served line below
#    writes the partner's data, reads the flux and exports the values THROUGH iface_dofs, so they are read here from
#    V's own dofs, never built in a hole: on a straight interface every dof on the declared line, sorted along it, y_if
#    their coordinate along it; on a bent one every boundary dof on the legs of IFACE_SEGMENTS, sorted by arc_length,
#    y_if their (x, y). A mesh that does not cover the declared interface from end to end, once, stops there.
L = L_vol                                            # this side's load (a coupled side adds the partner's)
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _xy_all = V.tabulate_dof_coordinates()
    if IFACE_SEGMENTS:
        _fd = V.mesh.topology.dim - 1
        V.mesh.topology.create_connectivity(_fd, V.mesh.topology.dim)
        _bd = fem.locate_dofs_topological(V, _fd, dmesh.exterior_facet_indices(V.mesh.topology))   # boundary dofs
        _rows, _at = interface_nodes(_xy_all, TOL_IF, legs=IFACE_SEGMENTS, along=arc_length, boundary=_bd)
    else:
        _rows, _at = interface_nodes(_xy_all, TOL_IF, AX, IFACE_X, (ALO, AHI))
    iface_dofs, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    # the interface's own dofs in dof order, as the trace-held check below reads them, at the coordinate identity
    _on, _yv, _lt, _straight = np.sort(iface_dofs), y_if, TOL_IF, not IFACE_SEGMENTS

    # ── THE INTERFACE CELLS (served) ─ keep this block. The boundary facets whose dofs are all in
    #    iface_dofs (the mesh's, not ds_if's: the export self-check names a ds_if on other facets),
    #    as positions in iface_dofs in VTK line order: the cells this side's trace lives on. The
    #    partner's data are carried onto them, the density is taken on them, exports.json declares them.
    _pos = {int(_d): _i for _i, _d in enumerate(iface_dofs)}
    V.mesh.topology.create_connectivity(V.mesh.topology.dim - 1, V.mesh.topology.dim)
    iface_cells = _facet_cells(V, [_f for _f in dmesh.exterior_facet_indices(V.mesh.topology) if all(
        int(_d) in _pos for _d in fem.locate_dofs_topological(V, V.mesh.topology.dim - 1, [_f]))], _pos)

    # ── THE PARTNER'S DATA, APPLIED AT THIS SIDE'S INTERFACE (served) ─ keep this block.
    #    This is the exchange, not the physics. sample() maps the partner's values onto
    #    THIS side's interface points by where they sit along the interface, never by
    #    their row order in the partner's file. The Dirichlet side holds them with a
    #    dirichletbc on iface_dofs; the Neumann side adds them to its load as a flux,
    #    integrated over ds_if. bcs is the LIST of this side's own dirichletbc (the
    #    outer edges it holds), and L_vol its volume load alone.
    if SIDE == "dirichlet":
        g = fem.Function(V)
        T_if = sample(imp, "values", T_INIT, y_if, iface_cells)
        from openpaso_interface import held_trace       # an interface node the outer data hold keeps their value
        T_if = np.asarray(held_trace(T_if, _xy_all[iface_dofs], OUTER, ((X0, X1), (Y0, Y1)), TOL_IF, _GAMMA), float)
        g.x.array[iface_dofs] = T_if
        bcs.append(fem.dirichletbc(g, iface_dofs))
    else:
        g = fem.Function(V)
        g.x.array[iface_dofs] = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
        L = L_vol + g * v * ds_if   # APPLY the partner's number UNCHANGED

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve, from bcs, the list of
#   this side's conditions: a dof a dirichletbc of bcs holds (its dof_indices()) is held, at the value that condition
#   sets there, and every other is free, at every node of V (V.tabulate_dof_coordinates(): at degree 2 the edge and cell
#   nodes too). Held values are imposed values: a dof held on an outer edge carries that edge's data at its own point,
#   OUTER[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
_hv = np.full((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
              * V.dofmap.index_map_bs, np.nan)
_hd = np.zeros(len(_hv), bool)
for _bc in bcs:
    _hd[np.asarray(_bc.dof_indices()[0], int)] = True
    _bc.set(_hv)                                     # the value the condition holds, at each of its dofs
_why = held_boundary_reason(V.tabulate_dof_coordinates(), _hd, OUTER, ((X0, X1), (Y0, Y1)), TOL_IF,
                            _GAMMA, SIDE == "dirichlet", values=_hv, cfg=_cfg_all)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a dirichletbc of bcs holds: bcs must hold exactly "
                     f"the dofs of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface's" if COUPLED else "") + ". Nothing was solved.")

# Uses: a, L (L_vol, with the partner's flux on the Neumann role), bcs and V.
# Leaves:
#   `uh`  a Function on V, the solution of a against L, held by bcs.
#   `w_`  the test function of V: the served flux recovery assembles its forms with it.
# The lines after it stop when a value of the solved field is not finite, when the solve's backward error on the dofs no
# condition holds is above the solver_tol config.json declares with its test, when on the Dirichlet role an interface
# node between its ends has no applied value at its position, when on the Dirichlet role the solution misses the
# partner's values at an interface node between its ends by more than the floating-point zero, when no interface point
# is listed to export, when the exported coordinates, values and fluxes differ in number, when an exported value or flux
# is not finite, when on the Neumann role the recovered interface load is zero in floating point at every interface node
# no outer value holds, while the import's own load there is not, when on the Dirichlet role the exported flux is the
# partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
uh = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="cpl",
                   petsc_options={"ksp_type": "preonly",
                                  "pc_type": "lu"}).solve()

# Outward normal flux density q = -(K grad T).n on the interface.
#
# WHY NOT AN L2 PROJECTION OF THE GRADIENT. That is: project -K dT/dx over the whole subdomain and sample it at the interface.
# The gradient of a P1 solution is only O(h) accurate ON the boundary — the
# superconvergence points are interior — and the boundary trace is exactly what
# the coupling reads. The consistent flux below is second order against an
# analytic interface flux: 1.996, 1.998, 1.993 on 8/16/32/64, re-measured on
# this file by tests/test_interface_flux_converges_to_a_known_exact_flux.py.
# (The original sweep that retired the projection reported 1.07 for it against
# 2.05 for the reaction, and a coupled field's convergence order moving from
# 1.83 to 2.05. Those three figures are from that
# sweep and have NOT been re-run since the projected branch was deleted; the
# 1.996/1.998/1.993 above is the number this repo can reproduce today.) The
# recovery, not the physics and not the partner, was setting the answer.
#
# THE CONSISTENT (REACTION) FLUX. From
#     a(u,v) - (f,v) = int_dOmega (K grad u . n) v ds = -int_Gamma qn v ds
# it follows that for every basis function phi_i on the interface
#     int_Gamma qn phi_i ds = -r_i,   r = A u_h - b
# with r the UNCONSTRAINED residual: assembled with no boundary condition
# applied and with the constrained rows NOT zeroed, because on the Dirichlet
# side those rows ARE the reaction and zeroing them destroys the very quantity
# being recovered. The density whose functional this is (M qn = -r, M the
# interface mass) is what the partner applies (openpaso_density).
p_, w_ = ufl.TrialFunction(V), ufl.TestFunction(V)

# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
from openpaso_interface import refuse_non_finite
refuse_non_finite(uh.x.array)   # served: a solved field that is not finite stops every side here, with one code too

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


# ── SOLVE SELF-CHECK (served) ─ keep this block. On every dof that no dirichletbc in
#    bcs holds, a solved system leaves r = A u - b near round-off (A, b: this side's a
#    and L, no boundary condition applied). Measured: a side that solves with its
#    interface held at zero and then writes the partner's values into the field
#    exports them and passes the trace check below; only this residual shows it.
#    As a share of the scale |b| or |A| |u|, measured on this file: a direct
#    solve 4e-16, a Krylov solve at PETSc's default tolerance 1e-6 to 2e-6, one ILU sweep
#    2e-2, values written after the solve 8e-3 to 1e-1. It is judged by openPASO's one definition, the normwise
#    backward error, against a positive solver tolerance config.json declares (solver_tol) for the test it bounds
#    ("solver_test": "relative_residual_2norm", _declared_bound); any other: reported, not judged.
_chk_A = _fp.assemble_matrix(fem.form(a))
_chk_A.assemble()
_chk_b = _fp.assemble_vector(fem.form(L))
_chk_b.ghostUpdate()
_chk_Au = _chk_A.createVecLeft()
_chk_A.mult(uh.x.petsc_vec, _chk_Au)
_chk_n = _chk_Au.getLocalSize()
_chk_held = np.concatenate([np.asarray(_bc.dof_indices()[0], int) for _bc in bcs] + [np.zeros(0, int)])
_chk_free = np.setdiff1d(np.arange(_chk_n), _chk_held)
_chk_ip, _chk_ix, _chk_av = _chk_A.getValuesCSR()
_chk_bb = np.asarray(_chk_b.array, float)[:_chk_n]
import scipy.sparse as _sps
_chk_S = _sps.csr_matrix((np.asarray(_chk_av, float), np.asarray(_chk_ix, int), np.asarray(_chk_ip, int)),
                         shape=(_chk_n, _chk_A.getSize()[1]))
_chk_u = np.asarray(uh.x.array, float)[:_chk_S.shape[1]]
_chk_eta = _backward_error(_chk_S, _chk_u, _chk_bb, _chk_free) if _chk_free.size else None
_chk_bound, _chk_says = _declared_bound(_cfg)
print(f"SOLVE RESIDUAL: the normwise backward error of the free rows is "
      f"{'undefined' if _chk_eta is None else f'{_chk_eta:.2e}'}"
      + ("" if _chk_bound is not None else f" ({_chk_says})"))
if _chk_eta is not None and _chk_bound is not None and _chk_eta > _chk_bound:
    # A NEUMANN SIDE THAT SOLVED BEFORE ITS FLUX TERM WAS ADDED SOLVES L_vol, and this says so when
    # it measures it.
    _chk_why = ""
    if COUPLED and SIDE == "neumann":
        _chk_bv = _fp.assemble_vector(fem.form(L_vol))
        _chk_bv.ghostUpdate()
        _chk_ev = _backward_error(_chk_S, _chk_u, np.asarray(_chk_bv.array, float)[:_chk_n], _chk_free)
        if _chk_ev is not None and _chk_ev <= _chk_bound:
            _chk_why = (f" On this Neumann side uh solves A u = b_vol, the system WITHOUT the "
                        f"interface flux (its backward error there is only {_chk_ev:.2e}): the solve used "
                        f"L_vol, not L -- a solve placed before the served block that adds g v ds_if to L "
                        f"(hole 1) does exactly this.")
    sys.exit(f"SOLVE SELF-CHECK: on the dofs that no dirichletbc in bcs holds ({_chk_free.size} of "
             f"them), the normwise backward error of A u = b, ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2), "
             f"is {_chk_eta:.2e}, above {_chk_says}. A and b "
             f"are this side's a and L assembled with no boundary condition; a direct solve of that system "
             f"leaves about 1e-16 there. The field in uh does not solve that system to the tolerance its "
             f"solve states, so nothing was exported." + _chk_why)
# ── DID THE PARTNER'S TRACE ENTER THE SOLVE? (served) ─ keep this block. On the
#    Dirichlet side the partner's values must be in the solution at the interface's
#    own dofs, the served list's, read from the mesh. The two end nodes are left out -- the outer boundary may hold them.
if COUPLED and SIDE == "dirichlet" and (_straight or IFACE_SEGMENTS):
    if IFACE_SEGMENTS:                               # the leg nodes but the polyline's two ends
        (_a0, _p0, _s0, _), (_a1, _p1, _, _e1) = IFACE_SEGMENTS[0], IFACE_SEGMENTS[-1]
        _ends = np.array([(_p0, _s0) if _a0 == "x" else (_s0, _p0),
                          (_p1, _e1) if _a1 == "x" else (_e1, _p1)], float)
        _inner = _on[[np.abs(_ends - _xy_all[d, :2]).max(axis=1).min() > _lt for d in _on]]
        _where = _xy_all[_inner, :2]
    else:
        _inner = _on[(np.abs(_xy_all[_on, AL] - ALO) > TOL_IF) & (np.abs(_xy_all[_on, AL] - AHI) > TOL_IF)]
        _where = _xy_all[_inner, AL]
    if _inner.size:
        # the values the solve applied, read back at the checked nodes (the projection depends on the whole node
        # set it is made onto, so it is not recomputed on a subset)
        # each checked node's value: the row of the applied values AT that node (the coordinate identity of the print
        # digits config.json declares, over the box's extent), never the nearest row
        from openpaso_interface import REL_FLOOR
        # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
        # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
        # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
        # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
        # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
        # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
        _hold = REL_FLOOR
        _ys = np.asarray(y_if, float).reshape(len(y_if), -1)
        _d = np.abs(_ys[None, :, :] - np.asarray(_where, float).reshape(len(_inner), 1, -1)).max(axis=2)
        _row = _d.argmin(axis=1)
        if (_d[np.arange(len(_row)), _row] > TOL_IF).any():
            sys.exit("EXPORT SELF-CHECK: an interface node of this side has no applied value at its position: the "
                     "partner's trace is evaluated at this side's own interface nodes, and the list it was applied "
                     "through does not hold them")
        _want = np.asarray(T_if, float)[_row]
        _gap = float(np.abs(np.asarray(uh.x.array)[_inner] - _want).max())
        if _gap > _hold * float(np.abs(_want).max()):
            sys.exit(f"EXPORT SELF-CHECK: the partner's temperature is not in the solution at "
                     f"the interface nodes (largest gap {_gap:.3e}, above {_hold:g} of the values, the "
                     f"floating-point zero: held values are imposed values): on the Dirichlet side the "
                     f"interface must be held -- a dirichletbc on the interface dofs, with the "
                     f"partner's values -- and the solve must keep it. A solve that frees them "
                     f"returns this side's own answer and couples to nothing." +
                         " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                         "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                         "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                         "tolerance.")
# ONE FORMULA, BOTH SIDES. Using the reaction only on the Dirichlet side and an L2-projected gradient on the Neumann side rests on the reasoning that the Neumann interface DOFs are free, so the discrete
# equations hold on them and r comes out ~0. That is true only when the
# residual is taken against a load that ALREADY CONTAINS the interface term.
# Subtract the VOLUME load alone and those same rows carry exactly the
# interface functional the partner applied:
#     (A u - b_vol)_i = int_Gamma g phi_i ds
# On the Dirichlet side there is no interface term at all, so b == b_vol and
# the two cases are the same expression.
#
# WHAT IS MEASURED, AND WHAT IS ONLY ALGEBRA. Two different fixtures, and only
# one of them is a convergence result. Do not quote the first as one.
#
#  (1) ASSEMBLY IDENTITY, not convergence. Handing THIS side a flux g and
#      asking for it back cannot measure an order: on free interface rows
#      r = A u - b_vol IS M_Gamma g by construction, so the export is the
#      L2 projection of -g onto the trace space for ANY correct assembly of
#      ANY equation: no evidence of an order. The fixture (tests/test_interface_flux_
#      recovery.py) catches a flipped sign, a wrong weight, a mistagged facet
#      set and a blocked-dof mix-up -- a real but narrow check.
#
#  (2) THE ORDER, measured on the DIRICHLET side against an analytic interface
#      flux this file is never given
#      (tests/test_interface_flux_converges_to_a_known_exact_flux.py):
#      T = 300 + sin(3x) cos(pi y/Ly) drives THIS script unmodified — its
#      outer data hold the edge x = 0 at 300 and state top and bottom natural,
#      exactly its data — and the quantity compared is q_ex = -3 K cos(3 X1) cos(pi y/Ly), a
#      different quantity from the temperature handed in. FEniCSx, 8/16/32/64
#      uniform triangle meshes, max error over INTERIOR interface nodes:
#          2.889e-01  7.243e-02  1.814e-02  4.556e-03   ORDER 1.996 1.998 1.993
#      At the two nodes where the interface meets the outer boundary it is only
#      first order (1.529, 7.142e-01, 3.415e-01, 1.663e-01; order 1.10, 1.06,
#      1.04) even where no end fix-up applies — the end of an interface is a
#      different quantity and is reported apart throughout this corpus.
#
#  (3) THE RETIRED PROJECTED GRADIENT (P1): order 0.93 in the interior away
#      from the ends, 0.50 in rms, non-convergent in the max norm with the
#      near-end nodes (stalls at 2.6, true flux 2 to 5). Not re-measured since
#      the branch was deleted.
if COUPLED:                                          # the n = 1 case recovers no interface flux
    Amat = _fp.assemble_matrix(fem.form(a))              # no bcs= on purpose
    Amat.assemble()
    bvec = _fp.assemble_vector(fem.form(L_vol))          # no lifting, no set_bc
    bvec.ghostUpdate()
    r = Amat.createVecLeft()
    Amat.mult(uh.x.petsc_vec, r)
    r.axpy(-1.0, bvec)

    wvec = _fp.assemble_vector(fem.form(w_ * ds_if))
    wvec.ghostUpdate()
    wi = wvec.array[iface_dofs]

    # THE CONSISTENT DENSITY: int Q phi_i ds = -r_i at every interface node. An end
    # node an outer value also holds carries that boundary's reaction too: its row
    # is dropped, its value the degree-k polynomial through the next k + 1 nodes
    # (openpaso_density).
    # outer_dofs AS DOF NUMBERS: np.isin reads a Python set as ONE object and matches
    # nothing (measured: the corner values went out unreplaced).
    from openpaso_density import trace_density
    suspect = np.isin(iface_dofs, sorted(outer_dofs) if isinstance(outer_dofs, (set, frozenset)) else outer_dofs)
    _s = arc_length(_yv) if _yv.ndim == 2 else _yv
    Q = np.asarray(trace_density(_s, iface_cells, -r.array[iface_dofs], suspect))

    T = uh.x.array[iface_dofs]

# EACH SIDE COMPUTES ITS OWN FLUX. NEVER WRITE THE PARTNER'S NEGATED.
#
# Equal and opposite fluxes at convergence are a RESULT, not a recipe: q_B = -q_A
# makes the cancellation true by construction and it carries no information. It
# is detected exactly: two independently assembled systems do not cancel to the
# last bit; a real converged pair leaves a mismatch about the size of the
# interface tolerance. Export the Q this side's own system gives (the block
# above).
#
# exports.json LAST: the driver takes its existence as proof of success.
# ── EXPORT SELF-CHECK ─ keep this block. It stops the exports that look fine and
#    are worthless: no interface point, or coordinates, values and fluxes of
#    different lengths; a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(T, float).ravel()
    _chk_flux = np.asarray(Q, float).ravel()
    _yc = np.asarray(y_if, float)
    _exp_co = (_yc[:, :2] if _yc.ndim == 2 else                # the coordinates exported below
               np.column_stack([np.full(_yc.size, float(IFACE_X)), _yc]) if AX == 0 else
               np.column_stack([_yc, np.full(_yc.size, float(IFACE_X))]))
    if not len(_exp_co):
        raise SystemExit("EXPORT SELF-CHECK: no interface point to export (iface_dofs and y_if are "
                         "empty), so the partner would receive an empty interface. List this "
                         "side's interface dofs and their positions.")
    if not len(_exp_co) == len(_chk_vals) == len(_chk_flux):
        raise SystemExit(f"EXPORT SELF-CHECK: {len(_exp_co)} interface coordinates, {len(_chk_vals)} "
                         f"values and {len(_chk_flux)} fluxes; each exported point needs its own value "
                         f"and flux. Build all three from the same iface_dofs and y_if.")
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                         "the solve did not produce a usable field, so nothing was "
                         "exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (|A||u| + |b|)_i, the
    # scale of a computed residual (Higham 2002, the componentwise bound for a computed residual; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (one measured cause: an interface measure covering no facet). An import
    # whose own load is zero by that rule cannot be told from round-off, and nothing is said (measured: a flux of
    # 1e-15).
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
        _chk_on = np.where(~suspect)[0]                  # the interface rows no outer value holds
        _chk_ids = np.asarray(iface_dofs, int)[_chk_on]
        _chk_zr = REL_FLOOR * (abs(_chk_S) @ np.abs(_chk_u)
                               + np.abs(np.asarray(bvec.array, float)[:_chk_S.shape[0]]))[_chk_ids]
        _chk_ri = np.abs(np.asarray(r.array, float)[_chk_ids])
        _chk_fi = np.abs(_cell_load(_s, iface_cells, np.asarray(g.x.array, float)[np.asarray(iface_dofs, int)])[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            # IT SAYS WHAT IT MEASURED, and names no cause: the term can be in the form and
            # ds_if cover no interface facet (tags built from loop positions). The weights
            # w_i tell those apart.
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            _chk_w = np.abs(np.asarray(wi, float))
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface load r = A u - b_vol is zero in floating "
                             f"point at the {_chk_on.size} interface dofs no outer value holds (within its "
                             f"floating-point zero, REL_FLOOR (|A||u| + |b_vol|): |r_i| at most "
                             f"{_chk_x:.1e}), while the imported flux makes a load int g phi_i ds there of up to "
                             f"{_chk_y:.1e}, above that zero. The weights w_i = int phi_i ds over "
                             f"ds_if at the {_chk_w.size} interface dofs are "
                             + ("0 at every one: ds_if covers no facet at these dofs, and nothing "
                                "integrated over it reaches them." if not _chk_w.any() else
                                f"nonzero at {int(np.count_nonzero(_chk_w))} of them (sum {_chk_w.sum():.3e}); "
                                f"at the {_chk_on.size} that no outer value holds, A u equals the volume load b_vol: "
                                f"the solve used L_vol, not L -- a solve placed before the served block that adds "
                                f"g v ds_if to L (hole 1) does exactly this."))
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")
    print(f"[fenics {SIDE}] interface n={len(T)} "
          f"T=[{T.min():.6g},{T.max():.6g}] q=[{Q.min():.6g},{Q.max():.6g}]")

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
    print(f"\nNDOF = {int(len(uh.x.array))}")
except Exception as _ndof_exc:
    print(f"[fenics] could not report NDOF: {_ndof_exc!r}. Your task's"
          f" execution log needs `NDOF = <integer>` on a line of its own,"
          f" so print your own degree-of-freedom count here.")

# PER-LEVEL PERSISTENCE: this level's whole field and its interface trace and
# flux, named by LEVEL, never overwritten by the next level (exports.json is).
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
        for (_px, _py), _u in zip(xy[:, :2], uh.x.array):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\n")
    # THE LEVEL'S CELLS (the contract): each cell of V, its nodes as rows of the field file in VTK order.
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _cells = _vtk_cells(V)
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
    # interface points (config.json "interface_points", else every node of its interface cells), each from an
    # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
    # receives. openpaso_interface is on the import path couple and couple_levels give a participant. The n = 1
    # case has none.
    if COUPLED:
        _legs = ([((s[1], s[2]), (s[1], s[3])) if s[0] == "x" else ((s[2], s[1]), (s[3], s[1]))
                  for s in IFACE_SEGMENTS]
                 or ([((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))]))
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(xy[:, :2].tolist(), _cells, DEGREE),
                             [float(_u) for _u in uh.x.array], _legs, _cfg, k=K)
except Exception as _dump_exc:
    # AND KEEP BOTH FILES OR NEITHER. A dump that failed part-way can leave a
    # truncated file, a whole field file with no interface file, or a file an
    # earlier run wrote, and any of them could be read as this level's result.
    # So both of this level's files and its cells file go, whatever they hold.
    for _partial in (f"field_level{LEVEL}.csv", f"interface_level{LEVEL}.csv", f"cells_level{LEVEL}.json"):
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[fenics per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")
if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "degree": int(DEGREE),
        "n_points": int(len(iface_dofs)),
        "coordinates": _exp_co.tolist(),
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,
        "values": [float(t) for t in T],
        "normal_fluxes": [float(q) for q in Q],
    }), indent=2))
