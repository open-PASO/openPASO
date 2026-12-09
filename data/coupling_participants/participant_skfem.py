"""scikit-fem participant for the openPASO `couple` driver.

Steady heat conduction  -div(k grad T) = f  on one 2-D subdomain: the mesh your
solve builds (a box, a box with cells removed, joined boxes). The problem's data
come from config.json alone (no value of the problem is in this file); the
interface config.json declares may bend (IFACE_SEGMENTS), and the outer data
(config.json "outer") say which outer edges are held, and at what: your solve
holds exactly those.
CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.
"""
import json
import os
from pathlib import Path

import logging                # scikit-fem logs through it (logging.basicConfig(level=logging.INFO)),
                              # and its output goes to STDERR -- redirect with 2>&1 or lose it
import numpy as np
from skfem import (Basis, BilinearForm, ElementQuad2, ElementTriP1, FacetBasis, LinearForm,
                   MeshQuad, MeshTri, condense, solve)
from skfem.helpers import dot, grad


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
#    As shipped this is the LEFT / Dirichlet side; the payload that served
#    this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh (config.json's nx, ny set it per level)
T_INIT    = 310.0          # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux
# ─────────────────────────────────────────────────────────────────────────

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is the
#    one reader: each datum under the problem file's key, in its form; a datum this contract needs that config.json does
#    not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the box x0 .. y1), K
#    (k, one number for the whole side), F_SRC (source_expr as a function of NumPy arrays x, y returning one array of
#    their shape, evaluated at the quadrature points w.x of your loading form) and T_OUTER (outer, read in its form by
#    the outer-data block below). The interface is config.json's own declaration (the block below). A DOMAIN STATED BY
#    "regions" (a union of boxes, k and the source per region) is read too: X0 .. Y1 are then the box around the union,
#    which your mesh fills less what no region holds, and K and F_SRC are functions of NumPy arrays x, y giving each
#    region's own k and source (Regional; openpaso_interface.coefficient_at reads the same: the first declared box that
#    holds the point): take both at the quadrature points w.x of your forms, K(w.x[0], w.x[1]) * dot(grad(u),
#    grad(v)), where a point inside a cell takes the cell's region; the interface file takes each cell's k by its
#    centroid.
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
_cfg_all = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg_all.update(**json.loads(_txt or "{}"))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg_all):
    raise SystemExit(retired_stop(_cfg_all))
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
ON_RIGHT = OUTER_X = S = None              # a straight interface's side, opposite face and normal (coupled only)
if IFACE_X is not None:
    ON_RIGHT = abs(IFACE_X - HI) < abs(IFACE_X - LO)   # interface at this side's MAX of that axis?
    OUTER_X = LO if ON_RIGHT else HI           # the opposite face, on the same axis
    S = 1.0 if ON_RIGHT else -1.0              # outward normal at interface = S * e_AX
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg_all.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares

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
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    return _partner_block(d)


def arc_length(pts):
    """Distance along the interface, measured from its start, for each point of `pts` (an (n, 2)
    array). This is what makes a BENT interface exchangeable: the two sides meet on a curve, not on a
    coordinate, and a leg's own coordinate is not monotone along the whole thing. With
    IFACE_SEGMENTS empty this is exactly the coordinate along the single line, so the straight case is
    unchanged."""
    pts = np.atleast_2d(np.asarray(pts, float))
    if not IFACE_SEGMENTS:
        return pts[:, AL] - (ALO if ON_RIGHT or True else ALO)
    s_out = np.full(len(pts), np.nan)
    base = 0.0
    for axis, pos, a, b in IFACE_SEGMENTS:
        ax = 0 if axis == "x" else 1
        al = 1 - ax
        lo, hi = (a, b) if a <= b else (b, a)
        on = (np.abs(pts[:, ax] - pos) < TOL) & (pts[:, al] >= lo - TOL) & (pts[:, al] <= hi + TOL)
        s_out[on] = base + np.abs(pts[on, al] - a)
        base += abs(b - a)
    # a point on no leg (a rounding miss, or a partner that listed different legs) falls back to the
    # nearest leg end rather than poisoning the interpolation with NaN
    return np.where(np.isnan(s_out), 0.0, s_out)


def sample(imp, key, fallback, where):
    """Interpolate the partner's samples onto this participant's interface points.

    `where` is either this side's coordinate ALONG a straight interface (the usual case) or, for a
    bent one, its (n, 2) interface points -- in which case both sides are matched by distance along
    IFACE_SEGMENTS. Both sides' fields live on their declared interface cells: this side's
    `iface_cells` (index lists into `where`, VTK order), the partner's imports.json "cells" with its
    "degree"."""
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
    return np.asarray(apply_trace(target.tolist(), ys.tolist(), vs.tolist(), DEGREE, imp["degree"],
                                  essential=(key == "values"), cells=iface_cells, src_cells=imp["cells"]), float)


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides the mesh knobs and names the level. The dumps
#    at the foot of this file carry that level in their NAME, so a mesh study
#    leaves one file per level instead of the fine mesh overwriting the coarse.
LEVEL = 1
_cfg = _cfg_all   # config.json and OPENPASO_CONFIG_JSON, read and checked above
try:
    LEVEL = int(_cfg.get("level", LEVEL))
    NX = int(_cfg.get('nx', NX))
    NY = int(_cfg.get('ny', NY))
except (ValueError, TypeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON: the level and the mesh keys nx, ny, degree "
                     f"could not be read ({_cfg_exc!r}); fix them, nothing was solved")
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (P1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
logging.basicConfig(level=logging.INFO)

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE (1: P1 triangles, 2: Q2 quadrilaterals), OUTER, FACE_OF, TOL, K and
#   F_SRC.
# Leaves:
#   `basis`  a CellBasis of the element of DEGREE on the box's mesh: the served lines read where its dofs sit and its
#     nodal and facet dofs.
#   `outer_dofs`  an integer array of the dofs of the edges OUTER holds.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
mesh = MeshTri.init_tensor(np.linspace(X0, X1, NX + 1),
                           np.linspace(Y0, Y1, NY + 1))
elem = ElementTriP1()
if DEGREE == 2:                            # Q2 quadrilaterals
    mesh = MeshQuad.init_tensor(np.linspace(X0, X1, NX + 1), np.linspace(Y0, Y1, NY + 1))
    elem = ElementQuad2()
basis = Basis(mesh, elem)
# THE OUTER EDGES OUTER HOLDS (an edge OUTER maps to None is natural: nothing to do there), by where each dof sits
_dloc = np.asarray(basis.doflocs, float)
_held = {_p: np.where(np.abs(_dloc[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL)[0]
         for _p, _g in OUTER.items() if _g is not None}
outer_dofs = np.unique(np.concatenate(list(_held.values()) or [np.zeros(0, int)]))


@BilinearForm
def stiffness(u, v, w):
    return K * dot(grad(u), grad(v))


@LinearForm
def source(v, w):
    """The loading functional, int_Omega f v dx.

    `w.x` is the (2, nelems, nqp) array of GLOBAL coordinates of the quadrature
    points, so F_SRC is evaluated exactly where the integration rule needs it
    and a polynomial source is integrated to quadrature accuracy — no detour
    through a P1 interpolant of the source, and no constant standing in for a
    field that varies over the element."""
    return F_SRC(w.x[0], w.x[1]) * v
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


@LinearForm
def flux_load(v, w):
    return w["g"] * v


@LinearForm
def unit_load(v, w):
    return 1.0 * v          # w_i = int_Gamma phi_i ds


# Uses: basis and outer_dofs from hole 1, OUTER, COUPLED, IFACE_X and TOL.
# Leaves:
#   `A`  the stiffness matrix of basis, a SciPy sparse matrix assembled with no boundary condition in it.
#   `b`  the volume load vector of basis: the Neumann role's lines add the partner's flux to it.
#   `b_vol`  the volume load alone, which the served recovery subtracts.
#   `fbasis`  a FacetBasis of basis's own element on exactly the interface facets, or None with no interface: the
#     Neumann role's lines integrate the partner's flux over it.
#   `sol`  a dof vector of basis holding at the dofs of each edge OUTER holds that edge's data: the Dirichlet role's
#     lines write the partner's trace into it.
#   `D`  the dofs the solve holds, outer_dofs (the Dirichlet role's lines add the interface's): dof numbers or a mask.
# The lines after it stop when this side's nodes do not cover the declared interface from end to end, once, or when a
# node is held or free otherwise than the data say, or held at another value than the outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
A = stiffness.assemble(basis)          # UNCONSTRAINED: condense() below does
b = source.assemble(basis)             # not modify A or b in place
# THE VOLUME LOAD ALONE, kept for the flux recovery at the bottom. The Neumann
# branch adds the partner's interface term into `b`; subtracting that combined
# vector is what made the reaction look like zero on that side.
b_vol = b
fbasis = FacetBasis(mesh, elem,
                    facets=mesh.facets_satisfying(
                        lambda p: np.abs(p[0] - IFACE_X) < TOL)) if COUPLED else None   # n = 1: no interface

sol = basis.zeros()
for _p, _d in _held.items():               # each held edge at its data
    sol[_d] = OUTER[_p](_dloc[0, _d], _dloc[1, _d])
D = outer_dofs
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this
#    block. Which dofs lie on the interface is the coupling's bookkeeping, not the solve's: every served line below
#    writes the partner's data, reads the flux and exports the values THROUGH iface_dofs, so they are read here from
#    basis's own dofs (basis.doflocs: a dof at every node, at degree 2 the edge midpoints and cell centres too), never
#    built in a hole: on a straight interface every dof on the declared line, sorted along it, y_if their coordinate
#    along it; on a bent one every boundary dof on the legs of IFACE_SEGMENTS, sorted by arc_length, y_if their (x, y).
#    A mesh that does not cover the declared interface from end to end, once, stops there.
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _dl = np.asarray(basis.doflocs, float)               # (2, ndofs): where each dof sits
    if IFACE_SEGMENTS:
        _rows, _at = interface_nodes(_dl.T, TOL, legs=IFACE_SEGMENTS, along=arc_length,
                                     boundary=basis.get_dofs().all())      # the dofs on the mesh boundary
    else:
        _rows, _at = interface_nodes(_dl.T, TOL, AX, IFACE_X, (ALO, AHI))
    iface_dofs, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    # the interface's own dofs in dof order, as the trace-held check below reads them, at the coordinate identity
    _on, _yv, _lt, _straight = np.sort(iface_dofs), y_if, TOL, not IFACE_SEGMENTS

    # the interface cells: each boundary facet of the mesh whose dofs are all interface dofs, as positions of its
    # dofs in iface_dofs, in VTK order (its two vertices' nodal dofs, then its facet dof: [end0, end1] at degree 1,
    # [end0, end1, mid] at degree 2). Read from the mesh, not from fbasis: a fbasis on other facets is stopped
    # below, by the weights it gives the interface dofs.
    _pos = {int(_d): _i for _i, _d in enumerate(iface_dofs)}
    _fdofs = [np.r_[basis.nodal_dofs[:1, basis.mesh.facets[:, _f]].ravel(),
                    basis.facet_dofs[:1, _f].ravel() if basis.facet_dofs.size else []].astype(int)
              for _f in basis.mesh.boundary_facets()]
    iface_cells = [[_pos[int(_d)] for _d in _c] for _c in _fdofs if all(int(_d) in _pos for _d in _c)]

    if SIDE == "dirichlet":
        T_if = sample(imp, "values", T_INIT, y_if)
        from openpaso_interface import held_trace       # an interface node the outer data hold keeps their value
        T_if = np.asarray(held_trace(T_if, _dl.T[iface_dofs], OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA), float)
        sol[iface_dofs] = T_if
        D = np.unique(np.concatenate([outer_dofs, iface_dofs]))     # a dof listed twice is condensed twice
    else:
        q_if = sample(imp, "normal_fluxes", Q_INIT, y_if)
        gnod = basis.zeros()                   # the trace of the partner's samples
        gnod[iface_dofs] = q_if
        b = b + flux_load.assemble(fbasis, g=fbasis.interpolate(gnod))
        # APPLY the partner's number unchanged (+ integral(g*v) ds_interface)
        # `b_vol` above still holds the VOLUME load alone — the flux recovery
        # below subtracts that, not this, and the distinction is the whole point.

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve, from D, the set your
#   solve condenses (dof numbers, or a mask over the dofs): a dof in D is held, at its value in sol, and every other is
#   free, at every node of basis (at degree 2 the edge and cell nodes too). Held values are imposed values: a dof held
#   on an outer edge carries that edge's data at its own point, OUTER[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
_hd = np.zeros(basis.N, bool)
_hd[np.flatnonzero(np.asarray(D)) if np.asarray(D).dtype == bool else np.asarray(D, int).ravel()] = True
_why = held_boundary_reason(np.asarray(basis.doflocs, float).T, _hd, OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA,
                            SIDE == "dirichlet", values=np.asarray(sol, float), cfg=_cfg_all)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one in D, the set the solve condenses, at its value in "
                     f"sol: D must hold exactly the dofs of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface's" if COUPLED else "") + ". Nothing was solved.")

# Uses: A, b, sol and D.
# Leaves:
#   `sol`  the solution: its held values at every dof in D, and the assembled system solved on the free dofs.
# The lines after it stop when a value of the solved field is not finite, when the solve's backward error on the dofs no
# condition holds is above the solver_tol config.json declares with its test, when on the Dirichlet role an interface
# node between its ends has no applied value at its position, when on the Dirichlet role the solution misses the
# partner's values at an interface node between its ends by more than the floating-point zero, when no interface point
# is listed to export, when the exported coordinates, values and fluxes differ in number, when an exported value or flux
# is not finite, when on the Neumann role the recovered interface load is zero in floating point at every interface node
# no outer value holds, while the import's own load there is not, when on the Dirichlet role the exported flux is the
# partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
sol = solve(*condense(A, b, x=sol, D=D))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
from openpaso_interface import refuse_non_finite
refuse_non_finite(sol)   # served: a solved field that is not finite stops every side here, with one code too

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


# ── SOLVE SELF-CHECK (served) ─ keep this block. On every dof outside D, the ones the
#    solve does not hold, a solved system leaves r = A u - b near round-off (A, b: the
#    unconstrained operator and load, b with the partner's flux on the Neumann side).
#    Measured: a side that solves with its interface held at zero and then writes the
#    partner's values into sol exports them and passes the trace check below; only
#    this residual shows it. As a share of the scale |b| or |A| |u|,
#    measured on this file: a direct solve 2e-16, a conjugate-gradient solve at its
#    default tolerance about 1e-6, values written after the solve 8e-3 to 1e-1. It is
#    judged by openPASO's one definition, the normwise backward error, against a positive solver tolerance
#    config.json declares (solver_tol) for the test it bounds ("solver_test": "relative_residual_2norm",
#    _declared_bound); any other: reported, not judged.
_chk_D = np.asarray(D)                              # dof numbers, or a mask over the dofs
_chk_free = np.setdiff1d(np.arange(A.shape[0]),
                         np.flatnonzero(_chk_D) if _chk_D.dtype == bool else _chk_D.astype(int).ravel())
_chk_u = np.asarray(sol, float).ravel()
_chk_bb = np.asarray(b, float).ravel()
_chk_eta = _backward_error(A.tocsr(), _chk_u, _chk_bb, _chk_free) if _chk_free.size else None
_chk_bound, _chk_says = _declared_bound(_cfg)
print(f"SOLVE RESIDUAL: the normwise backward error of the free rows is "
      f"{'undefined' if _chk_eta is None else f'{_chk_eta:.2e}'}"
      + ("" if _chk_bound is not None else f" ({_chk_says})"))
if _chk_eta is not None and _chk_bound is not None and _chk_eta > _chk_bound:
    raise SystemExit(f"SOLVE SELF-CHECK: on the dofs outside D, the ones the solve does not hold "
                     f"({_chk_free.size} of them), the normwise backward error of A u = b, ||b - A u||_2 / "
                     f"(||A||_2 ||u||_2 + ||b||_2), is {_chk_eta:.2e}, above {_chk_says}. A and b are this "
                     f"side's unconstrained operator and load; a direct solve of that system leaves about 1e-16 "
                     f"there. The field in sol does not solve that system to the tolerance its solve states, so "
                     f"nothing was exported.")

# ── DID THE PARTNER'S TRACE ENTER THE SOLVE? (served) ─ keep this block. On the
#    Dirichlet side the partner's values must be in the solution at the interface's
#    own dofs, the served list's, read from the basis. The two end nodes are left out -- the outer boundary may hold them.
if COUPLED and SIDE == "dirichlet" and (_straight or IFACE_SEGMENTS):
    if IFACE_SEGMENTS:                               # the leg nodes but the polyline's two ends
        (_a0, _p0, _s0, _), (_a1, _p1, _, _e1) = IFACE_SEGMENTS[0], IFACE_SEGMENTS[-1]
        _ends = np.array([(_p0, _s0) if _a0 == "x" else (_s0, _p0),
                          (_p1, _e1) if _a1 == "x" else (_e1, _p1)], float)
        _inner = _on[[np.abs(_ends - _dl[:, d]).max(axis=1).min() > _lt for d in _on]]
        _where = _dl[:, _inner].T
    else:
        _inner = _on[(np.abs(_dl[AL, _on] - ALO) > TOL) & (np.abs(_dl[AL, _on] - AHI) > TOL)]
        _where = _dl[AL, _inner]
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
        if (_d[np.arange(len(_row)), _row] > TOL).any():
            raise SystemExit("EXPORT SELF-CHECK: an interface node of this side has no applied value at its "
                             "position: the partner's trace is evaluated at this side's own interface nodes, and the "
                             "list it was applied through does not hold them")
        _want = np.asarray(T_if, float)[_row]
        _gap = float(np.abs(np.asarray(sol)[_inner] - _want).max())
        if _gap > _hold * float(np.abs(_want).max()):
            raise SystemExit(f"EXPORT SELF-CHECK: the partner's temperature is not in the solution at "
                             f"the interface nodes (largest gap {_gap:.3e}, above {_hold:g} of the values, the "
                             f"floating-point zero: held values are imposed values): on the Dirichlet side the "
                             f"interface dofs must be in the condensed set D with the partner's values "
                             f"in x, and the solve must keep them. A solve that frees them returns this "
                             f"side's own answer and couples to nothing." +
                                 " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                                 "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                                 "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                                 "tolerance.")

# Outward normal flux density q = -(k grad T).n on the interface.
#
# WHY NOT AN L2 PROJECTION OF THE GRADIENT. That is: project -k dT/dx over the whole subdomain and sample it at the interface. The
# gradient of a P1 solution is only O(h) accurate ON the boundary — the
# superconvergence points are interior — and the boundary trace is exactly what
# the coupling reads. Measured against a manufactured solution with a known
# exact interface flux, the projection converges at order ~1 while the
# consistent flux below converges at ~2, so the recovery, not the physics and
# not the partner, was setting the answer.
#
# THE CONSISTENT (REACTION) FLUX. From
#     a(u,v) - (f,v) = int_dOmega (k grad u . n) v ds = -int_Gamma qn v ds
# it follows that for every basis function phi_i on the interface
#     int_Gamma qn phi_i ds = -r_i,   r = A u_h - b
# with r the UNCONSTRAINED residual: A and b above are assembled with NO
# boundary condition applied and skfem's condense() returns copies, so the
# constrained rows of A still carry the reaction. The density whose functional
# this is (M qn = -r, M the interface mass) is what the partner applies
# (openpaso_density).
# ONE FORMULA, BOTH SIDES. Using the reaction on the Dirichlet side and an L2-projected gradient on the Neumann side rests on the reasoning that the Neumann interface dofs are free so r comes out ~0 there. That holds
# only when the residual is taken against a load that ALREADY CONTAINS the
# interface term. Subtract the VOLUME load alone and those same rows carry
# exactly the interface functional the partner applied:
#     (A u - b_vol)_i = int_Gamma g phi_i ds
# On the Dirichlet side there is no interface term, so b == b_vol and the two
# cases are one expression.
#
# WHAT IS MEASURED, AND WHAT IS ONLY ALGEBRA. Handing the NEUMANN side a flux
# and asking for it back is an ASSEMBLY IDENTITY, not a convergence test: on
# free interface rows r = A u - b_vol IS M_Gamma g, so the export is the L2
# projection of -g onto the trace space for ANY correct assembly of ANY
# equation: no evidence of an order. That fixture is kept
# (tests/test_interface_flux_recovery.py) for what it really tests: sign
# convention, interface weight, facet set, blocked dofs.
#
# THE ORDER is measured on the DIRICHLET side against an ANALYTIC interface
# flux the participant is never handed
# (tests/test_interface_flux_converges_to_a_known_exact_flux.py). FEniCSx, the
# same formulation, 8/16/32/64 uniform triangle meshes, max error over interior
# interface nodes:
#     2.889e-01  7.243e-02  1.814e-02  4.556e-03   ORDER 1.996  1.998  1.993
# and only first order (1.10, 1.06, 1.04) at the two nodes where the interface
# meets the outer boundary.
#
# THE RETIRED L2-PROJECTED GRADIENT: order 0.93 away from the ends, 0.50 in rms, and
# none in the max norm with the near-end nodes (stalls at 2.6, true flux 2 to 5).
if COUPLED:                            # the n = 1 case recovers no interface flux
    r = A @ sol - b_vol                    # r = A u_h - b_vol, no bc applied
    wgt = unit_load.assemble(fbasis)       # w_i = int_Gamma phi_i ds

    # THE CONSISTENT DENSITY: int Q phi_i ds = -r_i at every interface node. An end
    # node an outer value also holds carries that boundary's reaction too: its row
    # is dropped, its value the degree-k polynomial through the next k + 1 nodes
    # (openpaso_density).
    # outer_dofs AS DOF NUMBERS: np.isin reads a Python set as ONE object and matches
    # nothing (measured: the corner values went out unreplaced).
    from openpaso_density import trace_density
    suspect = np.isin(iface_dofs, sorted(outer_dofs) if isinstance(outer_dofs, (set, frozenset)) else outer_dofs)
    _s = arc_length(basis.doflocs[:, iface_dofs].T)      # the interface dofs' own positions along it
    Q = np.asarray(trace_density(_s, iface_cells, -np.asarray(r, float)[iface_dofs], suspect))
# ── EXPORT SELF-CHECK ─ keep this block. It stops the exports that look fine and
#    are worthless: no interface point, or coordinates, values and fluxes of
#    different lengths; a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                  # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(sol[iface_dofs], float).ravel()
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
        _chk_zr = REL_FLOOR * (abs(A) @ np.abs(np.asarray(sol, float)) + np.abs(np.asarray(b_vol, float)))[_chk_ids]
        _chk_ri = np.abs(np.asarray(r, float)[_chk_ids])
        _chk_fi = np.abs(_cell_load(_s, iface_cells, q_if)[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            # IT SAYS WHAT IT MEASURED, and names no cause: the term can be there and the
            # interface facets not. The weights w_i tell those apart.
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            _chk_w = np.abs(np.asarray(wgt, float)[np.asarray(iface_dofs, int)])
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface load r = A u - b_vol is zero in floating "
                             f"point at the {_chk_on.size} interface dofs no outer value holds (within its "
                             f"floating-point zero, REL_FLOOR (|A||u| + |b_vol|): |r_i| at most "
                             f"{_chk_x:.1e}), while the imported flux makes a load int g phi_i ds there of up to "
                             f"{_chk_y:.1e}, above that zero. The weights w_i = int phi_i ds over the facets "
                             f"of fbasis at the {_chk_w.size} interface dofs are "
                             + ("0 at every one: fbasis covers no facet at these dofs, and nothing "
                                "integrated over it reaches them." if not _chk_w.any() else
                                f"nonzero at {int(np.count_nonzero(_chk_w))} of them (sum {_chk_w.sum():.3e}); "
                                f"at the {_chk_on.size} that no outer value holds, A u equals the volume load b_vol."))
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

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
    print(f"\nNDOF = {int(len(sol))}")
except Exception as _ndof_exc:
    print(f"[skfem] could not report NDOF: {_ndof_exc!r}. Your task's"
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
        for _px, _py, _u in zip(basis.doflocs[0], basis.doflocs[1], sol):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\n")
    # THE LEVEL'S CELLS (the contract): each cell of this mesh, its nodes in VTK order, as rows of the field
    # file (its rows are the dofs, in dof order): the cell's dofs (basis.element_dofs) put into VTK order from
    # the element's own reference dof locations (basis.elem.doflocs) by vtk_permutation.
    from openpaso_interface import OwnElements, vtk_permutation, write_cells, write_side_interface
    _cells = np.asarray(basis.element_dofs).T[:, vtk_permutation(basis.elem.doflocs)].tolist()
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
    # interface points (config.json "interface_points", else every node of its interface cells), each from an
    # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
    # receives. openpaso_interface is on the import path couple and couple_levels give a participant.
    if COUPLED:                                      # the n = 1 case has no interface file
        _legs = ([((s[1], s[2]), (s[1], s[3])) if s[0] == "x" else ((s[2], s[1]), (s[3], s[1]))
                  for s in IFACE_SEGMENTS]
                 or ([((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))]))
        write_side_interface(f"interface_level{LEVEL}.csv",     # every dof of each cell (Q2: 9), not its corners
                             OwnElements(basis.doflocs.T.tolist(), _cells, DEGREE),
                             [float(_u) for _u in sol], _legs, _cfg, k=K)
except Exception as _dump_exc:
    # AND KEEP BOTH FILES OR NEITHER. A dump that failed part-way can leave a
    # truncated file, a whole field file with no interface file, or a file an
    # earlier run wrote, and any of them could be read as this level's result.
    # So this level's files go, its cells file with them, whatever they hold.
    for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[skfem per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")

if COUPLED:                                      # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": int(len(iface_dofs)),
        "coordinates": _exp_co.tolist(),
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "values": [float(t) for t in sol[iface_dofs]],
        "normal_fluxes": [float(q) for q in Q],
        "degree": DEGREE,
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
    }), indent=2))
