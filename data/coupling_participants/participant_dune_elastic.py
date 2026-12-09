"""DUNE-fem VECTOR participant for the openPASO `couple` driver.

Plane-strain linear elasticity  -div(sigma(u)) = f  on ONE rectangular
subdomain of a domain split by the straight interface config.json declares,
x = IFACE_X (or y = IFACE_X when IFACE_AXIS is "y"). Unlike the
scalar (heat) participants, the exchanged interface state is a VECTOR on BOTH
channels:

    values        = displacement       u = (u_x, u_y)   at the interface nodes
    normal_fluxes = interface traction export            (SIGN CONVENTION below)

Both lists therefore carry ONE ENTRY PER COMPONENT per interface point —
`[[vx, vy], ...]`, exactly like participant_fenics_elastic.py /
participant_skfem_elastic.py / participant_ngsolve_elastic.py. A flat list of
scalars is a different interface and the partner will silently mis-read it.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1, so an
iteration-1 fallback is required), writes exports.json LAST, exits 0. The same
points in the same order every iteration — the driver relaxes export vectors
element by element and refuses a length that changes.

SIGN CONVENTION — the thing a vector coupling gets wrong silently.
`normal_fluxes` is exported as

    q_out = -(sigma . n_own)                       n_own = S * e_x

the SAME convention the shipped scalar participants use for heat
(q_out = -k dT/dn_own) and the one the other *_elastic participants use. Two
consequences, both load-bearing:

  * the two sides' exports CANCEL componentwise, because n_own is anti-parallel
    across the interface — that is what makes the flux mismatch of the interface
    check (couple_levels, audit_results) a conservation statement rather than an
    accident;
  * the NEUMANN side applies the partner's numbers UNCHANGED, as
    `+ dot(g, v) * ds`, because the natural boundary term of the elasticity
    weak form is +(sigma . n_own) . v = +q_out_partner . v.

Exporting the raw traction (sigma . n_own) instead flips the sign the Neumann
side applies; the iteration still converges, to the wrong answer.

WHICH BLOCK TAKES THE DIRICHLET ROLE IS NOT A FREE CHOICE. The
Dirichlet-Neumann iteration relaxed by theta contracts only while
theta < 2/(1 + mu_max), with mu the spectrum of S_N^-1 S_D — for two blocks of
the same shape, roughly the stiffness ratio of the DIRICHLET block to the
NEUMANN one. Put the STIFFER block on the Dirichlet side and that bound drops
below 1, and the iteration slows or stalls. Nothing in either participant
changes — only which one is given SIDE = "dirichlet". If a coupling here stalls
at a residual that will not fall, swap the roles before touching theta.

DUNE-FEM SPECIFICS that this file exists to get right:

  * a VECTOR Lagrange space is `lagrange(gridView, order=DEGREE, dimRange=2)`, and
    its `as_numpy` vector is INTERLEAVED: the scalar index of component c at
    node n is n*2 + c. Nothing in the API says so, and a blocked (all x, then
    all y) reading produces an interface of the right length whose every number
    is wrong, so the layout is ASSERTED at run time below rather than assumed.
  * `structuredGrid` gives a cube grid, i.e. Q1 or Q2 elements here. The interface
    nodes are the line of nodes at x = IFACE_X (y = IFACE_X for axis "y").
  * DUNE compiles the UFL forms with a C++ JIT on first use. The first run of a
    new form takes tens of seconds to minutes; that is NOT a hang. Every form
    below is therefore built ONCE and kept fixed across coupling iterations —
    the changing interface data lives in the DOFs of a discrete function, never
    in the form — so only the first iteration pays the compile.
  * DUNE's DirichletBC is evaluated per boundary intersection, so two BCs whose
    indicators overlap at a corner node fight over that node in an unspecified
    order. This file therefore uses exactly ONE DirichletBC whose value is a
    single discrete function carrying BOTH the outer data and (on the Dirichlet
    side) the imported interface data. There is nothing left to overlap.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from dune.fem import assemble
from dune.fem.operator import galerkin as operator_galerkin
import dune.fem.scheme as _schemes


def _with_its_lines(scheme):
    """DUNE-fem's own console lines, on in every scheme built here (served): a scheme prints them only where it is told to
    (measured; no global switch does it), and this script's console is what shows which code ran the side."""
    def build(*forms, parameters=None, **kw):
        return scheme(*forms, parameters={"linear.verbose": True, **(parameters or {})}, **kw)
    return build


_schemes.galerkin = _with_its_lines(_schemes.galerkin)
from dune.fem.scheme import galerkin  # noqa: E402
from dune.fem.space import lagrange
from dune.grid import structuredGrid
from dune.ufl import DirichletBC
from ufl import (Identity, SpatialCoordinate, TestFunction, TrialFunction,
                 as_vector, conditional, dot, ds, dx, grad, inner, lt, sym, tr)

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer displacement, the body force) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key. As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import u, export traction) | "neumann"
PARTNER   = "right"       # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 46, 26        # SETTING: this subdomain's OWN mesh; need not match the partner (nx, ny per level)
UI_X, UI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface displacement
TI_X, TI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface traction export
# ─────────────────────────────────────────────────────────────────────────

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader of their presence and of the box: each datum under the problem file's key, in its form; a datum
#    this contract needs that config.json does not state stops it here, naming the key. It sets the names your solve
#    uses: X0, X1, Y0, Y1 (the box x0 .. y1), E_MOD, NU (E and nu, or lam and mu converted: LAM, MU below are the
#    plane-strain Lame constants of them), U_OUTER (u_outer, read in its form by the outer-data block below) and
#    B_SRC (source_ux, source_uy: a function of NumPy arrays x, y returning the two components, each an array of
#    their shape). Measured on coupled runs: the side written as CODE solved a textbook sine source
#    while its own config.json held the problem's source; a source typed twice is transcribed once wrong. The
#    audit's momentum check reads the same keys.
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
    """The body force (b_x, b_y) config.json states, at NumPy arrays x, y."""
    return _bx_cfg(x, y), _by_cfg(x, y)


print(_D["said"])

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
EXTENT = max(X1 - X0, Y1 - Y0)
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg_all.get("print_digits"), EXTENT, [(X0, Y0), (X1, Y1)])   # config.json declares: node coordinates
EPS = TOL                                  # and the boundary indicators' width in the form, the same identity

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
    """imports.json is {partner_name: InterfaceData}; it is `{}` on iteration 1,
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


def sample(imp, key, fallback, y, cells):
    """Map the partner's VECTOR samples onto THIS participant's interface
    points, COMPONENT BY COMPONENT.

    The driver does no interpolation — non-matching interface meshes are
    handled here, and for a vector field that has to be done per component. One
    np.interp over a flattened (N, 2) array interleaves the two components: the
    result still has the right length, the coupling still converges, and every
    number is wrong.

    Returns (len(y), ncomp). `fallback` is the per-component constant used on
    iteration 1, when imports.json is `{}`. `cells`: this side's interface
    cells, index lists into y; the partner's are its exports.json "cells",
    index lists into its coordinates."""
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
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp["degree"], essential=(key == "values"), cells=cells,
                                  src_cells=imp["cells"]), float).reshape(len(y), -1)


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides the mesh knobs and DEGREE and names the level. The dumps
#    at the foot of this file carry that level in their NAME, so a mesh study
#    leaves one file per level instead of the fine mesh overwriting the coarse.
LEVEL = 1
_cfg = _cfg_all   # config.json and OPENPASO_CONFIG_JSON, read and checked above
try:
    LEVEL = int(_cfg.get("level", LEVEL))
    NX = int(_cfg.get("nx", NX))
    NY = int(_cfg.get("ny", NY))
except (ValueError, TypeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON: the level and the mesh keys nx, ny, degree "
                     f"could not be read ({_cfg_exc!r}); fix them, nothing was solved")
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (Q1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE, LAM, MU, B_SRC, OUTER, FACE_OF, TOL, EPS, AX, IFACE_X and COUPLED.
# Leaves:
#   `gridView`  the grid view of the box with NX by NY quadrilaterals: the served lines read its elements.
#   `space`  the two-component Lagrange space of order DEGREE on gridView, its dofs interleaved (node n carries the
#     dofs 2n and 2n + 1): the served lines interpolate into it and read each cell's dofs through its mapper.
#   `x`  the SpatialCoordinate of space: the served lines write the edges' predicates on it.
#   `xd`  the x of every node of space, in node order.
#   `yd`  the y of every node of space, in node order.
#   `outer_n`  an integer array of the nodes on the edges OUTER holds, numbered as the space numbers them: node i lies at
#     (xd[i], yd[i]) and carries the dofs 2i and 2i + 1, where the served lines read its position. Positions gathered in
#     another order number the nodes otherwise: at DEGREE 2 the space lists the grid's vertices first (measured on this
#     install, a Q2 mesh of 4 x 4 cells: a lattice of its nodes numbered row by row kept 1 of its 81 nodes at the
#     space's number, and on Q1 the row-by-row order was the space's).
#   `v`  the test function of space: the Neumann role's lines add the partner's traction with it.
#   `a`  the bilinear form of plane-strain elasticity with LAM and MU, a UFL form with no condition in it.
#   `b_vol`  the linear form of the body force alone, in v: the recovery subtracts it.
#   `b`  the load form, b_vol: the Neumann role's lines add the partner's traction to it.
#   `gdofs`  the writable dof array of the one discrete function hole 2's DirichletBC imposes, holding OUTER's
#     displacement at outer_n's dofs: the Dirichlet role's lines write the partner's displacement into it.
# The lines after it stop when a node outer_n names lies inside the domain by the space's numbering, or when this
# side's nodes do not cover the declared interface from end to end, once.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
gridView = structuredGrid([X0, Y0], [X1, Y1], [NX, NY])
space = lagrange(gridView, order=DEGREE, dimRange=2)
x = SpatialCoordinate(space)

# ── dof -> (node, component) map ──────────────────────────────────────────
# Nodal interpolation of the coordinate functions gives the coordinate of every
# scalar dof; the component pattern is read off a marker field rather than
# assumed. A blocked layout (all x-dofs, then all y-dofs) would pass every
# length check downstream and put the y displacement where the partner reads
# the x one, so this refuses to run rather than export interleaved nonsense.
xy = np.array(space.interpolate(as_vector([x[0], x[1]]), name="coords").as_numpy)
mark = np.array(space.interpolate(as_vector([1.0, 2.0]), name="mark").as_numpy)
if not (np.allclose(mark[0::2], 1.0) and np.allclose(mark[1::2], 2.0)):
    sys.exit("dune-fem vector dof layout is not the expected interleaved "
             "node*2+component; the interface export would be scrambled")
xd, yd = xy[0::2], xy[1::2]                # per-NODE coordinates

outer_n = np.where([any(_g is not None and abs((_x, _y)[FACE_OF[_p][0]]
                                                 - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL
                        for _p, _g in OUTER.items()) for _x, _y in zip(xd, yd)])[0]   # on the held outer edges
u, v = TrialFunction(space), TestFunction(space)


def eps_(w):
    return sym(grad(w))


def sigma(w):
    return 2.0 * MU * eps_(w) + LAM * tr(eps_(w)) * Identity(2)


a = inner(sigma(u), eps_(v)) * dx

# BODY FORCE. B_SRC is sampled at the nodes and carried by a DISCRETE FUNCTION,
# the same device this file uses for the Dirichlet and the interface data, for
# a DUNE-specific reason: a discrete function's dofs are run-time data, so
# editing B_SRC never re-triggers the C++ JIT, where a UFL expression of the
# body force is compiled into the form. This is the source's
# interpolant in this space; its error is of the same order as the
# discretization error itself. B_SRC called on the components of
# SpatialCoordinate is the other route (the served block above): the body
# force itself, each component a UFL expression.
bfun = space.interpolate(as_vector([0.0, 0.0]), name="body_force")
bdofs = bfun.as_numpy
bx, by = B_SRC(xd, yd)                     # xd, yd are the per-NODE coordinates
bdofs[0::2] = np.broadcast_to(np.asarray(bx, float), xd.shape)
bdofs[1::2] = np.broadcast_to(np.asarray(by, float), yd.shape)
# THE VOLUME LOAD ALONE, kept under its own name. The Neumann branch below adds
# the partner's interface term into `b`; the traction recovery at the bottom
# subtracts THIS, on both sides — subtracting the combined form is what made the
# reaction look like zero on the Neumann side.
b_vol = dot(bfun, v) * dx
b = b_vol

# ── boundary indicators ───────────────────────────────────────────────────
on_iface = conditional(lt(abs(x[AX] - IFACE_X), EPS), 1, 0) if COUPLED else 0   # n = 1: no interface

# ONE Dirichlet carrier for BOTH the outer data and the imported interface
# displacement. Its dofs change every iteration; the FORM never does.
gfun = space.interpolate(as_vector([0.0, 0.0]), name="dirichlet_data")
gdofs = gfun.as_numpy
gdofs[:] = 0.0
for _p, _g in OUTER.items():                # each held edge at its data
    if _g is not None:
        _n = outer_n[np.abs(np.asarray((xd, yd)[FACE_OF[_p][0]])[outer_n]
                            - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL]
        gdofs[2 * _n], gdofs[2 * _n + 1] = _g(np.asarray(xd)[_n], np.asarray(yd)[_n])
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# outer_n NUMBERS ITS NODES AS THE SPACE DOES (served): read by the space's numbering, node i at (xd[i], yd[i]) with
#    the dofs 2i and 2i + 1, a node outer_n names lies on an edge of the box, never inside the domain. A held set
#    numbered otherwise names other nodes, most of them inside the domain.
_xy_s = np.column_stack([np.asarray(xd, float), np.asarray(yd, float)])
_n_out = np.unique(np.arange(_xy_s.shape[0])[outer_n])            # the nodes outer_n names, once each
_inside = _n_out[np.all([(_xy_s[_n_out, _a] > _lo + TOL) & (_xy_s[_n_out, _a] < _hi - TOL)
                         for _a, (_lo, _hi) in enumerate(((X0, X1), (Y0, Y1)))], axis=0)]
if len(_inside):
    _i = int(_inside[0])
    raise SystemExit(f"NODE NUMBERS: {len(_inside)} of the {len(_n_out)} nodes outer_n names lie inside the domain, "
                     f"read by the space's numbering (node i at (xd[i], yd[i]), with the dofs 2i and 2i + 1): node "
                     f"{_i} lies at ({_xy_s[_i, 0]:g}, {_xy_s[_i, 1]:g}). A node of an edge OUTER holds lies on the "
                     "box's boundary: outer_n numbers its nodes as the space does, and positions gathered in another "
                     "order number them otherwise (at degree 2, for one, a lattice of the box's nodes numbered row by "
                     "row, where the space lists the grid's vertices first). Nothing was solved.")

# ── THE HELD OUTER EDGES, AS THE FORM READS THEM (served) ─ keep this block. on_outer is 1 on the outer edges OUTER
#    holds and 0 elsewhere, written on x (the SpatialCoordinate of your space) at the coordinate identity EPS: the
#    indicator the one DirichletBC below holds the outer data by. It is the outer data's, so it is served here, and
#    no hole defines it.
on_outer = 0                               # the outer edges OUTER holds
for _p in [_q for _q, _g in OUTER.items() if _g is not None][::-1]:
    on_outer = conditional(lt(abs(x[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]), EPS),
                           1, on_outer)

# ── THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this
#    block. Which nodes lie on the interface is the coupling's bookkeeping, not the solve's: they are read here from
#    the space's own nodes (xd, yd: node n carries the dofs 2n and 2n + 1), never built in a hole: iface_n, every
#    node on the declared line, sorted along it; y_if their coordinate along it (x on a horizontal line: the name is
#    the vertical case's); a mesh that does not cover the line from end to end, once, stops there. The boundary
#    indicators below are written on AX and AL, so they follow IFACE_AXIS. THE TWO INTERFACE CORNERS BELONG TO THE
#    OUTER BOUNDARY, ON BOTH SIDES, where the outer data hold the faces the interface ends on (END_HELD): they carry a
#    prescribed displacement in the un-split problem, so they stay Dirichlet in both subproblems (handed to the
#    interface they leave the Neumann side well posed and converging, a few percent off -- measured on the sibling
#    participants, 4.7% in the interface displacement and 28% in the interface traction, on a coupling whose residual
#    reached 1e-10 and whose flux balanced); they are still exported: iface_bc_n is iface_n without them, in the same
#    order.
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _rows, _at = interface_nodes(np.column_stack([xd, yd]), TOL, AX, IFACE_X, (ALO, AHI))
    iface_n, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    _ends = (((np.abs(y_if - ALO) <= TOL) & END_HELD[0])
             | ((np.abs(y_if - AHI) <= TOL) & END_HELD[1]))             # the interface's ends the outer data hold
    iface_bc_n = iface_n[~_ends]

# THE CELLS IN VTK ORDER. DUNE-fem's Lagrange space numbers an element's nodes at the lattice points (i/k, j/k) of its
# reference element -- the square [0, 1]^2, or the triangle (0, 0), (1, 0), (0, 1) (i + j <= k) -- lexicographically,
# x fastest (dune/fem/space/lagrange/genericlagrangepoints.hh: a square the product of two lines, its first factor
# fastest, a line's points 0, 1/k, .., 1 in order; a triangle its rows of rising y); vtk_permutation puts that order
# into VTK's. In that order an element's nodes on one of its edges are that edge's points in order along it.
from openpaso_interface import vtk_permutation
_lex = {_s: vtk_permutation([(_i / DEGREE, _j / DEGREE) for _j in range(DEGREE + 1) for _i in range(DEGREE + 1)
                             if not _s or _i + _j <= DEGREE]) for _s in (False, True)}   # a square, a triangle
_line = vtk_permutation([(_j / DEGREE,) for _j in range(DEGREE + 1)])
# the interface cells: each element's nodes on the interface, where they form an edge of it, as positions in iface_n,
# in VTK's line order [end, end, mid]; the vector space's dofs are interleaved (node n carries dofs 2n, 2n + 1), so
# a node is its even dof / 2
_pos, _map = ({int(_d): _i for _i, _d in enumerate(iface_n)} if COUPLED else {}), space.mapper()
iface_cells = [[_c[_a] for _a in _line]
               for _c in ([_pos[int(_d) // 2] for _d in _map(_e) if int(_d) % 2 == 0 and int(_d) // 2 in _pos]
                          for _e in gridView.elements) if len(_c) == DEGREE + 1] if COUPLED else []

if not COUPLED:                                    # the n = 1 case: no partner; every face of the box is an
    bc_where = on_outer                            # outer face, held where the outer data hold it
elif SIDE == "dirichlet":
    u_if = sample(imp, "values", (UI_X, UI_Y), y_if, iface_cells)
    gdofs[2 * iface_bc_n] = u_if[~_ends, 0]
    gdofs[2 * iface_bc_n + 1] = u_if[~_ends, 1]
    # the interface corners the outer data hold keep the OUTER value already written above
    bc_where = conditional(lt(abs(x[AX] - IFACE_X), EPS), 1, on_outer)
else:
    t_if = sample(imp, "normal_fluxes", (TI_X, TI_Y), y_if, iface_cells)
    tfun = space.interpolate(as_vector([0.0, 0.0]), name="iface_traction")
    tdofs = tfun.as_numpy
    tdofs[:] = 0.0
    tdofs[2 * iface_n] = t_if[:, 0]
    tdofs[2 * iface_n + 1] = t_if[:, 1]
    # APPLY the partner's numbers UNCHANGED (+ integral(g . v) ds_interface).
    # `b_vol` above still holds the VOLUME load alone — the traction recovery
    # subtracts that, not this, and the distinction is the whole point.
    b = b + conditional(lt(abs(x[AX] - IFACE_X), EPS), dot(tfun, v), 0.0) * ds
    bc_where = on_outer

# Uses: a, b, space, the discrete function whose dofs gdofs holds, and bc_where (the held outer edges, with the
#   interface on the Dirichlet role).
# Leaves:
#   `scheme`  the scheme solved with, its one DirichletBC holding that discrete function where bc_where is 1: the
#     served lines read which dofs it holds, its dirichletBlocks.
#   `uh`  the solved displacement, a discrete function of space.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when a value of the solved field is not finite, when an exported value or traction is not finite,
# when on the Neumann role the recovered interface load is zero in floating point at every interface node no outer value
# holds, while the import's own load there is not, when on the Dirichlet role the exported traction is not zero and is
# the partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# THE SOLVE IS DIRECT (SuiteSparse UMFPACK): a Krylov solve at dune-fem's default tolerance, which no declaration states,
# left the elastic side's exact Q2 traction 4.9e-9 off (17 times the readiness check's bound; a direct solve: 4.9e-15)
scheme = galerkin([a == b, DirichletBC(space, gfun, bc_where)], solver=("suitesparse", "umfpack"))
uh = space.interpolate(as_vector([0.0, 0.0]), name="displacement")
scheme.solve(target=uh)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, after the hole that builds the scheme and
#   solves, and before anything is recovered, exported or written, from the scheme itself: DUNE-fem keeps the dofs a
#   scheme's DirichletBCs hold in scheme.dirichletBlocks, one block per node with one entry per component, above 0 where
#   held (measured on dune-fem 2.12.0: there from the scheme's construction on, the same after the solve; a scheme with
#   no DirichletBC has none), and a held dof carries the value the solved field has there. Held values are imposed
#   values: a dof held on an outer edge carries that edge's data at its own point, to the floating-point zero.
from openpaso_interface import held_boundary_reason
_blk = getattr(scheme, "dirichletBlocks", None)
_why = held_boundary_reason(np.column_stack([xd, yd]), [[_c > 0 for _c in _b] for _b in _blk] if _blk is not None
                            else [[False, False]] * len(xd), OUTER, ((X0, X1), (Y0, Y1)), TOL, _GAMMA,
                            SIDE == "dirichlet", values=np.asarray(uh.as_numpy, float).reshape(-1, 2), cfg=_cfg_all,
                            unknowns=("ux", "uy"))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a DirichletBC of your scheme holds "
                     f"(scheme.dirichletBlocks): its DirichletBCs must hold exactly the edges the outer data hold"
                     + (", and the interface" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface" if COUPLED else "") + ". Nothing was exported or written.")
from openpaso_interface import refuse_non_finite
refuse_non_finite(uh.as_numpy)   # served: a solved field that is not finite stops every side here, with one code too

# Interface traction export q_out = -(sigma . n_own).
#
# WHY NOT AN L2 PROJECTION OF THE STRESS. That is what this file and its
# siblings used to do on the Neumann side: project -(sigma(u_h) . n_own) over
# the whole subdomain and sample it at the interface. The gradient of a P1/Q1
# solution — and therefore the stress — is only O(h) accurate ON the boundary;
# the superconvergence points are interior, and the boundary trace is exactly
# what the coupling reads. Measured against a manufactured solution with a known
# exact interface traction, the projection converges at order ~1 while the
# consistent traction below converges at ~2, so the recovery, not the physics
# and not the partner, was setting the answer.
#
# THE CONSISTENT (REACTION) TRACTION — ONE FORMULA, BOTH SIDES. From
#     a(u,v) - (f,v) = int_dOmega (sigma(u) . n) . v ds = -int_Gamma q_out . v ds
# (the second equality is this file's sign convention, q_out = -(sigma . n_own))
# it follows that for every vector basis function phi_i on the interface
#     int_Gamma q_out . phi_i ds = -r_i,   r = A u_h - b_vol
# with r the UNCONSTRAINED residual and b_vol the VOLUME load ALONE: the body
# force and nothing from the interface. Drop the body force and the reaction is
# wrong by the load it carries; leave the interface term in and the Neumann side
# reads back zero.
#
# THAT SECOND FAILURE IS WHY THERE IS NO LONGER A SECOND BRANCH HERE. Using this reaction on the Dirichlet side and the projected stress on the Neumann side rests on the reasoning that the Neumann interface dofs are free, so r
# comes out ~0 there. That holds only when the residual is taken against a load
# that ALREADY CONTAINS the interface term. Against b_vol those same rows carry
# exactly the interface functional the partner applied, int_Gamma t . phi_i ds,
# so the export comes back as -t — this file's sign convention, the two sides'
# tractions cancelling. On the Dirichlet side there is no interface term, so
# b == b_vol and the two cases are one expression.
#
# WHAT IS MEASURED, AND WHAT IS ONLY ALGEBRA. Handing the NEUMANN side a
# traction and asking for it back is an ASSEMBLY IDENTITY, not a convergence
# test: on free interface rows r = A u - b_vol IS M_Gamma g, so the export is
# the L2 projection of -g onto the trace space for ANY correct assembly of ANY
# equation: no evidence of an order. That fixture is kept
# (tests/test_interface_flux_recovery.py) for what it really tests: sign
# convention, interface weight, facet set, and the interleaved-dof mapping
# below.
#
# THE ORDER is measured on the DIRICHLET side against an ANALYTIC interface
# flux the participant is never handed
# (tests/test_interface_flux_converges_to_a_known_exact_flux.py). FEniCSx, the
# scalar conduction version of this same formulation, 8/16/32/64 uniform
# meshes, max error over interior interface nodes:
#     2.889e-01  7.243e-02  1.814e-02  4.556e-03   ORDER 1.996  1.998  1.993
# and only first order (1.10, 1.06, 1.04) at the two nodes where the interface
# meets the outer boundary. There is no VECTOR measurement against an analytic
# traction, and none is claimed.
#
# THE RETIRED L2-PROJECTED GRADIENT, in the norms it was measured in: order ~1
# in the interior AWAY FROM THE ENDS (0.93), 0.50 in rms, and non-convergent in
# the max norm that includes the near-end nodes, where it stalls at 2.6 against
# a true flux of size 2 to 5. It was written up as a flat "order 0.00, it never
# converges", which was true of one norm only. Not re-measured since the branch
# was deleted.
#
# `scheme` cannot supply r: it carries the DirichletBC and so overwrites exactly
# the constrained rows that ARE the reaction. A second operator built from the
# SAME forms MINUS the DirichletBC gives the unconstrained residual in one
# application. The dofs are interleaved: idx carries a node's (x, y) dof pair.
if COUPLED:                                 # the n = 1 case recovers no interface traction
    op_free = operator_galerkin([a == b_vol])   # volume load, no DirichletBC
    rfun = space.interpolate(as_vector([0.0, 0.0]), name="residual")
    op_free(uh, rfun)                           # r = A u_h - b_vol
    r = np.array(rfun.as_numpy)

    idx = np.column_stack([2 * iface_n, 2 * iface_n + 1])

    # THE CONSISTENT DENSITY: int Q . phi_i ds = -r_i at every interface node. An
    # interface corner the outer data hold is on the outer Dirichlet boundary ON BOTH SIDES
    # (found by position, _ends, so an outer_n that leaves it out does not let it through):
    # its row carries the OUTER reaction too, so it is dropped, its end value the
    # degree-k polynomial through the next k + 1 nodes (openpaso_density).
    from openpaso_density import trace_density
    suspect = _ends | np.isin(iface_n, outer_n)
    Q = np.asarray(trace_density(y_if, iface_cells, -r[idx], suspect))

ud = np.array(uh.as_numpy)
if COUPLED:
    U = np.column_stack([ud[2 * iface_n], ud[2 * iface_n + 1]])
    print(f"[dune {SIDE}] interface n={len(U)} "
          f"ux=[{U[:, 0].min():.6g},{U[:, 0].max():.6g}] "
          f"uy=[{U[:, 1].min():.6g},{U[:, 1].max():.6g}] "
          f"tx=[{Q[:, 0].min():.6g},{Q[:, 0].max():.6g}] "
          f"ty=[{Q[:, 1].min():.6g},{Q[:, 1].max():.6g}]")

# exports.json LAST: the driver takes its existence as proof of success.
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
    print(f"\nNDOF = {int(len(np.array(uh.as_numpy)))}")
except Exception as _ndof_exc:
    print(f"[dune] could not report NDOF: {_ndof_exc!r}. Your task's"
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
        for _i in range(len(xd)):
            _f.write(f"{_num(xd[_i])},{_num(yd[_i])},{_num(ud[2 * _i])},{_num(ud[2 * _i + 1])}\n")
    # THE LEVEL'S CELLS (cells_level<k>.json beside the field file): every element, its nodes (the rows of the field
    # file; a node is its even dof / 2) in VTK order
    from openpaso_interface import write_cells
    _map = space.mapper()
    write_cells(f"cells_level{LEVEL}.json",
                [[_n[_a] for _a in _lex[_e.type.isSimplex]]
                 for _e, _n in ((_e, [int(_d) // 2 for _d in _map(_e) if int(_d) % 2 == 0])
                                for _e in gridView.elements)], DEGREE)
    # THE INTERFACE FILE (the contract): this side's own displacement and its own traction t = sigma(u) n (P N at a
    # declared finite strain) at the
    # interface points (config.json "interface_points": the points, as their list or by the name of the CSV file
    # that holds them, read by openpaso_interface.declared_interface_points, the one reader; else every node of its
    # interface cells), each evaluated by DUNE-fem
    # in an element of this grid that contains the point (its local function and jacobian), with this side's outward
    # normal S e_AX -- not the traction it exports or receives.
    if COUPLED:                                      # the n = 1 case has no interface file
        from openpaso_interface import declared_interface_points
        _pts = declared_interface_points(_cfg)
        if _pts is None:
            _ys = np.sort(np.asarray(y_if, float))                 # every node of the interface cells, once per
            _ys = _ys[np.concatenate([[True], np.diff(_ys) > TOL])]   # coordinate identity
            _pts = [((float(IFACE_X), float(_m)) if AX == 0 else (float(_m), float(IFACE_X))) for _m in _ys]
        _n_out = np.zeros(2)
        _n_out[AX] = S
        # the traction of the model config.json declares: sigma(u) n at small strain (the default), the first Piola
        # traction P N at "kinematics": "finite_strain" (openpaso_interface.first_piola_traction, as openPASO's checks)
        _kin = _cfg.get("kinematics") or "small_strain"          # one problem_data admits above
        from openpaso_interface import first_piola_traction
        _elems = list(gridView.elements)
        with open(f"interface_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,ux,uy,tx,ty\n")
            for _px, _py in _pts:
                _hit = None
                for _e in _elems:      # the element holding the point: its local point, clipped to the reference
                    _loc = _e.geometry.toLocal(np.array([_px, _py], float))   # cell, maps back to the point (TOL)
                    _back = _e.geometry.toGlobal(np.clip([float(_c) for _c in _loc], 0.0, 1.0))
                    if max(abs(float(_back[0]) - _px), abs(float(_back[1]) - _py)) <= TOL:
                        _hit = (_e, _loc)
                        break
                if _hit is None:
                    raise ValueError(f"no element of this grid contains the interface point ({_px:g}, {_py:g})")
                _lf = uh.localFunction(_hit[0])
                _uv = _lf(_hit[1])
                _jac = _lf.jacobian(_hit[1])
                _G = np.array([[float(_jac[_i][_j]) for _j in range(2)] for _i in range(2)])   # du_i / dx_j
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
    print(f"[dune_elastic per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")

# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a traction of ~0); and a traction that is the
#    partner's array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(U, float).ravel()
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
        from dune.fem.operator import linear as _chk_linear
        _chk_A = _chk_linear(op_free)                 # the unconstrained operator op_free applies, assembled
        op_free.jacobian(uh, _chk_A)
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_ids = np.asarray(idx, int)[_chk_on]                 # their dofs, one per component
        _chk_zr = REL_FLOOR * (abs(_chk_A.as_numpy) @ np.abs(np.asarray(uh.as_numpy, float))
                               + np.abs(np.asarray(assemble(b_vol).as_numpy, float)))[_chk_ids]
        _chk_ri = np.abs(np.asarray(r, float)[_chk_ids])
        _chk_fi = np.abs(_cell_load(y_if, iface_cells, t_if)[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface traction is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported traction makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied load can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.any(_chk_flux) and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement",
        "degree": DEGREE,               # the trace's Lagrange degree along the interface
        "n_points": int(len(iface_n)),
        "coordinates": [([float(IFACE_X), float(yy)] if AX == 0 else [float(yy), float(IFACE_X)])
                        for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
        "values": [[float(a_), float(b_)] for a_, b_ in U],
        "normal_fluxes": [[float(a_), float(b_)] for a_, b_ in Q],
    }), indent=2))
