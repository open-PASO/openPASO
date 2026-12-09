"""DUNE-fem participant for the openPASO `couple` driver.

Steady heat conduction  -div(k grad T) + c T = f  on one rectangular subdomain, the problem's data from
config.json alone (no value of the problem is in this file).
CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.
"""
import json
import os
from pathlib import Path

import numpy as np
from dune.grid import structuredGrid
from dune.fem import assemble
from dune.fem.space import lagrange
import dune.fem.scheme as _schemes


def _with_its_lines(scheme):
    """DUNE-fem's own console lines, on in every scheme built here (served): a scheme prints them only where it is told to
    (measured; no global switch does it), and this script's console is what shows which code ran the side."""
    def build(*forms, parameters=None, **kw):
        return scheme(*forms, parameters={"linear.verbose": True, **(parameters or {})}, **kw)
    return build


_schemes.galerkin = _with_its_lines(_schemes.galerkin)
from dune.fem.scheme import galerkin  # noqa: E402
from dune.fem.operator import galerkin as operator_galerkin
from dune.ufl import DirichletBC
from ufl import (TrialFunction, TestFunction, SpatialCoordinate,
                 conditional, dot, ds, dx, grad, lt)

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the reaction, the source, the outer data) come from config.json alone, read by the served block THE
#    PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves, naming the key.
#    As shipped this is the LEFT / Dirichlet side; the payload that served
#    this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh (config.json's nx, ny set it per level)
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
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the
#    box x0 .. y1; a domain stated by "regions" stops it), K (k: one number, or the 2x2 matrix as nested rows,
#    as_matrix(K) in UFL), REACTION (the c of + c T: 0 where config.json states no "reaction", the equation's term
#    absent), F_SRC (source_expr: a function of NumPy arrays x, y returning one array of their shape) and T_OUTER
#    (outer, read in its form by the outer-data block below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, k_forms=("number", "matrix"), need=("box", "k", "source_expr", "outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, REACTION, F_SRC, T_OUTER = _D["k"], _D["reaction"], _D["source"], _cfg.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (Q1) and 2 (Q2)")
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
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
if COUPLED:
    OUTER_X = LO if abs(IFACE_X - HI) < abs(IFACE_X - LO) else HI
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S * e_AX
from openpaso_interface import coord_tol   # the boundary indicators' coordinate identity: coord_tol of the print
EPS = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # digits config.json declares
# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x and y holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y), or to None where the edge
#    is natural; an edge the per-edge data do not name stops this script, it is never guessed. Your solve holds
#    exactly the edges OUTER holds, each at its data (outer_dofs: every dof it holds).
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))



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
    cells, index lists into y; the partner's are its exports.json "cells", index lists into its coordinates)."""
    if not imp or not imp.get("coordinates"):
        return np.full(len(y), float(fallback))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    vs = np.asarray(imp.get(key, []), float).ravel()
    if vs.size != ys.size:
        return np.full(len(y), float(fallback))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp["degree"], essential=(key == "values"), cells=cells,
                                  src_cells=imp["cells"]), float)


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE, K, REACTION, F_SRC, OUTER, FACE_OF, EPS, AX, AL, IFACE_X and
#   COUPLED.
# Leaves:
#   `gridView`  the grid view of the box with NX by NY quadrilaterals: the served lines read its elements.
#   `space`  the Lagrange space of order DEGREE on gridView: the served lines interpolate into it and read each
#     cell's dofs through its mapper.
#   `x`  the SpatialCoordinate of space: the served lines write the interface's predicate on it.
#   `xd`  the x of every dof of space, in dof order.
#   `yd`  the y of every dof of space, in dof order.
#   `iface_dofs`  an integer array of the dofs on the interface line, in order along it (none with no interface).
#   `y_if`  the coordinate along the interface of each of those dofs.
#   `outer_dofs`  an integer array of the dofs of the edges OUTER holds.
#   `v`  the test function of space: the Neumann role's lines add the partner's flux with it.
#   `a`  the bilinear form of conduction with K and the reaction, a UFL form with no condition in it.
#   `b_vol`  the linear form of the source alone, in v: the recovery subtracts it.
#   `b`  the load form, b_vol: the Neumann role's lines add the partner's flux to it.
#   `bcs`  a list of DirichletBC holding OUTER's data on exactly the edges OUTER holds (empty where none is held): the
#     Dirichlet role's lines append the interface's.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
gridView = structuredGrid([X0, Y0], [X1, Y1], [NX, NY])
space = lagrange(gridView, order=DEGREE)
x = SpatialCoordinate(space)

# dof -> coordinate map: nodal interpolation of the coordinate functions
xd = np.array(space.interpolate(x[0], name="xcoord").as_numpy)
yd = np.array(space.interpolate(x[1], name="ycoord").as_numpy)
# the interface's dofs on the line its declaration fixes (x[AX] = IFACE_X), in order along it (x[AL]); y_if is that
# coordinate along the interface, whichever axis it runs on
iface_dofs = np.where(np.abs((xd, yd)[AX] - IFACE_X) < EPS)[0] if COUPLED else np.zeros(0, int)   # n = 1: none
iface_dofs = iface_dofs[np.argsort((xd, yd)[AL][iface_dofs])]
y_if = (xd, yd)[AL][iface_dofs]
_on = {_p: np.abs((xd, yd)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < EPS
       for _p, _g in OUTER.items() if _g is not None}                  # the dofs of each edge OUTER holds
outer_dofs = np.where(np.any(list(_on.values()), axis=0))[0] if _on else np.zeros(0, int)

u, v = TrialFunction(space), TestFunction(space)
# THE REACTION, as the served DUNE scaffold takes it: config.json "reaction" (REACTION above, read by problem_data; 0
# where config.json states none, the term then zero) is the c of -div(k grad T) + c T = f, the term + c T v in the
# form, its coefficient a UFL constant: a bare float folds, and 0.0 * u * v * dx is a domainless Zero the scheme cannot
# integrate (the scaffold's C_UFL, measured there)
from dune.ufl import Constant
from ufl import as_matrix
C_UFL = Constant(REACTION, name="c")
# K one number, or the 2x2 matrix as nested rows (as_matrix(K) in UFL, as the header says): -div(K grad T)
a = dot((as_matrix(K) if np.ndim(K) == 2 else K) * grad(u), grad(v)) * dx + C_UFL * u * v * dx

# SOURCE. F_SRC is sampled at the nodes and carried by a DISCRETE FUNCTION,
# the same device this file uses for the interface data, for a DUNE-specific
# reason: a discrete function's dofs are run-time data, so editing F_SRC never
# re-triggers the C++ JIT, where a UFL expression of the source is compiled
# into the form. `Constant(F_SRC, ...)`, which
# used to stand here, kept the form safe but held ONE NUMBER for the whole
# subdomain: a source that varies with position could not be written at all.
# This is the source's interpolant in this space; its error is of the same order
# as the discretization error itself. F_SRC called on the components of
# SpatialCoordinate is the other route (the served block above): the source
# itself as a UFL expression.
ffun = space.interpolate(0, name="f_src")
fdofs = ffun.as_numpy
fdofs[:] = np.broadcast_to(np.asarray(F_SRC(xd, yd), float), xd.shape)
# THE VOLUME LOAD ALONE, kept under its own name. The Neumann branch adds the
# partner's interface term into `b`; the flux recovery at the bottom subtracts
# THIS, on both sides — subtracting the combined form is what made the reaction
# look like zero on the Neumann side.
b_vol = ffun * v * dx
b = b_vol

# THE OUTER EDGES OUTER HOLDS, each at its data: one number where they hold one, else a discrete function carrying
# each held dof's datum
_where = 0
for _p in list(_on)[::-1]:
    _where = conditional(lt(abs(x[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]), EPS), 1,
                         _where)
_one = {getattr(OUTER[_p], "constant", None) for _p in _on}
if len(_one) == 1 and None not in _one:
    _gout = _one.pop()
else:
    _gout = space.interpolate(0, name="outer_data")
    for _p, _m in _on.items():
        _gout.as_numpy[_m] = OUTER[_p](xd[_m], yd[_m])
bcs = [DirichletBC(space, _gout, _where)] if _on else []
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# coupling data carrier: a discrete function whose interface dofs hold the
# imported samples (the FORM never changes between iterations -> no re-JIT)
gfun = space.interpolate(0, name="iface_data")
gdofs = gfun.as_numpy
gdofs[:] = 0.0

# THE CELLS IN VTK ORDER. DUNE-fem's Lagrange space numbers an element's dofs at the lattice points (i/k, j/k) of its
# reference element -- the square [0, 1]^2, or the triangle (0, 0), (1, 0), (0, 1) (i + j <= k) -- lexicographically,
# x fastest (dune/fem/space/lagrange/genericlagrangepoints.hh: a square the product of two lines, its first factor
# fastest, a line's points 0, 1/k, .., 1 in order; a triangle its rows of rising y); vtk_permutation puts that order
# into VTK's. In that order an element's dofs on one of its edges are that edge's points in order along it.
from openpaso_interface import vtk_permutation
_lex = {_s: vtk_permutation([(_i / DEGREE, _j / DEGREE) for _j in range(DEGREE + 1) for _i in range(DEGREE + 1)
                             if not _s or _i + _j <= DEGREE]) for _s in (False, True)}   # a square, a triangle
_line = vtk_permutation([(_j / DEGREE,) for _j in range(DEGREE + 1)])
# the interface cells: each element's dofs on the interface, where they form an edge of it, as positions in
# iface_dofs, in VTK's line order [end, end, mid] (the n = 1 case has none)
_pos, _map = ({int(_d): _i for _i, _d in enumerate(iface_dofs)} if COUPLED else {}), space.mapper()
iface_cells = [[_c[_a] for _a in _line]
               for _c in ([_pos[int(_d)] for _d in _map(_e) if int(_d) in _pos] for _e in gridView.elements)
               if len(_c) == DEGREE + 1] if COUPLED else []

if not COUPLED:
    pass                                           # the n = 1 case: no partner, nothing applied at an interface
elif SIDE == "dirichlet":
    gdofs[iface_dofs] = sample(imp, "values", T_INIT, y_if, iface_cells)
    bcs.append(DirichletBC(space, gfun,
                           conditional(lt(abs(x[AX] - IFACE_X), EPS), 1, 0)))
else:
    gdofs[iface_dofs] = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
    # APPLY the partner's number unchanged: + int(g*v) ds on the interface
    b = b + conditional(lt(abs(x[AX] - IFACE_X), EPS), gfun * v, 0.0) * ds

# Uses: a, b, bcs and space.
# Leaves:
#   `scheme`  the scheme solved with, its DirichletBCs bcs: the served lines read which dofs they hold, its
#     dirichletBlocks.
#   `uh`  the solved temperature, a discrete function of space.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when a value of the solved field is not finite, when an exported value or flux is not finite, when
# on the Neumann role the recovered interface load is zero in floating point at every interface node no outer value
# holds, while the import's own load there is not, when on the Dirichlet role the exported flux is the partner's array
# negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# THE SOLVE IS DIRECT (SuiteSparse UMFPACK): a Krylov solve at dune-fem's default tolerance, which no declaration states,
# left the elastic side's exact Q2 traction 4.9e-9 off (17 times the readiness check's bound; a direct solve: 4.9e-15)
scheme = galerkin([a == b] + bcs, solver=("suitesparse", "umfpack"))
uh = space.interpolate(0, name="temperature")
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
                            else [[False]] * len(xd), OUTER, ((X0, X1), (Y0, Y1)), EPS, _GAMMA, SIDE == "dirichlet",
                            values=np.asarray(uh.as_numpy, float), cfg=_cfg)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a DirichletBC of your scheme holds "
                     f"(scheme.dirichletBlocks): its DirichletBCs must hold exactly the edges the outer data hold"
                     + (", and the interface" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface" if COUPLED else "") + ". Nothing was exported or written.")
from openpaso_interface import refuse_non_finite
refuse_non_finite(uh.as_numpy)   # served: a solved field that is not finite stops every side here, with one code too

# Outward normal flux density q = -(k grad T).n on the interface.
#
# WHY NOT AN L2 PROJECTION OF THE GRADIENT. That is: project -k dT/dx over the whole subdomain and sample it at the interface. The
# gradient of a P1/Q1 solution is only O(h) accurate ON the boundary — the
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
# with r the UNCONSTRAINED residual. `scheme` cannot supply it: it carries the
# DirichletBCs and so overwrites exactly the constrained rows that ARE the
# reaction. A second operator built from the SAME form MINUS the bcs gives the
# unconstrained residual in one application. The density whose functional
# this is (M qn = -r, M the interface mass) is what the partner applies
# (openpaso_density).
# ONE FORMULA, BOTH SIDES. Using the reaction on the Dirichlet side and an L2-projected gradient on the Neumann side rests on the reasoning that the Neumann interface dofs are free so r comes out ~0 there. That holds
# only when the residual is taken against a load that ALREADY CONTAINS the
# interface term. Against the VOLUME load alone those same rows carry exactly
# the interface functional the partner applied. On the Dirichlet side there is
# no interface term, so b == b_vol and the two cases are one expression.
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
# THE RETIRED L2-PROJECTED GRADIENT, in the norms it was measured in: order ~1
# in the interior AWAY FROM THE ENDS (0.93), 0.50 in rms, and non-convergent in
# the max norm that includes the near-end nodes, where it stalls at 2.6 against
# a true flux of size 2 to 5. It was written up as a flat "order 0.00, it never
# converges", which was true of one norm only. Not re-measured since the branch
# was deleted.
if COUPLED:                                 # the n = 1 case recovers no interface flux
    op_free = operator_galerkin([a == b_vol])   # volume load, no DirichletBC
    rfun = space.interpolate(0, name="residual")
    op_free(uh, rfun)                           # r = A u_h - b_vol
    r = np.array(rfun.as_numpy)

    # THE CONSISTENT DENSITY: int Q phi_i ds = -r_i at every interface node. An end
    # node an outer value also holds carries that boundary's reaction too: its row
    # is dropped, its value the degree-k polynomial through the next k + 1 nodes
    # (openpaso_density).
    # outer_dofs AS DOF NUMBERS: np.isin reads a Python set as ONE object and matches
    # nothing (measured: the corner values went out unreplaced).
    from openpaso_density import trace_density
    suspect = np.isin(iface_dofs, sorted(outer_dofs) if isinstance(outer_dofs, (set, frozenset)) else outer_dofs)
    Q = np.asarray(trace_density(y_if, iface_cells, -r[iface_dofs], suspect))
T_dofs = np.array(uh.as_numpy)

# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                         # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(T_dofs[iface_dofs], float).ravel()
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
        _chk_ids = np.asarray(iface_dofs, int)[_chk_on]
        _chk_zr = REL_FLOOR * (abs(_chk_A.as_numpy) @ np.abs(np.asarray(uh.as_numpy, float))
                               + np.abs(np.asarray(assemble(b_vol).as_numpy, float)))[_chk_ids]
        _chk_ri = np.abs(np.asarray(r, float)[_chk_ids])
        _chk_fi = np.abs(_cell_load(y_if, iface_cells, np.asarray(gdofs, float)[np.asarray(iface_dofs, int)])[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface flux is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported flux makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN, printed
# PER LEVEL. It is how anyone checking the result tells a refined mesh from the same mesh run
# three times, and a number inside a prose sentence does not count. The
# LEADING NEWLINE is deliberate: a program that writes to the terminal
# without a trailing newline glues its text onto the front of the next
# line, and an X11 warning has done exactly that here, turning a correct
# line into 'Invalid MIT-MAGIC-COOKIE-1 keyNDOF = 113'. Do not add a
# second one in front of the captured log: the FIRST such line in the file wins,
# so a hand-written one overrides this real count.
try:
    print(f"\nNDOF = {int(len(np.array(uh.as_numpy)))}")
except Exception as _ndof_exc:
    print(f"[dune] could not report NDOF: {_ndof_exc!r}. Your task's execution"
          f" log needs `NDOF = <integer>` on a line of its own, so print your"
          f" own degree-of-freedom count here.")

# PER-LEVEL PERSISTENCE: this level's field and its cells (cells_level<k>.json: every element, its dofs -- the
# rows of the field file -- in VTK order), and its interface file (the contract): this side's own trace
# and own outward conormal flux at the interface points (config.json "interface_points", else its interface
# cells' nodes), each from an element of its own grid containing the point -- not the flux it exports.
# A failed dump keeps none of these files and costs no solve.
try:
    from openpaso_interface import number_format       # the digits config.json declares (17 where none)
    _num = number_format(_cfg.get("print_digits"))
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,u\n")
        for _i in range(len(T_dofs)):
            _f.write(f"{_num(xd[_i])},{_num(yd[_i])},{_num(T_dofs[_i])}\n")
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _map = space.mapper()
    _cells = [[int(_m[_a]) for _a in _lex[_e.type.isSimplex]]
              for _e, _m in ((_e, list(_map(_e))) for _e in gridView.elements)]
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    if COUPLED:                                    # the n = 1 case has no interface file
        write_side_interface(f"interface_level{LEVEL}.csv",
                             OwnElements(list(zip(xd, yd)), _cells, DEGREE),
                             [float(_t) for _t in T_dofs],
                             [((IFACE_X, ALO), (IFACE_X, AHI)) if AX == 0 else ((ALO, IFACE_X), (AHI, IFACE_X))], _cfg,
                             k=K)
except Exception as _dump_exc:
    for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
        Path(_partial).unlink(missing_ok=True)
    print(f"[dune per-level dump] level {LEVEL} dump failed: {_dump_exc!r}; exports.json is still written, "
          f"but this level has no field file to hand in.")

if COUPLED:                                        # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "degree": DEGREE,               # the trace's Lagrange degree along the interface
        "n_points": int(len(iface_dofs)),
        "coordinates": [([float(IFACE_X), float(yy)] if AX == 0 else [float(yy), float(IFACE_X)])
                        for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
        "values": [float(t) for t in T_dofs[iface_dofs]],
        "normal_fluxes": [float(q) for q in Q],
    }), indent=2))
