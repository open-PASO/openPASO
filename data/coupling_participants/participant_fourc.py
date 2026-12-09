"""4C participant for the openPASO `couple` driver (Scalar_Transport = conduction).

4C is a compiled YAML-in / VTU-out code with no Python API, so a participant is
a small Python WRAPPER: write the deck from imports.json, run the 4C binary,
read the VTU back, write exports.json.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.
Needs `meshio` and `numpy` in whatever interpreter runs this wrapper — that is
openPASO's own interpreter, NOT the 4C binary.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key: a template
#    holds no problem's values, and a boundary condition is a value.
#    As shipped this is the LEFT / Dirichlet side; the payload that served
#    this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import T, export flux) | "neumann"
PARTNER   = "right"       # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 46, 26        # SETTING: this subdomain's OWN mesh, cells per direction (config.json's nx, ny per level)
T_INIT    = 310.0         # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux
FOURC_BIN = "4C"          # SETTING: the 4C binary path `discover(query='list')` prints
FOURC_LD  = ""            # SETTING: 4C dependency lib dir, or "" to inherit the env
SRC_DEG_MAX = 8           # SETTING: highest total degree tried when fitting F_SRC
# ─────────────────────────────────────────────────────────────────────────

# ./config.json (or OPENPASO_CONFIG_JSON) {"level", "nx", "ny"} overrides these (level names the dumps); the element is
# config.json's ("element" or "degree": declared_degree, below).
try:
    _cfg = {**json.loads(Path("config.json").read_text() if Path("config.json").is_file() else "{}"),
            **json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}")}
    LEVEL, NX, NY = (int(_cfg.get(k, v)) for k, v in (("level", 1), ("nx", NX), ("ny", NY)))
except (ValueError, TypeError) as _e:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON could not be read ({_e}); nothing solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the
#    box x0 .. y1), K (k: one number, the DIFFUSIVITY of MAT_scatra; the served residual check takes it), F_SRC
#    (source_expr: a function of NumPy arrays x, y returning one array of their shape; 4C takes a source only as a
#    symbolic expression, so src_expr() fits a polynomial of total degree <= SRC_DEG_MAX on the node lattice and
#    ABORTS when the fit does not reproduce it, np.sin say) and T_OUTER (outer, read by the outer-data block below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, k_needed=True, need=("box", "k", "source_expr", "outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, F_SRC, T_OUTER = _D["k"], _D["source"], _cfg.get("outer")
print(_D["said"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: served are 1 (QUAD4) and 2 (QUAD9)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
MX, MY = DEGREE * NX, DEGREE * NY        # node lattice

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge of its box, x = X0 or x = X1
#    (box_edge). NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no
#    imports.json and writes no exports.json and no interface file; its export self-check does not apply and prints
#    NO_INTERFACE in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other
#    self-check runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_X = None                                         # the interface line x = IFACE_X: a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    OUTER_X = X0 if IFACE_X == X1 else X1
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S*e_x

# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x and y holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y), or to None where the edge
#    is natural; no outer data, or an edge the per-edge data do not name, stops this script: it is never guessed.
#    END_HELD says whether the outer condition holds each of the interface's two ends (at y = Y0 and y = Y1). Your
#    deck holds exactly the edges OUTER holds, each at its data.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))
END_HELD = (OUTER.get("bottom") is not None, OUTER.get("top") is not None) if COUPLED else (False, False)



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
        return _partner_block(json.loads(p.read_text()))
    except json.JSONDecodeError:
        return None


def sample(imp, key, fallback, ys):
    if not imp or not imp.get("coordinates"):
        return np.full(len(ys), float(fallback))
    yy = np.array([c[1] for c in imp["coordinates"]], float)
    vv = np.asarray(imp.get(key, []), float).ravel()
    if vv.size != yy.size:
        return np.full(len(ys), float(fallback))
    # the cells: this side's interface edges as index lists into ys, in VTK order ([end, end] at degree 1, [end, end,
    # mid] at degree 2); the partner's, its exports.json "cells" into its own coordinates, as they come
    cells = [[DEGREE * e, DEGREE * e + DEGREE] + ([DEGREE * e + 1] if DEGREE == 2 else []) for e in range(NY)]
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(list(ys), yy.tolist(), vv.tolist(), DEGREE, imp.get("degree"),
                                  essential=(key == "values"), cells=cells, src_cells=imp.get("cells")), float)


# Uses: np.
# Leaves: no name the served lines read.
# The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def funct_nodal(ys, vals):
    """4C takes a boundary profile as VAL x FUNCT(x,y,z,t), and FUNCT is a symbolic expression -- not a table. The
    imported values at this side's interface nodes `ys` (uniform along the interface) are emitted as their piecewise-
    linear interpolant, a sum of hat functions max(0, 1 - |y - y_j| / h) written with fabs: exact at every node and
    linear between them, as the side's own QUAD4 trace is. (A polynomial fitted to the samples has an error that
    does not fall with the mesh.)"""
    ys = [float(v) for v in ys]
    if len(ys) < 2:
        return f"{float(vals[0]):.17e}"
    h = (ys[-1] - ys[0]) / (len(ys) - 1)
    terms = []
    for yj, vj in zip(ys, vals):
        if float(vj) == 0.0:
            continue
        t = f"(1.0 - fabs(y - ({yj:.17e}))/{h:.17e})"
        terms.append(f"({float(vj):.17e})*0.5*({t} + fabs{t})")
    return " + ".join(terms) if terms else "0.0"


def src_expr(vals, gx, gy, rtol=1e-9):
    """Turn samples of F_SRC into a 4C FUNCT expression, or None if it is zero.

    THE REAL 4C MECHANISM. A volumetric source in a 2D Scalar_Transport problem
    is a DESIGN SURF NEUMANN CONDITION on the whole domain: 4C's element routine
    reads it as the body force, evaluates VAL x FUNCT(x,y,z,t) AT THE ELEMENT
    NODES and integrates the shape-function interpolant of that — so with
    VAL: [1.0] and a FUNCT of space, the source really does vary with position,
    with the same Q1-interpolant semantics as the other participants. (In 3D the
    same condition would be DESIGN VOL NEUMANN; 4C picks by element dimension.)

    THE CATCH. 4C's FUNCT is a SYMBOLIC EXPRESSION, never a table, exactly as
    for the boundary profile in funct_nodal() above. So F_SRC is sampled on the
    element-node grid and fitted by a least-squares polynomial in x and y, of
    the lowest total degree that REPRODUCES the samples. A polynomial source —
    which is what a manufactured solution gives you — is hit exactly. Anything
    the fit cannot reproduce within rtol is a HARD ERROR: silently solving with
    the best degree-SRC_DEG_MAX approximation of a source you did not ask for is
    the same failure as the constant this function replaced, one step further
    down the pipe.

    STATED SETTINGS of the fit, each deciding only this run's deck: rtol, the largest
    misfit of the emitted polynomial at the samples, relative to their largest value,
    that is accepted (beyond it the run stops, naming the source it cannot write); and
    the cut below which a fitted coefficient, relative to the largest one, is written
    as 0 (the least-squares noise of terms the samples do not hold). Neither decides a
    verdict: the checks judge the field the deck produces.
    """
    scale = float(np.max(np.abs(vals)))
    if scale == 0.0:
        return None                       # no source: no condition is written
    xs, ys_, vs = gx.ravel(), gy.ravel(), vals.ravel()
    pw, c, err = [], np.zeros(0), float("inf")
    for deg in range(max(SRC_DEG_MAX, 0) + 1):
        pw = [(i, d - i) for d in range(deg + 1) for i in range(d + 1)]
        A = np.column_stack([xs ** i * ys_ ** j for i, j in pw])
        c = np.linalg.lstsq(A, vs, rcond=None)[0]
        c = np.where(np.abs(c) > 1e-12 * np.max(np.abs(c)), c, 0.0)  # fit noise: a stated setting (docstring)
        err = float(np.max(np.abs(A @ c - vs)))   # of the coefficients EMITTED
        if err <= rtol * scale:
            break
    else:
        sys.exit(f"F_SRC cannot be written as a 4C FUNCT: no polynomial up to "
                 f"total degree {SRC_DEG_MAX} reproduces it on the element-node "
                 f"grid (best max error {err:.3e} against a source of size "
                 f"{scale:.3e}). 4C takes a source as a symbolic expression, so "
                 f"either give F_SRC a polynomial form, raise SRC_DEG_MAX, or "
                 f"use a backend that takes the callable directly. Refusing to "
                 f"solve with an approximation of a source you did not ask for.")
    terms = []
    for (i, j), v in zip(pw, c):
        if v == 0.0:
            continue
        terms.append(f"({v:.12e})" + (f"*x^{i}" if i else "")
                     + (f"*y^{j}" if j else ""))
    return " + ".join(terms) if terms else None
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports
ys = np.linspace(Y0, Y1, MY + 1)
iface_vals = (sample(imp, "values" if SIDE == "dirichlet" else "normal_fluxes",
                     T_INIT if SIDE == "dirichlet" else Q_INIT, ys) if COUPLED else None)
# Uses: the box X0..X1 by Y0..Y1, NX, NY, MX, MY, DEGREE, the problem's data above, OUTER, SIDE, COUPLED, ys and
#   iface_vals (the partner's data at this side's interface nodes), FOURC_BIN and FOURC_LD.
# Leaves:
#   `m`  the last step's VTU of the deck this hole wrote and ran, a Mesh as meshio reads it.
#   `pts`  its point coordinates, an array of x, y of shape (number of points, 2), one row per VTU point.
#   `phi`  its point array phi_1, the field at each VTU point.
#   `flux`  its point array flux_domain_phi_1, one flux vector per VTU point (the deck's CALCFLUX_DOMAIN writes it).
#   `field_coords`  the distinct points of pts, each node once.
#   `field_inv`  for each VTU point, the row of field_coords it is.
#   `field_values`  the field at each row of field_coords, the mean of its copies.
# The lines after it stop when 4C's output nodes are not the node lattice this contract writes, each lattice point once,
# when a node is held or free otherwise than the data say, or held at another value than the outer data there, when a
# value of the solved field is not finite, when 4C's output has no node on the interface line, when an exported value or
# flux is not finite, when on the Neumann role the recovered interface load is zero in floating point at every interface
# node no outer value holds, while the import's own load there is not, when on the Dirichlet role the exported flux is
# the partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
expr = funct_nodal(ys, iface_vals) if COUPLED else "0.0"   # n = 1: no interface, no profile on it

# F_SRC on the element-node grid (every node of the QUAD4 / QUAD9 lattice) — the
# points at which 4C itself evaluates the body-force FUNCT, so this is exactly
# what the fit has to reproduce.
gx, gy = np.meshgrid(np.linspace(X0, X1, MX + 1), np.linspace(Y0, Y1, MY + 1),
                     indexing="ij")
fsrc = np.broadcast_to(np.asarray(F_SRC(gx, gy), float), gx.shape)
src = src_expr(fsrc, gx, gy)

# ── inline QUAD4 / QUAD9 TRANSPORT mesh on [X0,X1] x [Y0,Y1] ─────────────
# grid[(i, j)]: the node of lattice point i <= MX, j <= MY. QUAD9 in 4C's order:
# 4 corners counter-clockwise, the 4 edge midpoints (bottom, right, top, left), centre.
# Coordinates at full precision (repr), so that 4C's output nodes are the lattice's own points at the coordinate
# identity (a fixed 12 decimals put them up to 5e-13 off it).
nid, nodes, grid = 1, [], {}
for j in range(MY + 1):
    for i in range(MX + 1):
        nodes.append(f"NODE {nid} COORD {X0 + i * (X1 - X0) / MX!r} "
                     f"{Y0 + j * (Y1 - Y0) / MY!r} 0.0")
        grid[(i, j)] = nid
        nid += 1
_LOCAL = ([(0, 0), (1, 0), (1, 1), (0, 1)] if DEGREE == 1 else
          [(0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (1, 1)])
elems = []
for j in range(NY):
    for i in range(NX):
        elems.append(f"{len(elems) + 1} TRANSP {'QUAD4' if DEGREE == 1 else 'QUAD9'} "
                     + " ".join(str(grid[(DEGREE * i + a, DEGREE * j + b)]) for a, b in _LOCAL)
                     + " MAT 1 TYPE Std")
i_if = 0 if IFACE_X == X0 else MX
if any(END_HELD) and NY < 2:
    sys.exit("held interface ends need NY >= 2 so the interface has an interior")
# THE HELD EDGES' DATA: this deck holds them with one VAL, so they are one number on every held edge
_vals = {getattr(_g, "constant", None) for _g in OUTER.values() if _g is not None}
if None in _vals or len(_vals) > 1:
    sys.exit("OUTER DATA: this deck holds the held outer edges with one value (DLINE 1, VAL); the outer data hold "
             f"{', '.join(_p for _p, _g in OUTER.items() if _g is not None)} at other than one number: write a "
             "condition per edge or per node for them")
T_HELD = _vals.pop() if _vals else 0.0

# DLINE 1 = outer Dirichlet boundary, DLINE 2 = the coupling interface.
iface_block = ""
dirich = ("DESIGN LINE DIRICH CONDITIONS:\n  - E: 1\n    NUMDOF: 1\n"
          f"    ONOFF: [1]\n    VAL: [{T_HELD}]\n    FUNCT: [0]\n")
# THE DIRICHLET SIDE TAKES THE PARTNER'S VALUE AT EACH OF ITS INTERFACE NODES, one DESIGN POINT per node: a
# polynomial FUNCT fitted to the samples has an error that does not fall with the mesh: measured, it holds
# the two sides' traces 1e-5 apart at every level. Between nodes the Q1 element interpolates.
point_dirich = ""
iface_rows_dir = [j for j in range(MY + 1) if not ((j == 0 and END_HELD[0]) or (j == MY and END_HELD[1]))]
if not COUPLED:
    pass                                   # the n = 1 case: no interface, no condition on it
elif SIDE == "dirichlet":
    point_dirich = "DESIGN POINT DIRICH CONDITIONS:\n" + "".join(
        f"  - E: {q + 1}\n    NUMDOF: 1\n    ONOFF: [1]\n    VAL: [{float(iface_vals[j]):.17e}]\n    FUNCT: [0]\n"
        for q, j in enumerate(iface_rows_dir))
elif DEGREE == 1:
    iface_block = ("DESIGN LINE NEUMANN CONDITIONS:\n  - E: 2\n    NUMDOF: 1\n"
                   "    ONOFF: [1]\n    VAL: [1.0]\n    FUNCT: [1]\n")
else:
    # 4C's scatra boundary element takes no QUAD9 parent (a LINE NEUMANN stops with "Not implemented for
    # discretization type: quad9", measured), so the Q2 load enters node by node: one DESIGN POINT NEUMANN
    # per interface node with VAL = int q_h phi_j ds = (M q)_j, M the consistent mass of the 3-node edges.
    _hy = (Y1 - Y0) / NY
    _Mt = np.zeros((MY + 1, MY + 1))
    for _e in range(NY):
        _Mt[2 * _e:2 * _e + 3, 2 * _e:2 * _e + 3] += _hy / 30.0 * np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4.0]])
    point_dirich = "DESIGN POINT NEUMANN CONDITIONS:\n" + "".join(
        f"  - E: {j + 1}\n    NUMDOF: 1\n    ONOFF: [1]\n    VAL: [{float(v):.17e}]\n    FUNCT: [0]\n"
        for j, v in enumerate(_Mt @ np.asarray(iface_vals, float)))

deck = f"""TITLE:
  - "openPASO coupling participant (4C scalar transport)"
PROBLEM SIZE:
  DIM: 2
PROBLEM TYPE:
  PROBLEMTYPE: "Scalar_Transport"
SCALAR TRANSPORT DYNAMIC:
  TIMEINTEGR: "Stationary"
  SOLVERTYPE: "linear_full"
  VELOCITYFIELD: "zero"
  TIMESTEP: 1.0
  NUMSTEP: 1
  MAXTIME: 1.0
  LINEAR_SOLVER: 1
  CALCFLUX_DOMAIN: "diffusive"
IO/RUNTIME VTK OUTPUT:
  INTERVAL_STEPS: 1
  OUTPUT_DATA_FORMAT: "ascii"
SOLVER 1:
  SOLVER: "UMFPACK"
  NAME: "direct"
MATERIALS:
  - MAT: 1
    MAT_scatra:
      DIFFUSIVITY: {K}
FUNCT1:
  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{expr}"
{point_dirich}{dirich}{iface_block}"""
# The volumetric source: FUNCT2 carries the whole spatial dependence and VAL is
# a plain multiplier of it, so this term varies with position. VAL: [F_SRC] with
# FUNCT: [0] — what stood here while F_SRC was a number — can only ever be a
# constant, whatever the problem asked for.
if src is not None:
    deck += f'FUNCT2:\n  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "{src}"\n'
    deck += ("DESIGN SURF NEUMANN CONDITIONS:\n  - E: 1\n    NUMDOF: 1\n"
             "    ONOFF: [1]\n    VAL: [1.0]\n    FUNCT: [2]\n")
deck += "NODE COORDS:\n" + "".join(f'  - "{n}"\n' for n in nodes)
deck += "TRANSPORT ELEMENTS:\n" + "".join(f'  - "{e}"\n' for e in elems)
deck += "DLINE-NODE TOPOLOGY:\n"
outer_nodes = set()
for _p, _g in OUTER.items():               # the edges OUTER holds
    if _g is not None:
        _a, _e = FACE_OF[_p]
        outer_nodes.update(grid[(0 if _e == 0 else MX, j)] for j in range(MY + 1)) if _a == 0 else \
            outer_nodes.update(grid[(i, 0 if _e == 0 else MY)] for i in range(MX + 1))
iface_rows = range(MY + 1)
# Where the outer data hold an end, the outer condition wins at that corner; it stays in DLINE 2 all the same:
# 4C builds a LINE condition only on edges whose nodes are ALL in it, so dropping it dropped the end edges' load.
deck += "".join(f'  - "NODE {node} DLINE 1"\n'
                for node in sorted(outer_nodes))
if not COUPLED:
    pass                                   # the n = 1 case: no interface topology
elif SIDE != "dirichlet" and DEGREE == 1:
    deck += "".join(f'  - "NODE {grid[(i_if, j)]} DLINE 2"\n'
                    for j in iface_rows)
elif SIDE != "dirichlet":
    deck += "DNODE-NODE TOPOLOGY:\n" + "".join(f'  - "NODE {grid[(i_if, j)]} DNODE {j + 1}"\n'
                                              for j in range(MY + 1))
else:
    deck += "DNODE-NODE TOPOLOGY:\n" + "".join(f'  - "NODE {grid[(i_if, j)]} DNODE {q + 1}"\n'
                                              for q, j in enumerate(iface_rows_dir))
if src is not None:
    deck += "DSURF-NODE TOPOLOGY:\n" + "".join(
        f'  - "NODE {n} DSURFACE 1"\n' for n in range(1, len(nodes) + 1))
Path("input.4C.yaml").write_text(deck)

env = dict(os.environ)
if FOURC_LD:
    env["LD_LIBRARY_PATH"] = FOURC_LD + os.pathsep + env.get("LD_LIBRARY_PATH", "")
# stdbuf IS NOT OPTIONAL. 4C buffers stdout and then calls MPI_Abort, which
# kills the process before the buffer flushes — so its real error ("Inconsistency
# is detected at LINE DBC 2", "could not find ':' colon after key") is LOST and
# all you see is an MPI failure. Coupled runs concluded from
# that silence that "4C cannot run under subprocess" and gave up; re-running
# their decks with stdbuf printed an ordinary deck bug every time. openPASO's own
# run_simulation path already does this.
shutil.rmtree("out-vtk-files", ignore_errors=True)
for stale in Path(".").glob("out*"):
    if stale.is_file():
        stale.unlink()
r = subprocess.run(["stdbuf", "-oL", "-eL", FOURC_BIN, "input.4C.yaml", "out"],
                   capture_output=True, text=True, env=env)
sys.stdout.write(r.stdout)
sys.stderr.write(r.stderr)
if r.returncode != 0:
    sys.exit(f"4C exited with code {r.returncode}; refusing stale output")

vtus = sorted(Path("out-vtk-files").glob("scatra-*-0.vtu"))
if not vtus:
    sys.exit(f"4C produced no VTU (rc={r.returncode}). "
             f"stdout tail:\n{r.stdout[-2000:]}")


def step(p):
    # scatra-00001-0.vtu -> 1. The TRAILING number is the MPI RANK, not the
    # step: matching the last number returns the initial condition, silently.
    m = re.match(r"scatra-(\d+)-\d+\.vtu$", p.name)
    return int(m.group(1)) if m else -1


import meshio                                              # noqa: E402
m = meshio.read(str(max(vtus, key=step)))
pts = np.asarray(m.points)[:, :2]
phi = np.asarray(m.point_data["phi_1"]).ravel()             # NOT 'temperature'
flux = m.point_data.get("flux_domain_phi_1")
if flux is None:
    sys.exit("no flux field in the 4C VTU — set CALCFLUX_DOMAIN: \"diffusive\"")
flux = np.asarray(flux)

# Persist the complete solved field by physical coordinates. The VTU repeats
# nodes per element, so collapse every field exactly as the interface is
# collapsed below; array position is never a mesh-node identifier in 4C VTK.
field_coords, field_inv = np.unique(pts, axis=0, return_inverse=True)   # each copy written with the same digits
field_values = np.zeros(len(field_coords))
field_fluxes = np.zeros((len(field_coords), flux.shape[1]))
field_counts = np.zeros(len(field_coords))
np.add.at(field_values, field_inv, phi)
np.add.at(field_fluxes, field_inv, flux)
np.add.at(field_counts, field_inv, 1.0)
field_values /= field_counts
field_fluxes /= field_counts[:, None]
Path("field.json").write_text(json.dumps({
    "coordinates": field_coords.tolist(),
    "values": field_values.tolist(),
    "flux_vectors": field_fluxes[:, :2].tolist(),
}, indent=2))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── CONSISTENT FLUX RECOVERY (served) ─ the variationally consistent interface flux from 4C's own field.
# `flux_domain_phi_1` is an L2 projection of element gradients and is only
# first-order accurate at a Dirichlet boundary. The constrained-row residual
# r = A u_h - b of the original problem (re-assembled here on 4C's own lattice,
# Q1 or Q2 tensor-product Lagrange, Gauss rule of DEGREE + 1 points, the source
# as 4C takes it: its nodal interpolant) is the boundary flux functional:
# int_Gamma q phi_i ds = -r_i on every interface node i. The scale of its round-off is the library's one definition,
# OwnElements.residual_scale on the same lattice cells: each cell's matrix and load in magnitude, summed over the
# cells, (sum_c |A_c||u_c| + |b_c|)_i (Higham 2002, eq. 3.5): the export self-check reads r_i as zero within
# REL_FLOOR of it.
xs = np.linspace(X0, X1, MX + 1)
ys_grid = np.linspace(Y0, Y1, MY + 1)
u_grid = np.full((MY + 1, MX + 1), np.nan)
# EVERY OUTPUT NODE ON ITS LATTICE POINT, AT THE COORDINATE IDENTITY (the print digits config.json declares, full
# precision when none), and every lattice point filled exactly once: a node off the lattice (a graded or perturbed
# mesh with the same node counts) would put its value at the wrong point of the flux recovery below.
from openpaso_interface import coord_tol
_tol_lat = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
_filled = np.zeros((MY + 1, MX + 1), int)
_off = []
for point, value in zip(field_coords, field_values):
    _ci = int(np.argmin(np.abs(xs - point[0])))
    _cj = int(np.argmin(np.abs(ys_grid - point[1])))
    _d = max(abs(xs[_ci] - point[0]), abs(ys_grid[_cj] - point[1]))
    if _d > _tol_lat:
        _off.append((_d, float(point[0]), float(point[1])))
        continue
    u_grid[_cj, _ci] = value
    _filled[_cj, _ci] += 1
_empty, _twice = int((_filled == 0).sum()), int((_filled > 1).sum())
if _off or _empty or _twice:
    _w = max(_off) if _off else None
    sys.exit(f"4C OUTPUT IS NOT THIS CONTRACT'S LATTICE: {len(_off)} of 4C's {len(field_coords)} output nodes lie "
             f"farther than coord_tol = {_tol_lat:.3e} from every point of the {MX + 1} x {MY + 1} node lattice of "
             f"[{X0}, {X1}] x [{Y0}, {Y1}] ({NX} x {NY} cells of degree {DEGREE})"
             + (f" (the farthest {_w[0]:.3e} off, at ({_w[1]!r}, {_w[2]!r}))" if _w else "")
             + f"; {_empty} lattice point(s) received no node and {_twice} more than one. The consistent flux is "
             f"assembled on that lattice, so a node off it would put its value at the wrong point. Run 4C on the mesh "
             f"this contract writes (nx, ny, degree from config.json), unchanged; nothing exported.")

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, after 4C ran and before anything is
#   exported or written, from the deck: a node a DIRICH condition reaches (DESIGN POINT or LINE DIRICH CONDITIONS
#   through its DNODE or DLINE topology, its ONOFF not 0; openpaso_interface.fourc_held_nodes reads the deck's own text)
#   is held, at the value the solved field carries there, and every other is free, at every node of the lattice. Held
#   values are imposed values: a node held on an outer edge carries that edge's data at its own point, to the identity
#   of the digits config.json declares the deck's numbers are printed with (print_digits).
import glob
from openpaso_interface import fourc_held_nodes
from openpaso_interface import coord_rel, held_boundary_reason
_dk = max(glob.glob("*.4C.yaml") or glob.glob("*.yaml") or [""], key=lambda _q: os.path.getmtime(_q) if _q else 0)
_dxyz, _dheld = fourc_held_nodes(Path(_dk).read_text() if _dk else "", ("", "TRANSPORT"))
_hij = {(int(np.argmin(np.abs(xs - _dxyz[_n][0]))), int(np.argmin(np.abs(ys_grid - _dxyz[_n][1]))))
        for _n, _f in _dheld.items() if any(_f) and _n in _dxyz}        # the deck's held nodes, as lattice points
_why = held_boundary_reason([(float(_x), float(_y)) for _y in ys_grid for _x in xs],
                            [(_i, _j) in _hij for _j in range(MY + 1) for _i in range(MX + 1)], OUTER,
                            ((X0, X1), (Y0, Y1)), _tol_lat, _GAMMA, SIDE == "dirichlet",
                            values=np.asarray(u_grid, float).ravel(), cfg=_cfg, rel=coord_rel(_cfg.get("print_digits")))
if _why:
    sys.exit(f"OUTER BOUNDARY: {_why}. A held node is one a DIRICH condition of the deck reaches, at the value the "
             f"solved field carries there: the deck must hold exactly the nodes of the edges config.json's outer data "
             f"hold, each with VAL its data there"
             + (", and the interface's nodes" if COUPLED and SIDE == "dirichlet" else
                ", and no node of the interface between its ends (a held node takes no load)" if COUPLED else "")
             + ". Nothing was exported.")
from openpaso_interface import refuse_non_finite
refuse_non_finite(field_values)   # served: a solved field that is not finite stops every side here, with one code too

if COUPLED:                                             # the n = 1 case recovers no interface flux
    hx = (X1 - X0) / NX
    hy = (Y1 - Y0) / NY
    _r1 = np.linspace(-1.0, 1.0, DEGREE + 1)               # 1-D reference nodes
    _gp, _gw = np.polynomial.legendre.leggauss(DEGREE + 1)
    _L = []
    for _a in range(DEGREE + 1):
        _p = np.poly1d([1.0])
        for _m in range(DEGREE + 1):
            if _m != _a:
                _p = _p * np.poly1d([1.0, -_r1[_m]]) / (_r1[_a] - _r1[_m])
        _L.append(_p)
    _V = np.array([_p(_gp) for _p in _L])
    _D = np.array([_p.deriv()(_gp) for _p in _L])
    m1 = (_V * _gw) @ _V.T                                  # 1-D reference mass and stiffness
    k1 = (_D * _gw) @ _D.T
    Mx, My, Kx, Ky = 0.5 * hx * m1, 0.5 * hy * m1, 2.0 / hx * k1, 2.0 / hy * k1
    f_grid = np.broadcast_to(np.asarray(F_SRC(*np.meshgrid(xs, ys_grid)), float), u_grid.shape)
    residual = np.zeros_like(u_grid)
    for _cj in range(NY):
        for _ci in range(NX):
            blk = (slice(DEGREE * _cj, DEGREE * _cj + DEGREE + 1), slice(DEGREE * _ci, DEGREE * _ci + DEGREE + 1))
            Ue, Fe = u_grid[blk], f_grid[blk]                 # [b, a]: y-local, x-local
            residual[blk] += K * (My @ Ue @ Kx + Ky @ Ue @ Mx) - My @ Fe @ Mx

    i_col = 0 if IFACE_X == X0 else MX                      # the interface column of the node lattice
    # THE ZERO SCALE of r at the interface column: the lattice (node (i, j) is row j (MX + 1) + i, u_grid's order) and its
    # VTK-ordered cells, the one definition of the library
    from openpaso_interface import OwnElements, lattice_cells
    _lat = OwnElements([(float(_x), float(_y)) for _y in ys_grid for _x in xs],
                       lattice_cells((NX, NY), DEGREE, lambda _i, _j: _j * (MX + 1) + _i), DEGREE)
    _scale_at = _lat.residual_scale(u_grid.ravel().tolist(), K, f_grid.ravel().tolist(),
                                    rows=[_j * (MX + 1) + i_col for _j in range(MY + 1)])
    scale_if = np.array([_scale_at[_j * (MX + 1) + i_col] for _j in range(MY + 1)])
    r_if = residual[:, i_col]
    # The export is the density whose functional this is: int q phi_i ds = -r_i, the trace's mass solved
    # (openpaso_density). A corner row whose end the outer data hold (END_HELD) also holds the perpendicular
    # outer-boundary reaction: it is dropped, its corner value the degree-k polynomial through the next k + 1 nodes.
    from openpaso_density import trace_density
    q_consistent = np.asarray(trace_density(ys_grid, [[DEGREE * j + a for a in range(DEGREE + 1)] for j in range(NY)], -r_if,
                                            [(j == 0 and END_HELD[0]) or (j == MY and END_HELD[1])
                                             for j in range(MY + 1)]))

    # the VTU's points on the interface, at the coordinate identity of the print digits config.json declares
    mask = np.abs(pts[:, 0] - IFACE_X) <= _tol_lat
    if not mask.any():
        sys.exit(f"no 4C nodes at x={IFACE_X}: this subdomain spans [{X0},{X1}]")
    # A 4C VTU repeats every node once per element, each copy written with the same digits: collapse by value.
    uy, inv = np.unique(pts[mask, 1], return_inverse=True)
    T = np.zeros(len(uy)); Q = np.zeros(len(uy)); n = np.zeros(len(uy))
    np.add.at(T, inv, phi[mask])
    np.add.at(Q, inv, flux[mask][:, 0])
    np.add.at(n, inv, 1.0)
    T /= n
    Q_projected = S * (Q / n)
    Q = q_consistent
    # the interface cells: each 4C cell's nodes on the interface, where they form an edge of it, as rows of uy, in the
    # cell's own VTK order (its corners before its edge midpoints: [end, end, mid] at degree 2)
    _row = np.full(len(pts), -1)
    _row[np.where(mask)[0]] = inv
    iface_cells = [[int(_row[c]) for c in cell if _row[c] >= 0] for b in m.cells if b.type in ("quad", "quad9")
                   for cell in b.data]
    iface_cells = sorted((c for c in iface_cells if len(c) == DEGREE + 1), key=min)

    print(f"[4C {SIDE}] interface n={len(uy)} "
        f"T=[{T.min():.6g},{T.max():.6g}] q=[{Q.min():.6g},{Q.max():.6g}] "
        f"projected_q=[{Q_projected.min():.6g},{Q_projected.max():.6g}]")
print(f"\nNDOF = {len(field_coords)}")

# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
if not COUPLED:
    print(NO_INTERFACE)                                 # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(T, float).ravel()
    _chk_flux = np.asarray(Q, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; nothing was exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (sum_c |A_c||u_c| +
    # |b_c|)_i, the scale of a residual computed as element sums (Higham 2002, eq. 3.5; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (a deck that holds the condition with VAL 0 reaches it as a deck without it
    # does). An import whose own load is zero by that rule cannot be told from round-off, and nothing is said.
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
        _chk_on = np.array([j for j in range(MY + 1) if not ((j == 0 and END_HELD[0]) or (j == MY and END_HELD[1]))],
                           int)
        _chk_zr = REL_FLOOR * scale_if[_chk_on]          # the interface rows no outer value holds
        _chk_ri = np.abs(residual[_chk_on, i_col])
        _chk_cells = [[DEGREE * e, DEGREE * e + DEGREE] + ([DEGREE * e + 1] if DEGREE == 2 else []) for e in range(NY)]
        _chk_fi = np.abs(_cell_load(ys, _chk_cells, iface_vals)[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface load r = A u - b_vol is zero in floating "
                             f"point at the {_chk_on.size} interface nodes no outer value holds (within its "
                             f"floating-point zero, REL_FLOOR (sum_c |A_c||u_c| + |b_c|): |r_i| at most "
                             f"{float(_chk_ri.max()):.1e}), while the imported flux makes a load int g phi_i ds there of "
                             f"up to {float(_chk_fi.max()):.1e}, above that zero: at those nodes A u equals the volume "
                             f"load b_vol. Do not couple on")
    # (Dirichlet only: a Neumann side may reproduce a CONSTANT applied flux bit for bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's array negated, bit "
                         "for bit: a copy, not a recovery from this side's own system")

# PER-LEVEL DUMPS (all or none, before exports.json). cells_level<k>.json: 4C's own cells, VTK order as its VTU
# holds them, as rows of the field file. interface_level<k>.csv: own trace and own-element outward flux at
# config.json "interface_points" (else its interface nodes), from 4C's own cells.
_dumps = (f"field_level{LEVEL}.csv", f"interface_level{LEVEL}.csv", f"cells_level{LEVEL}.json")
try:
    from openpaso_interface import number_format       # the digits config.json declares (17 where none)
    _num = number_format(_cfg.get("print_digits"))
    Path(_dumps[0]).write_text("x,y,u\n" + "".join(",".join(_num(_v) for _v in _row) + "\n" for _row in
                                                    np.column_stack([field_coords, field_values])))
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _vtu_cells = np.vstack([c.data for c in m.cells if c.type in ("quad", "quad9")])
    write_cells(_dumps[2], field_inv[_vtu_cells].tolist(), DEGREE)
    if COUPLED:                                        # the n = 1 case has no interface file
        _own = OwnElements(pts.tolist(), _vtu_cells.tolist(), DEGREE)
        write_side_interface(_dumps[1], _own, phi.tolist(), [((IFACE_X, Y0), (IFACE_X, Y1))], _cfg, k=K)
except Exception as _e:
    [Path(_p).unlink(missing_ok=True) for _p in _dumps]
    print(f"[4C dump] level {LEVEL} failed: {_e!r}")

if COUPLED:                                            # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "degree": DEGREE,
        "n_points": int(len(uy)),
        "coordinates": [[float(IFACE_X), float(y)] for y in uy],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
        "values": [float(t) for t in T],
        "normal_fluxes": [float(q) for q in Q],
    }), indent=2))
