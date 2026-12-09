"""scikit-fem VECTOR participant for the openPASO `couple` driver.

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
(q_out = -k dT/dn_own) and the one participant_febio.py uses for its 1-D
elastic analogue. Two consequences, both load-bearing:

  * the two sides' exports CANCEL componentwise, because n_own is anti-parallel
    across the interface — that is what makes the flux mismatch of the interface
    check (couple_levels, audit_results) a conservation statement rather than an
    accident;
  * the NEUMANN side applies the partner's numbers UNCHANGED, as
    `L += dot(g, v) ds`, because the natural boundary term of the elasticity
    weak form is +(sigma . n_own) . v = +q_out_partner . v.

Exporting the raw traction (sigma . n_own) instead flips the sign the Neumann
side applies; the iteration still converges, to the wrong answer.

RELAXATION IS NOT PER COMPONENT. The driver applies ONE theta to the whole
interface state, and the optimal theta is 1/(1+rho) with rho the ratio of the
two subdomains' interface stiffnesses. For a VECTOR interface rho is a matrix,
so u_x and u_y generally want DIFFERENT thetas and the single theta must be
chosen for the WORST component: (1-theta)^2 + rho(c)*theta^2 < 1 has to hold for
every component c, so theta < 2/(1+max_c rho(c)). Measured on a coupled pair with
traction-free y-faces: rho_x ~ 0.4 while rho_y ~ 1.8, and theta = 1/(1+rho_x)
diverges on the y component while the x component converges — a
half-converging coupling that a single global residual reports only as "did
not converge". Two subdomains of the SAME length and Poisson ratio have
Steklov-Poincare operators that are proportional (S_left = (E_l/E_r) S_right),
so rho collapses to the scalar E_l/E_r and one theta is optimal for both
components; that is why the shipped placeholder geometry splits the strip in
half.
"""
import json
import os
from pathlib import Path

import logging                # scikit-fem logs through it (logging.basicConfig(level=logging.INFO)),
                              # and its output goes to STDERR -- redirect with 2>&1 or lose it
import numpy as np
from skfem import (Basis, BilinearForm, ElementQuad2, ElementTriP1, ElementVector,
                   FacetBasis, LinearForm, MeshQuad, MeshTri, asm, condense, solve)
from skfem.helpers import ddot, sym_grad, trace


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer displacement, the body force) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key. As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import u, export traction) | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh (need not match the partner; nx, ny per level)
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


def sample(imp, key, fallback, y):
    """Map the partner's VECTOR samples onto this participant's y-coordinates,
    COMPONENT BY COMPONENT.

    The driver does no interpolation — non-matching interface meshes are
    handled here, and for a vector field that has to be done per component. One
    np.interp over a flattened (N, 2) array interleaves the two components: the
    result still has the right length, the coupling still converges, and every
    number is wrong.

    Returns (len(y), ncomp). `fallback` is the per-component constant used on
    iteration 1, when imports.json is `{}`. Both sides' fields live on their
    declared interface cells: this side's `iface_cells` (index lists into `y`,
    VTK order), the partner's imports.json "cells" with its "degree".
    """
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
    return np.asarray(apply_trace(np.asarray(y, float).tolist(), ys.tolist(), vs.tolist(), DEGREE, imp["degree"],
                                  essential=(key == "values"), cells=iface_cells, src_cells=imp["cells"]),
                      float).reshape(len(y), -1)


# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides the mesh knobs and names the level. The dumps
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
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (P1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
logging.basicConfig(level=logging.INFO)

# Uses: OUTER, FACE_OF, the box X0..X1 by Y0..Y1 and TOL.
# Leaves: no name the served lines read.
# The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def u_dirichlet(x, y):
    """The prescribed displacement at points of the held outer edges: each point's held edge's data (OUTER)."""
    ux, uy = np.zeros(np.shape(x)), np.zeros(np.shape(y))
    for _p, _g in OUTER.items():
        if _g is not None:
            _on = np.abs((x, y)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL
            ux[_on], uy[_on] = _g(x[_on], y[_on])
    return ux, uy
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE (1: P1 triangles, 2: Q2 quadrilaterals), OUTER, FACE_OF, TOL,
#   LAM, MU and B_SRC.
# Leaves:
#   `basis`  a CellBasis of the two-component element of DEGREE on the box's mesh.
#   `nd`  basis's own node-to-dof table, an integer array of shape (2, number of nodes): row 0 holds each node's x-dof,
#     row 1 its y-dof, at every node of basis (at DEGREE 2 also the edge midpoints and cell centres). The served lines
#     index it so.
#   `outer_n`  an integer array of the nodes (columns of nd) on the edges OUTER holds, numbered as nd numbers them: node
#     i lies at basis.doflocs[:, nd[0][i]], where the served lines read its position. Positions gathered in another
#     order number the nodes otherwise: np.unique of basis.doflocs along axis 1 sorts them by x, then y, while nd
#     lists the mesh's vertices in its own order and, at DEGREE 2, then the edge midpoints, then the cell centres
#     (measured on this install, a Q2 mesh of 4 x 4 cells: the sorted order kept 1 of its 81 nodes at nd's number).
#   `outer_dofs`  an integer array of the x- and y-dofs of those nodes.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
mesh = MeshTri.init_tensor(np.linspace(X0, X1, NX + 1),
                           np.linspace(Y0, Y1, NY + 1))
elem = ElementVector(ElementTriP1())
if DEGREE == 2:                            # Q2 quadrilaterals
    mesh = MeshQuad.init_tensor(np.linspace(X0, X1, NX + 1), np.linspace(Y0, Y1, NY + 1))
    elem = ElementVector(ElementQuad2())
basis = Basis(mesh, elem)
nd = basis.nodal_dofs                      # (2, nnodes): node -> (x, y) dof
if DEGREE == 2:                            # Q2: a node at every vertex, edge midpoint and cell centre
    nd = np.vstack(basis.split_indices())

px, py = basis.doflocs[:, nd[0]]           # the nodes' positions (P1: mesh.p)
outer_n = np.where([any(_g is not None and abs((_px, _py)[FACE_OF[_p][0]]
                                                 - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) < TOL
                        for _p, _g in OUTER.items()) for _px, _py in zip(px, py)])[0]   # the held outer edges
outer_dofs = np.concatenate([nd[0, outer_n], nd[1, outer_n]])


@BilinearForm
def stiffness(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2.0 * MU * ddot(eu, ev) + LAM * trace(eu) * trace(ev)


@LinearForm
def body_force(v, w):
    """The loading functional, int_Omega b . v dx.

    `w.x` is the (2, nelems, nqp) array of GLOBAL coordinates of the quadrature
    points, so B_SRC is evaluated exactly where the integration rule needs it
    and a polynomial source is integrated to quadrature accuracy — no detour
    through a P1 interpolant of the source, and no constant standing in for a
    field that varies over the element."""
    bx, by = B_SRC(w.x[0], w.x[1])
    return bx * v[0] + by * v[1]
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


@LinearForm
def traction(v, w):
    return w["t"][0] * v[0] + w["t"][1] * v[1]


# Uses: basis, nd, outer_n and outer_dofs from hole 2, OUTER, COUPLED, AX, IFACE_X and TOL.
# Leaves:
#   `A`  the stiffness matrix of basis, a SciPy sparse matrix assembled with no boundary condition in it.
#   `b`  the volume load vector of basis: the Neumann role's lines add the partner's load to it.
#   `b_vol`  the volume load alone, which the served recovery subtracts.
#   `fbi`  a FacetBasis of basis's own element on exactly the interface facets, or None with no interface: the served
#     lines integrate over it.
#   `sol`  a dof vector of basis holding the outer data at outer_dofs: the Dirichlet role's lines write the partner's
#     displacement into it.
#   `D`  the dofs the solve holds, outer_dofs (the Dirichlet role's lines add the interface's): dof numbers or a mask.
# The lines after it stop when nd is not basis's own node-to-dof table, when a node outer_n names lies inside the
# domain by nd's numbering, when this side's nodes do not cover the declared interface from end to end, once, when
# fbi's facets are not exactly the whole interface line, when fbi is built on another element than basis, or when a
# node is held or free otherwise than the data say, or held at another value than the outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
A = stiffness.assemble(basis)          # UNCONSTRAINED: condense() below does
b = body_force.assemble(basis)         # not modify A or b in place
# THE VOLUME LOAD ALONE, kept for the traction recovery at the bottom. The
# Neumann branch adds the partner's interface term into `b`; subtracting that
# combined vector is what made the reaction look like zero on that side.
b_vol = b
fbi = FacetBasis(mesh, elem,
                 facets=mesh.facets_satisfying(
                     lambda p: np.abs(p[AX] - IFACE_X) < TOL)) if COUPLED else None   # n = 1: no interface

sol = basis.zeros()
ux_d, uy_d = u_dirichlet(px[outer_n], py[outer_n])
sol[nd[0, outer_n]] = ux_d
sol[nd[1, outer_n]] = uy_d
D = outer_dofs
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── WHAT THE SERVED LINES BELOW RELY ON, CHECKED, AND THE INTERFACE NODES, SERVED (openpaso_interface.
#    interface_nodes) ─ keep this block. fbi must sit on the interface line: a
#    FacetBasis over facets that match nothing integrates over NOTHING (skfem only prints "with no facets"), so the
#    Neumann load and the traction weights come out zero. It must carry basis's own element: the served lines
#    interpolate a dof vector of basis on it. (The n = 1 case has no interface: only nd, read by the dumps too.) Which
#    nodes lie on the interface is the coupling's bookkeeping, not the solve's: they are read here from basis's own
#    nodes, never built in a hole: iface_n, every node on the declared line, sorted along it; y_if their coordinate
#    along it (x on a horizontal line: the name is the vertical case's); a mesh that does not cover the line from end
#    to end, once, stops there. THE TWO INTERFACE CORNERS BELONG TO THE OUTER BOUNDARY, ON BOTH SIDES, where the
#    outer data hold the faces the interface ends on (END_HELD): they carry a prescribed displacement in the
#    un-split problem, so they stay Dirichlet in both subproblems (handed to the interface they leave the Neumann side
#    well posed and converging, a few percent off -- measured, 4.7% in the interface displacement and 28% in the
#    interface traction, on a coupling whose residual reached 1e-10 and whose flux balanced); they are still
#    exported: iface_bc_n is iface_n without them, in the same order, and iface_bc_dofs their x- and y-dofs.
if not np.array_equal(np.asarray(nd), np.vstack(basis.split_indices())):
    raise SystemExit("NODE DOFS: nd must be basis.nodal_dofs (any degree: np.vstack(basis.split_indices())), "
                     "shape (2, number of nodes): row 0 holds each node's x-dof and row 1 its y-dof, and "
                     "every served line below indexes it so")
_xy = np.asarray(basis.doflocs)[:, nd[0]]                           # the nodes' positions
# outer_n NUMBERS ITS NODES AS nd DOES (served): read by nd's numbering, node i at basis.doflocs[:, nd[0][i]]
#    (_xy[:, i]), a node outer_n names lies on an edge of the box, never inside the domain. A held set numbered in
#    another order lands on other nodes, most of them inside the domain, and the solve would hold those.
_n_out = np.unique(np.arange(_xy.shape[1])[outer_n])                # the nodes outer_n names, once each
_inside = _n_out[np.all([(_xy[_a, _n_out] > _lo + TOL) & (_xy[_a, _n_out] < _hi - TOL)
                         for _a, (_lo, _hi) in enumerate(((X0, X1), (Y0, Y1)))], axis=0)]
if len(_inside):
    _i = int(_inside[0])
    raise SystemExit(f"NODE NUMBERS: {len(_inside)} of the {len(_n_out)} nodes outer_n names lie inside the domain, "
                     f"read by nd's numbering (node i at basis.doflocs[:, nd[0][i]]): node {_i} lies at "
                     f"({_xy[0, _i]:g}, {_xy[1, _i]:g}). A node of an edge OUTER holds lies on the box's boundary: "
                     "outer_n numbers its nodes as nd does, and positions gathered in another order number them "
                     "otherwise (np.unique of basis.doflocs along axis 1, for one, sorts them by x, then y). Nothing "
                     "was solved.")
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _rows, _at = interface_nodes(_xy.T, TOL, AX, IFACE_X, (ALO, AHI))
    iface_n, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    _ends = (((np.abs(y_if - ALO) <= TOL) & END_HELD[0])
             | ((np.abs(y_if - AHI) <= TOL) & END_HELD[1]))             # the interface's ends the outer data hold
    iface_bc_n = iface_n[~_ends]
    iface_bc_dofs = np.concatenate([nd[0, iface_bc_n], nd[1, iface_bc_n]])
    _fb_pts = (fbi.mesh.p[:, np.unique(fbi.mesh.facets[:, fbi.find])].T if len(fbi.find)
               else np.zeros((0, 2)))
    if (not len(_fb_pts) or np.abs(_fb_pts[:, AX] - IFACE_X).max() > TOL
            or _fb_pts[:, AL].min() > ALO + TOL or _fb_pts[:, AL].max() < AHI - TOL):
        raise SystemExit("INTERFACE FACETS: two served lines integrate over fbi, and "
                         + ("fbi holds no facet" if not len(_fb_pts) else
                            "fbi's facets are not exactly the whole interface line")
                         + f". Build it on the facets of the line {'xy'[AX]} = {IFACE_X:g}, and only those: "
                         f"facets_satisfying hands its test the facet midpoints p, with p[0] = x and p[1] = y.")
    if fbi.N != basis.N:
        raise SystemExit(f"INTERFACE FACETS: fbi is built on another element than basis (fbi.N = {fbi.N}, "
                         f"basis.N = {basis.N}). The served lines interpolate a dof vector of basis on fbi, and "
                         f"FacetBasis.interpolate takes fbi.N values ('Input array has wrong size.'): build fbi "
                         f"on basis's element, FacetBasis(mesh, basis.elem, facets=...).")

    # the interface cells: each facet of fbi, as positions of its x-dofs in nd[0, iface_n], in VTK order (its two
    # vertices' nodal dofs, then its facet dof: [end0, end1] at degree 1, [end0, end1, mid] at degree 2)
    _pos = {int(_d): _i for _i, _d in enumerate(nd[0, iface_n])}
    iface_cells = [[_pos[int(_d)] for _d in np.r_[basis.nodal_dofs[:1, fbi.mesh.facets[:, _f]].ravel(),
                                                   basis.facet_dofs[:1, _f].ravel() if basis.facet_dofs.size else []]]
                   for _f in fbi.find]

    if SIDE == "dirichlet":
        u_if = sample(imp, "values", (UI_X, UI_Y), y_if)
        # every interface node but the ends the outer data hold (iface_bc_n's nodes, in its order): an end on a
        # natural edge is held at the partner's displacement, as every interface node; an end on a held edge
        # keeps the outer data
        keep = ~_ends
        sol[nd[0, iface_bc_n]] = u_if[keep, 0]
        sol[nd[1, iface_bc_n]] = u_if[keep, 1]
        D = np.unique(np.concatenate([outer_dofs, iface_bc_dofs]))
    else:
        t_if = sample(imp, "normal_fluxes", (TI_X, TI_Y), y_if)
        gnod = basis.zeros()                   # the trace of the partner's samples
        gnod[nd[0, iface_n]] = t_if[:, 0]
        gnod[nd[1, iface_n]] = t_if[:, 1]
        # APPLY the partner's numbers UNCHANGED (+ integral(g . v) ds_interface)
        b = b + asm(traction, fbi, t=fbi.interpolate(gnod))
        # `b_vol` above still holds the VOLUME load alone — the traction recovery
        # below subtracts that, not this, and the distinction is the whole point.

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve, from D, the set your
#   solve condenses (dof numbers, or a mask over the dofs): a dof in D is held, at its value in sol, and every other is
#   free, both dofs of every node of basis (at degree 2 the edge and cell nodes too). Held values are imposed values: a
#   dof held on an outer edge carries that edge's data at its own point, OUTER[edge](x, y), to the floating-point zero.
#   An end of the interface on a held edge is held with that edge on both roles: a held end node missing from the
#   solve's own list is held by nothing (measured: fills that left the interface's ends out of the edges they held).
from openpaso_interface import held_boundary_reason
_hd = np.zeros(basis.N, bool)
_hd[np.flatnonzero(np.asarray(D)) if np.asarray(D).dtype == bool else np.asarray(D, int).ravel()] = True
_why = held_boundary_reason(_xy.T, np.column_stack([_hd[nd[0]], _hd[nd[1]]]), OUTER, ((X0, X1), (Y0, Y1)), TOL,
                            _GAMMA, SIDE == "dirichlet", values=np.column_stack([sol[nd[0]], sol[nd[1]]]),
                            cfg=_cfg_all, unknowns=("ux", "uy"))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one in D, the set the solve condenses, at its value in "
                     f"sol: D must hold exactly the dofs of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface's" if COUPLED else "") + ". Nothing was solved.")

# Uses: A, b, sol and D.
# Leaves:
#   `sol`  the displacement: its held values at every dof in D, and the assembled system solved on the free dofs.
# The lines after it stop when a value of the solved field is not finite, when on the Dirichlet role the solution misses
# the partner's values at an interface node no outer value holds by more than the floating-point zero, when an exported
# value or traction is not finite, when on the Neumann role the recovered interface load is zero in floating point at
# every interface node no outer value holds, while the import's own load there is not, when on the Dirichlet role the
# exported traction is not zero and is the partner's array negated, bit for bit, or when the export's coordinates are
# empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
sol = solve(*condense(A, b, x=sol, D=D))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
from openpaso_interface import refuse_non_finite
refuse_non_finite(sol)   # served: a solved field that is not finite stops every side here, with one code too

# ── DID THE PARTNER'S DISPLACEMENT ENTER THE SOLVE? (served) ─ keep this block.
#    A Dirichlet side whose solve dropped the interface dofs returns its own
#    answer, exports it, and the coupling "converges" in two iterations to two
#    fields that disagree at the interface (measured: 150-200 %).
if COUPLED and SIDE == "dirichlet" and len(iface_bc_n):
    _want = np.stack([u_if[keep, 0], u_if[keep, 1]], axis=1)
    _got = np.stack([sol[nd[0, iface_bc_n]], sol[nd[1, iface_bc_n]]], axis=1)
    from openpaso_interface import REL_FLOOR
    # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
    # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
    # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
    # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
    # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
    # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
    _hold = REL_FLOOR
    if np.abs(_got - _want).max() > _hold * float(np.abs(_want).max()):
        raise SystemExit("EXPORT SELF-CHECK: the partner's displacement is not in the solution at the "
                         f"interface nodes (largest gap {float(np.abs(_got - _want).max()):.3e}, above {_hold:g} "
                         "of the values, the floating-point zero: held values are imposed values): the "
                         "solve must keep the Dirichlet dofs D at the values set in "
                         "`sol` (condense(A, b, x=sol, D=D)); a solve that drops them returns this side's "
                         "own answer and couples to nothing." +
                             " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                             "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                             "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                             "tolerance.")

# Interface traction export q_out = -(sigma . n_own).
#
# WHY NOT AN L2 PROJECTION OF THE STRESS. That is, on the Neumann side: project -(sigma(u_h) . n_own) over the whole subdomain and
# sample it at the interface. The gradient of a P1 solution — and therefore the
# stress — is only O(h) accurate ON the boundary; the superconvergence points
# are interior, and the boundary trace is exactly what the coupling reads.
#
# THE CONSISTENT (REACTION) TRACTION. From
#     a(u,v) - (f,v) = int_dOmega (sigma(u) . n) . v ds = -int_Gamma q_out . v ds
# (the second equality is this file's sign convention, q_out = -(sigma . n_own))
# it follows that for every vector basis function phi_i on the interface
#     int_Gamma q_out . phi_i ds = -r_i,   r = A u_h - b_vol
# with r the UNCONSTRAINED residual: A and the loads are assembled with NO
# boundary condition applied and skfem's condense() returns copies, so the
# constrained rows of A still carry the reaction.
#
# ONE FORMULA, BOTH SIDES. Using that reaction on the Dirichlet side and the projection on the Neumann side rests on the reasoning that the
# Neumann interface dofs are free so r comes out ~0 there. That holds only when
# the residual is taken against a load that ALREADY CONTAINS the interface
# term. Subtract the VOLUME load alone and those same rows carry exactly the
# interface functional the partner applied:
#     (A u - b_vol)_i = int_Gamma g . phi_i ds
# On the Dirichlet side there is no interface term, so b == b_vol and the two
# cases are one expression.
#
# WHAT IS MEASURED, AND WHAT IS ONLY ALGEBRA. Handing the NEUMANN side a
# traction and asking for it back is an ASSEMBLY IDENTITY, not a convergence
# test: on free interface rows r = A u - b_vol IS M_Gamma g, so the export is
# the L2 projection of -g onto the trace space for ANY correct assembly of ANY
# equation: no evidence of an order. That fixture is kept
# (tests/test_interface_flux_recovery.py) for what it really tests, and for a
# VECTOR participant the blocked-dof mapping below is exactly the kind of
# defect it catches and a field-error check does not.
#
# THE ORDER is measured on the DIRICHLET side against an ANALYTIC interface
# flux the participant is never handed
# (tests/test_interface_flux_converges_to_a_known_exact_flux.py). Scalar
# conduction, FEniCSx, the same recovery, 8/16/32/64 uniform triangle meshes,
# max error over interior interface nodes:
#     2.889e-01  7.243e-02  1.814e-02  4.556e-03   ORDER 1.996  1.998  1.993
# and only first order (1.10, 1.06, 1.04) at the two nodes where the interface
# meets the outer boundary.
#
# THE RETIRED L2-PROJECTED GRADIENT: order 0.93 away from the ends, 0.50 in rms, and
# none in the max norm with the near-end nodes (stalls at 2.6, true flux 2 to 5).
if COUPLED:                            # the n = 1 case recovers no interface traction
    r = A @ sol - b_vol                    # r = A u_h - b_vol, no bc applied
    idx = np.column_stack([nd[0, iface_n], nd[1, iface_n]])    # (nnode, 2) dofs, blocked by component

    # THE CONSISTENT DENSITY: int Q . phi_i ds = -r_i at every interface node. An
    # interface corner the outer data hold is on the outer Dirichlet boundary (found by
    # position, _ends, so an outer_n that leaves it out does not let it through): its row
    # carries the OUTER reaction too, so it is dropped, its end value the degree-k
    # polynomial through the next k + 1 nodes (openpaso_density). BOTH sides.
    from openpaso_density import trace_density
    suspect = _ends | np.isin(iface_n, outer_n)
    Q = np.asarray(trace_density(y_if, iface_cells, -np.asarray(r, float)[idx], suspect))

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
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,ux,uy\n")
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        for _i in range(_xy.shape[1]):
            _f.write(f"{_num(_xy[0, _i])},{_num(_xy[1, _i])},{_num(sol[nd[0, _i]])},{_num(sol[nd[1, _i]])}\n")
    # THE LEVEL'S CELLS (the contract): each cell of this mesh, its nodes in VTK order, as rows of the field
    # file (its row i is node i, the one whose dofs are nd[:, i]): the cell's dofs in the one component's
    # basis (basis.split_bases()[0], numbered as nd[0] lists the x-dofs) put into VTK order from that element's
    # own reference dof locations (its doflocs) by vtk_permutation.
    from openpaso_interface import OwnElements, vtk_permutation, write_cells, write_side_interface
    _sb = basis.split_bases()[0]
    _cells = np.asarray(_sb.element_dofs).T[:, vtk_permutation(_sb.elem.doflocs)].tolist()
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
    # interface points (config.json "interface_points", else every node of its interface cells), each from an
    # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
    # receives. openpaso_interface is on the import path couple and couple_levels give a participant.
    if COUPLED:                                      # the n = 1 case has no interface file
        _legs = [((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))]
        write_side_interface(f"interface_level{LEVEL}.csv",     # every node of each cell (Q2: 9), not its corners
                             OwnElements(_xy.T.tolist(), _cells, DEGREE),
                             [(float(sol[nd[0, _i]]), float(sol[nd[1, _i]])) for _i in range(_xy.shape[1])],
                             _legs, _cfg, lam=LAM, mu=MU)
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
    print(f"[skfem_elastic per-level dump] level {LEVEL} dump failed: "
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
    _chk_vals = np.asarray([[sol[nd[0, i]], sol[nd[1, i]]] for i in iface_n], float).ravel()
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
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_ids = np.asarray(idx, int)[_chk_on]                # their dofs, one per component
        _chk_zr = REL_FLOOR * (abs(A) @ np.abs(np.asarray(sol, float)) + np.abs(np.asarray(b_vol, float)))[_chk_ids]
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
    #  applied traction can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.any(_chk_flux) and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement",
        "n_points": int(len(iface_n)),
        "coordinates": [([float(IFACE_X), float(yy)] if AX == 0 else [float(yy), float(IFACE_X)])
                        for yy in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "values": [[float(sol[nd[0, i]]), float(sol[nd[1, i]])] for i in iface_n],
        "normal_fluxes": [[float(q0), float(q1)] for q0, q1 in Q],
        "degree": DEGREE,
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
    }), indent=2))
