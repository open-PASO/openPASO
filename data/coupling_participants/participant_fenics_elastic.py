"""FEniCSx (dolfinx) VECTOR participant for the openPASO `couple` driver.

Plane-strain linear elasticity  -div(sigma(u)) = b  on ONE rectangular
subdomain of a domain split by the straight interface config.json declares,
x = IFACE_X (or y = IFACE_X when IFACE_AXIS is "y"). The interface state is a
VECTOR on BOTH channels:

    values        = displacement       u = (u_x, u_y)   at the interface nodes
    normal_fluxes = interface traction export            (SIGN CONVENTION below)

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

SIGN CONVENTION — the thing a vector coupling gets wrong silently.
`normal_fluxes` is exported as

    q_out = -(sigma . n_own)                       n_own = S * e_x

the scalar participants' convention for heat (q_out = -k dT/dn_own), so:

  * the two sides' exports CANCEL componentwise (n_own is anti-parallel across
    the interface): the interface check's flux mismatch is a conservation statement;
  * the NEUMANN side applies the partner's numbers UNCHANGED, as
    `L += inner(g, v) * ds`, because the natural boundary term of the
    elasticity weak form is +(sigma . n_own) . v = +q_out_partner . v.

Exporting the raw traction (sigma . n_own) instead flips the sign the Neumann
side applies; the iteration still converges, to the wrong answer.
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

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides NX, NY, DEGREE and names the level; the per-level
#    dumps below carry that level so the coarse levels survive the fine ones.
LEVEL = 1
_cfg = _cfg_all   # config.json and OPENPASO_CONFIG_JSON, read and checked above
try:
    LEVEL = int(_cfg.get("level", LEVEL))
    NX = int(_cfg.get("nx", NX))
    NY = int(_cfg.get("ny", NY))
except (ValueError, TypeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON: the level and the mesh keys nx, ny "
                     f"could not be read ({_cfg_exc!r}); fix them, nothing was solved")
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE {DEGREE}: served: 1, 2")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))   # plane strain
MU = E_MOD / (2.0 * (1.0 + NU))

AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
OUTER_X = S = None                         # the interface's opposite face and normal (coupled only)
if COUPLED:
    OUTER_X = LO if abs(IFACE_X - HI) < abs(IFACE_X - LO) else HI
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S * e_AX
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
_TOL_IF = coord_tol(_cfg_all.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares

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


def sample(imp, key, fallback, y, cells):
    """The partner's VECTOR samples at THIS side's interface points, COMPONENT BY
    COMPONENT (the driver does no interpolation; one np.interp over a flattened
    (N, 2) array interleaves the components: right length, every number wrong).
    `cells` this side's interface cells (positions in `y`), the partner's its
    exports.json "cells" and "degree". Returns (len(y), ncomp)."""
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
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp["degree"], key == "values", cells, imp["cells"]),
                      float).reshape(len(y), -1)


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

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE (1: triangles, 2: quadrilaterals), LAM, MU, B_SRC, OUTER, FACE_OF,
#   _TOL_IF, COUPLED, AX and IFACE_X.
# Leaves:
#   `domain`  a Mesh of the box: V and ds_if are built on it, and the served lines check ds_if on it.
#   `V`  a FunctionSpace, the two-component Lagrange space of DEGREE on domain.
#   `xy`  the coordinates of V's nodes, one row per node, node n carrying the dofs 2n and 2n + 1.
#   `v`  the test function of V: the Neumann role's lines add the partner's traction with it.
#   `a`  the bilinear form of plane-strain elasticity with LAM and MU, a UFL form with no condition in it.
#   `L_vol`  the linear form of the body force alone, in v: the served lines start the load from it, and the recovery
#     subtracts it.
#   `bcs`  a list of dirichletbc holding OUTER's displacement on exactly the nodes of the edges OUTER holds: the
#     Dirichlet role's lines append the interface's, and the served lines read which dofs it holds, at which values.
#   `ds_if`  a Measure over exactly the interface facets (over no facet with no interface): the served lines
#     integrate over it.
#   `outer_n`  an integer array of the nodes (rows of xy) on the edges OUTER holds, numbered as V numbers them: node i
#     lies at row i of xy, the coordinates of V's nodes, where the served lines read its position. Numbers of the
#     mesh's own points number the nodes otherwise at DEGREE 2: the vertices that locate_entities_boundary finds at
#     dimension 0 and the rows of the mesh's geometry are numbered over the mesh's corners alone (measured on this
#     install, a Q2 mesh of 4 x 4 cells: 8 of its 16 boundary vertices, read by V's numbering, lie inside the domain,
#     and on P1 triangles of 4 x 4 cells the geometry's rows were V's nodes and no boundary vertex lay inside).
# The lines after it stop when a node outer_n names lies inside the domain by V's numbering, when this side's nodes do
# not cover the declared interface from end to end, once, when ds_if does not measure exactly the interface line, or
# when a node is held or free otherwise than the data say, or held at another value than the outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1, (2,)))
if DEGREE == 2:                     # Q2: quadrilaterals, degree 2
    domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                    [NX, NY], dmesh.CellType.quadrilateral)
    V = fem.functionspace(domain, ("Lagrange", 2, (2,)))
fdim = domain.topology.dim - 1
domain.topology.create_connectivity(fdim, domain.topology.dim)

# tabulate_dof_coordinates() has ONE ROW PER NODE (dof block); the scalar
# array index of component c at node n is n*2 + c.
xy = V.tabulate_dof_coordinates()


def eps(w):
    return ufl.sym(ufl.grad(w))


def sigma(w):
    return 2.0 * MU * eps(w) + LAM * ufl.tr(eps(w)) * ufl.Identity(2)


u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(sigma(u), eps(v)) * ufl.dx
b_src = fem.Function(V)
b_src.interpolate(lambda X: np.vstack(B_SRC(X[0], X[1])))
# KEPT SEPARATE FROM L ON PURPOSE. The traction recovery below subtracts the
# VOLUME load alone, on both sides; adding the interface term into the same
# form is what made the reaction look like zero on the Neumann side.
L_vol = ufl.inner(b_src, v) * ufl.dx
L = L_vol

# ── Dirichlet on the outer edges OUTER holds, each at its data ────────────
g_out = fem.Function(V)
g_out.x.array[:] = 0.0
_held = {_p: np.where(np.abs(xy[:, FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]])
                      <= _TOL_IF)[0] for _p, _g in OUTER.items() if _g is not None}
outer_n = np.unique(np.concatenate(list(_held.values()) or [np.zeros(0, int)]))
for _p, _n in _held.items():
    _ux, _uy = OUTER[_p](xy[_n, 0], xy[_n, 1])
    g_out.x.array[2 * _n] = _ux
    g_out.x.array[2 * _n + 1] = _uy
bcs = [fem.dirichletbc(g_out, outer_n.astype(np.int32))]

# One definition of the interface measure, used by the Neumann branch to APPLY
# the partner's traction and by the Dirichlet branch to RECOVER its own.
facets = (dmesh.locate_entities_boundary(domain, fdim, lambda x: np.abs(x[AX] - IFACE_X) <= _TOL_IF)
          if COUPLED else np.zeros(0, np.int32))               # n = 1: no interface, a measure over no facet
tags = dmesh.meshtags(domain, fdim, np.sort(facets),
                      np.full(len(facets), 7, dtype=np.int32))
ds_if = ufl.Measure("ds", domain=domain, subdomain_data=tags)(7)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# outer_n NUMBERS ITS NODES AS V DOES (served): read by V's numbering, node i at row i of V.tabulate_dof_coordinates()
#    (the dofs 2i and 2i + 1), a node outer_n names lies on an edge of the box, never inside the domain. A held set
#    numbered otherwise names other nodes, most of them inside the domain.
_xy_v = V.tabulate_dof_coordinates()
_n_out = np.unique(np.arange(_xy_v.shape[0])[outer_n])            # the nodes outer_n names, once each
_inside = _n_out[np.all([(_xy_v[_n_out, _a] > _lo + _TOL_IF) & (_xy_v[_n_out, _a] < _hi - _TOL_IF)
                         for _a, (_lo, _hi) in enumerate(((X0, X1), (Y0, Y1)))], axis=0)]
if len(_inside):
    _i = int(_inside[0])
    raise SystemExit(f"NODE NUMBERS: {len(_inside)} of the {len(_n_out)} nodes outer_n names lie inside the domain, "
                     f"read by V's numbering (node i at row i of V.tabulate_dof_coordinates(), with the dofs 2i and "
                     f"2i + 1): node {_i} lies at ({_xy_v[_i, 0]:g}, {_xy_v[_i, 1]:g}). A node of an edge OUTER holds "
                     "lies on the box's boundary: outer_n numbers its nodes as V does, and numbers of the mesh's own "
                     "points number them otherwise (at degree 2, for one, the vertices locate_entities_boundary finds "
                     "at dimension 0 and the rows of domain.geometry.x, which number the mesh's corners alone). "
                     "Nothing was solved.")

# ── THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this
#    block. Which nodes lie on the interface is the coupling's bookkeeping, not the solve's: they are read here from
#    V's own nodes (one row of V.tabulate_dof_coordinates() per node, node n carrying the dofs 2n and 2n + 1), never
#    built in a hole: iface_n, every node on the declared line, sorted along it; y_if their coordinate along it (x on a
#    horizontal line: the name is the vertical case's); a mesh that does not cover the line from end to end, once,
#    stops there. THE TWO INTERFACE CORNERS BELONG TO THE OUTER BOUNDARY, ON BOTH SIDES, where the outer data hold the
#    faces the interface ends on (END_HELD): they carry a prescribed displacement in the un-split problem, so they stay
#    Dirichlet in both subproblems (handed to the interface they leave the Neumann side well posed and converging, a
#    few percent off -- measured, 4.7% in the interface displacement and 28% in the interface traction, on a coupling
#    whose residual reached 1e-10 and whose flux balanced); they are still exported: iface_bc_n is iface_n without
#    them, in the same order. And ds_if must measure the interface line: a measure over facets tagged nowhere
#    integrates over NOTHING, with no error, so the Neumann load and the traction weights come out zero.
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _rows, _at = interface_nodes(V.tabulate_dof_coordinates(), _TOL_IF, AX, IFACE_X, (ALO, AHI))
    iface_n, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    _ends = (((np.abs(y_if - ALO) <= _TOL_IF) & END_HELD[0])
             | ((np.abs(y_if - AHI) <= _TOL_IF) & END_HELD[1]))          # the interface's ends the outer data hold
    iface_bc_n = iface_n[~_ends]
    _xc = ufl.SpatialCoordinate(domain)
    _len = float(fem.assemble_scalar(fem.form(fem.Constant(domain, default_scalar_type(1.0)) * ds_if)))
    _off = float(fem.assemble_scalar(fem.form((_xc[AX] - IFACE_X) ** 2 * ds_if)))
    # ds_if MEASURES THE LINE: its length is the line's within the coordinate identity of its two ends (2 TOL) and the
    # rounding of the sum over its facets (gamma_(n+4), n the interface nodes: Higham 2002, Lemma 3.1), and each of its
    # points lies on the line within the identity (the squared distance integrates to at most (2 TOL)^2 of the length)
    _gl = (len(iface_n) + 4) * 2.0 ** -53
    if abs(_len - (AHI - ALO)) > 2.0 * _TOL_IF + _gl / (1.0 - _gl) * _len or _off > (2.0 * _TOL_IF) ** 2 * _len:
        raise SystemExit("INTERFACE MEASURE: two served lines integrate over ds_if, and "
                         + ("it measures nothing: no facet carries its tag" if _len == 0.0 else
                            f"it measures a boundary of length {_len:g} that is not exactly the interface "
                            f"line (length {AHI - ALO:g})")
                         + f". Tag the facets of the line {'xy'[AX]} = {IFACE_X:g}, and only those: "
                         f"locate_entities_boundary hands its marker the coordinates x, with x[0] = x and "
                         f"x[1] = y.")

    # ── THE INTERFACE CELLS (served) ─ keep this block. Each facet ds_if measures, its nodes as
    #    positions in iface_n in VTK line order [end0, end1(, mid)]: the cells this side's trace
    #    lives on. The partner's data are carried onto them, the density below is taken on them,
    #    and exports.json declares them.
    _tg, _id = ds_if.subdomain_data(), np.atleast_1d(ds_if.subdomain_id())
    _pos = {int(_d): _i for _i, _d in enumerate(iface_n)}
    iface_cells = _facet_cells(V, _tg.indices[np.isin(_tg.values, _id)], _pos)

    if SIDE == "dirichlet":
        g = fem.Function(V)
        g.x.array[:] = 0.0
        u_if = sample(imp, "values", (UI_X, UI_Y), y_if, iface_cells)
        g.x.array[2 * iface_n] = u_if[:, 0]
        g.x.array[2 * iface_n + 1] = u_if[:, 1]
        bcs.append(fem.dirichletbc(g, iface_bc_n.astype(np.int32)))
    else:
        g = fem.Function(V)
        g.x.array[:] = 0.0
        t_if = sample(imp, "normal_fluxes", (TI_X, TI_Y), y_if, iface_cells)
        g.x.array[2 * iface_n] = t_if[:, 0]
        g.x.array[2 * iface_n + 1] = t_if[:, 1]
        # APPLY the partner's numbers UNCHANGED
        L = L_vol + ufl.inner(g, v) * ds_if

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve, from bcs, the list of
#   this side's conditions: a dof a dirichletbc of bcs holds (its dof_indices()) is held, at the value that condition
#   sets there, and every other is free, both dofs of every node of V (V.tabulate_dof_coordinates(), node n carrying the
#   dofs 2n and 2n + 1: at degree 2 the edge and cell nodes too). Held values are imposed values: a dof held on an outer
#   edge carries that edge's data at its own point, OUTER[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
_hv = np.full((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts)
              * V.dofmap.index_map_bs, np.nan)
_hd = np.zeros(len(_hv), bool)
for _bc in bcs:
    _hd[np.asarray(_bc.dof_indices()[0], int)] = True
    _bc.set(_hv)                                     # the value the condition holds, at each of its dofs
_why = held_boundary_reason(V.tabulate_dof_coordinates(), _hd.reshape(-1, 2), OUTER, ((X0, X1), (Y0, Y1)), _TOL_IF,
                            _GAMMA, SIDE == "dirichlet", values=_hv.reshape(-1, 2), cfg=_cfg_all, unknowns=("ux", "uy"))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a dirichletbc of bcs holds: bcs must hold exactly "
                     f"the dofs of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface's" if COUPLED else "") + ". Nothing was solved.")

# Uses: a, L (L_vol, with the partner's traction on the Neumann role), bcs and V.
# Leaves:
#   `uh`  a Function on V, the displacement solved from a against L, held by bcs.
# The lines after it stop when a value of the solved field is not finite, when on the Dirichlet role the solution misses
# the partner's values at an interface node no outer value holds by more than the floating-point zero, when an exported
# value or traction is not finite, when on the Neumann role the recovered interface load is zero in floating point at
# every interface node no outer value holds, while the import's own load there is not, when on the Dirichlet role the
# exported traction is the partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
uh = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="cpl",
                   petsc_options={"ksp_type": "preonly",
                                  "pc_type": "lu"}).solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
from openpaso_interface import refuse_non_finite
refuse_non_finite(uh.x.array)   # served: a solved field that is not finite stops every side here, with one code too

# ── DID THE PARTNER'S DISPLACEMENT ENTER THE SOLVE? (served) ─ keep this block.
#    A Dirichlet side whose solve lost the interface condition returns its own
#    answer and the coupling "converges" to two fields that disagree there.
if COUPLED and SIDE == "dirichlet" and len(iface_bc_n):
    _ib = np.asarray(iface_bc_n, int)
    _gap = float(max(np.abs(uh.x.array[2 * _ib] - g.x.array[2 * _ib]).max(),
                     np.abs(uh.x.array[2 * _ib + 1] - g.x.array[2 * _ib + 1]).max()))
    from openpaso_interface import REL_FLOOR
    # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
    # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
    # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
    # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
    # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
    # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
    _hold = REL_FLOOR
    if _gap > _hold * float(np.abs(g.x.array).max()):
        raise SystemExit("EXPORT SELF-CHECK: the partner's displacement is not in the solution at the "
                         f"interface nodes (largest gap {_gap:.3e}, above {_hold:g} of the values, the "
                         "floating-point zero: held values are imposed values): the solve must carry "
                         "the interface Dirichlet condition in its "
                         "bcs; a solve without it returns this side's own answer and couples to nothing." +
                             " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                             "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                             "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                             "tolerance.")

# Interface traction export q_out = -(sigma . n_own).
#
# WHY NOT AN L2 PROJECTION OF THE STRESS over the subdomain, sampled at the
# interface (this file's former Neumann side)? The gradient of a degree-k solution — and so the
# stress — is only O(h^k) accurate ON the boundary; the superconvergence points
# are interior, and the boundary trace is exactly what the coupling reads.
# Measured earlier against a manufactured solution with a known exact interface
# traction, the projection converged at order ~1 while the consistent traction
# below converged at ~2, so the recovery, not the physics and not the partner,
# was setting the answer. (That is a different experiment from the one under
# MEASURED below, which imposes a traction and asks for it back; there the
# projection does not merely lose an order, it does not converge at all.)
#
# THE CONSISTENT (REACTION) TRACTION. From
#     a(u,v) - (f,v) = int_dOmega (sigma(u) . n) . v ds = -int_Gamma q_out . v ds
# (the second equality is this file's sign convention, q_out = -(sigma . n_own))
# it follows that for every vector basis function phi_i on the interface
#     int_Gamma q_out . phi_i ds = -r_i,   r = A u_h - b_vol
# with r the UNCONSTRAINED residual: assembled with no boundary condition
# applied and with the constrained rows NOT zeroed, because on the Dirichlet
# side those rows ARE the reaction.
#
# ONE FORMULA, BOTH SIDES. Using that reaction only on the Dirichlet side and the L2-projected stress on the Neumann side rests on the reasoning that the Neumann interface dofs are free, so the discrete
# equations hold on them and r comes out ~0. That is true only when the
# residual is taken against a load that ALREADY CONTAINS the interface term.
# Subtract the VOLUME load alone and those same rows carry exactly the
# interface functional the partner applied, componentwise:
#     (A u - b_vol)_(i,c) = int_Gamma g_c phi_i ds
# On the Dirichlet side there is no interface term at all, so b == b_vol and
# the two cases are the same expression.
#
# MEASURED ON THIS FILE, on the Neumann side, by handing it a traction that
# VARIES along the interface — t = (2 + 3 sin 4y, -1 + 2 cos 3y), as if a
# partner had exported it — and asking for it back. Interior interface nodes,
# n = 8/16/32 uniform triangle meshes, non-zero body force, max error per
# component (the two ends are outer-Dirichlet, a different quantity, and are
# reported apart):
#     projected stress   tx 3.26, 4.54, 5.84   ty 6.52, 7.06, 7.84
#                        orders -0.11, -0.15 — it does not converge, it GROWS,
#                        against a true traction whose size is 1 to 5
#     reaction vs b_vol  tx 1.96e-02, 4.98e-03, 1.25e-03
#                        ty 7.40e-03, 1.87e-03, 4.68e-04
#
# THE SECOND ROW IS NOT A CONVERGENCE RESULT. On the Neumann side the free
# interface rows satisfy (A u - b_vol)_i = (M_Gamma g)_i IDENTICALLY (the row
# was measured with the export -(M_Gamma g)/(M_Gamma 1); a bare NumPy P1 mass
# matrix with no PDE reproduces it to five significant figures). The recovery's ORDER is
# measured on the DIRICHLET side against an analytic flux
# (tests/test_interface_flux_converges_to_a_known_exact_flux.py): 1.996, 1.998,
# 1.993 on 8/16/32/64, scalar conduction.
#
# The fixture still fails loudly on a flipped sign, a wrong interface weight, a
# mistagged facet set and a blocked-dof mapping that divides one node's
# component by another node's weight. The projected-stress row is a genuine
# measurement. The Dirichlet side's export (b == b_vol) is unchanged by it.
#
# THE DOFS ARE BLOCKED: V carries two scalar dofs per node, at array positions
# 2*n and 2*n+1. Do NOT index a blocked array with `iface_n` itself: those are
# NODE numbers, and entry n of a blocked array is component n % 2 of node n // 2,
# i.e. a different node's dof, silently.

if COUPLED:                                      # the n = 1 case recovers no interface traction
    Amat = _fp.assemble_matrix(fem.form(a))          # no bcs= on purpose
    Amat.assemble()
    bvec = _fp.assemble_vector(fem.form(L_vol))      # no lifting, no set_bc
    bvec.ghostUpdate()
    r = Amat.createVecLeft()
    Amat.mult(uh.x.petsc_vec, r)
    r.axpy(-1.0, bvec)

    idx = np.column_stack([2 * iface_n, 2 * iface_n + 1])   # blocked, (n_iface, 2)

    # THE CONSISTENT DENSITY: int Q . phi_i ds = -r_i at every interface node. An
    # interface corner the outer data hold is on the outer Dirichlet boundary (found by
    # position, _ends, so an outer_n that leaves it out does not let it through): its row
    # carries the OUTER reaction too, so it is dropped, its end value the degree-k
    # polynomial through the next k + 1 nodes (openpaso_density). BOTH sides.
    from openpaso_density import trace_density
    suspect = _ends | np.isin(iface_n, outer_n)
    Q = np.asarray(trace_density(y_if, iface_cells, -r.array[idx], suspect))

    U = np.column_stack([uh.x.array[2 * iface_n], uh.x.array[2 * iface_n + 1]])
    print(f"[fenics {SIDE}] interface n={len(U)} "
          f"ux=[{U[:,0].min():.6g},{U[:,0].max():.6g}] "
          f"uy=[{U[:,1].min():.6g},{U[:,1].max():.6g}] "
          f"tx=[{Q[:,0].min():.6g},{Q[:,0].max():.6g}] "
          f"ty=[{Q[:,1].min():.6g},{Q[:,1].max():.6g}]")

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
# traction, named by LEVEL, never overwritten by the next level (exports.json is).
# Interpolate THESE onto the probe points your task names. A file the next
# level overwrites cannot carry a mesh study.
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
        for _i, (_px, _py) in enumerate(xy[:, :2]):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(uh.x.array[2 * _i])},{_num(uh.x.array[2 * _i + 1])}\n")
    # THE LEVEL'S CELLS (the contract): each cell of V, its nodes as rows of the field file in VTK order.
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _cells = _vtk_cells(V)
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
    # interface points (config.json "interface_points", else every node of its interface cells), each from an
    # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
    # receives. openpaso_interface is on the import path couple and couple_levels give a participant.
    if COUPLED:                                      # the n = 1 case has no interface file
        _legs = [((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))]
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(xy[:, :2].tolist(), _cells, DEGREE),
                             [(float(uh.x.array[2 * _i]), float(uh.x.array[2 * _i + 1])) for _i in range(len(xy))],
                             _legs, _cfg, lam=LAM, mu=MU)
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
    print(f"[fenics_elastic per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")
# exports.json LAST: the driver takes its existence as proof of success.
# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a traction of ~0); and a traction that is the
#    partner's array negated instead of a recovery from THIS side's own system.
#    A displacement of ~0 still couples, converges and hands in three tidy
#    levels.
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
        import scipy.sparse as _sps
        _chk_ip, _chk_ix, _chk_av = Amat.getValuesCSR()
        _chk_abs = _sps.csr_matrix((np.abs(np.asarray(_chk_av, float)), np.asarray(_chk_ix, int),
                                    np.asarray(_chk_ip, int)), shape=Amat.getSize())
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_ids = np.asarray(idx, int)[_chk_on]                # their dofs, one per component
        _chk_n = _chk_abs.shape[0]
        _chk_zr = REL_FLOOR * (_chk_abs @ np.abs(np.asarray(uh.x.array, float)[:_chk_abs.shape[1]])
                               + np.abs(np.asarray(bvec.array, float)[:_chk_n]))[_chk_ids]
        _chk_ri = np.abs(np.asarray(r.array, float)[_chk_ids])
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
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement",
        "degree": int(DEGREE),
        "n_points": int(len(iface_n)),
        "coordinates": [([float(IFACE_X), float(y)] if AX == 0 else [float(y), float(IFACE_X)])
                        for y in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,                   # line cells of a 2-D side
        "values": [[float(a_), float(b_)] for a_, b_ in U],
        "normal_fluxes": [[float(a_), float(b_)] for a_, b_ in Q],
    }), indent=2))
