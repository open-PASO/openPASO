"""FEniCSx (dolfinx) THERMO-ELASTIC participant for the openPASO `couple` driver.

Steady thermoelasticity on ONE rectangular subdomain of a domain split by the
straight interface config.json declares, x = IFACE_X, plane strain, small strain:
    -div(k grad T) = f_T
    -div(sigma_tot(u, T)) = f_u,   sigma_tot = 2 mu eps(u) + lam tr(eps(u)) I - beta T I
The heat equation does not depend on u; the displacement depends on T through
the thermal stress. The interface carries BOTH fields as ONE state with THREE
components per point:

    values        = [T, ux, uy]     the interface field
    normal_fluxes = [q, qx, qy]     the outward flux export, SIGN CONVENTION below

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

SIGN CONVENTION -- the thing a vector coupling gets wrong silently:
    q        = -(k grad T) . n_own                 n_own = S * e_x, this side's
    (qx, qy) = -(sigma_tot . n_own)                outward normal
the SAME rule for the traction as for the heat flux (minus the flux of the
conserved quantity through n_own). The two sides' exports then CANCEL
componentwise, and the NEUMANN side applies the partner's numbers UNCHANGED
(`L += g * v * ds` and `L += inner(g, v) * ds`), because the natural boundary
terms of the two weak forms are +(k grad T . n_own) v and +(sigma . n_own) . v.
A task that asks for the OUTWARD TRACTION sigma_tot . n_out in a file gets
MINUS (qx, qy); q as it is.

WEAK FORM OF THE THERMAL TERM. With the discrete temperature T_h in hand,
    int sigma_el(u):eps(v) dx = int f_u.v dx + int beta T_h div(v) dx + int_Gamma (sigma_tot.n).v ds
so the thermal stress is a VOLUME term in T_h, no derivative of T_h needed,
and the imported traction is the partner's sigma_tot . n (thermal part
included), applied as it comes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import dolfinx                # the MODULE, so dolfinx.log.set_log_level(...) resolves:
                              # a run log that must carry this code's own output needs it,
                              # and `from dolfinx import fem` alone leaves `dolfinx` undefined
import ufl
from dolfinx import default_scalar_type, fem, mesh as dmesh
from dolfinx.fem import petsc as _fp
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, lam, mu, beta, the sources, the outer data of T and u) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key.
SIDE      = "neumann"     # SETTING: "dirichlet" (import T,u; export flux+traction) | "neumann"
PARTNER   = "A"           # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 26, 46        # SETTING: this subdomain's OWN mesh; halve h per level (nx, ny per level)
T_INIT, UX_INIT, UY_INIT = 0.0, 0.0, 0.0   # SETTING: iteration-1 fallback field
Q_INIT    = (0.0, 0.0, 0.0)                # SETTING: iteration-1 fallback flux/traction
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

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block: x0, x1, y0, y1, k, lam, mu, beta, the
#    interface (the block below), T_outer and u_outer (the outer-data block below), and source_T, source_ux,
#    source_uy as strings in x and y (`^` allowed), through openpaso_interface.problem_data (their presence and the
#    box) and declared_k (the one rule for k); a datum this contract needs that config.json does not state stops it
#    here, naming the key. It sets X0, X1, Y0, Y1, K, LAM, MU, BETA (sigma_tot = sigma_el - BETA*T*I, plane strain),
#    T_OUTER, U_OUTER, F_T (the heat source at NumPy arrays x, y) and F_U (the body force, two arrays).
#    Measured on coupled runs: the side written as CODE solved a textbook
#    sine source while its own config.json held the problem's source; a source
#    typed twice is transcribed once wrong. The audit's equation check reads the
#    same keys, so a side that states them is also the side it can judge.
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
    _D = problem_data(_cfg_all, numbers=("lam", "mu"),
                      need=("box", "k", "lam", "mu", "beta", "source_T", "body_force", "T_outer", "u_outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge x = X0 or X1 of its box.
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
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg_all.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
from openpaso_interface import declared_k        # the one rule for k (one number here)
try:
    _k, _k_note = declared_k(_cfg_all)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
K = _k
if _k_note:
    print(_k_note)
LAM, MU, BETA = _D["lam"], _D["mu"], _D["beta"]
T_OUTER, U_OUTER = _cfg_all.get("T_outer"), _cfg_all.get("u_outer")   # in their form: the outer-data block below
_fT_cfg = _expr_fn(_cfg_all["source_T"])
_fx_cfg, _fy_cfg = _expr_fn(_cfg_all["source_ux"]), _expr_fn(_cfg_all["source_uy"])


def F_T(x, y):
    """The heat source config.json states, at NumPy arrays x, y."""
    return _fT_cfg(x, y)


def F_U(x, y):
    """The body force config.json states, (f_x, f_y) at NumPy arrays x, y."""
    return _fx_cfg(x, y), _fy_cfg(x, y)


# ALL THREE SOURCES ARE ECHOED: a run whose config carried the heat source and "0.0" for both body-force
# components solved a different momentum problem with the temperature right, and the console said f_T only.
print(f"SOURCES IN USE: from config.json; f_T = {str(_cfg_all.get('source_T'))[:90]}"
      + f"; f_ux = {str(_cfg_all.get('source_ux'))[:60]}; f_uy = {str(_cfg_all.get('source_uy'))[:60]}")
print(_D["said"])

OUTER_X = S = None                         # the interface's opposite face and normal (coupled only)
if COUPLED:
    OUTER_X = X0 if abs(IFACE_X - X1) < abs(IFACE_X - X0) else X1
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at the interface = S*e_x

# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "T_outer") and U_OUTER (config.json "u_outer") in
#    the problem file's form: a number or an expression in x and y (u: [u_x, u_y]) holds every outer edge of this side,
#    its box's edges less the interface; per edge {"left": .., "bottom": null, ..}, null a natural (T: zero flux; u:
#    traction-free) edge. openpaso_interface.outer_data is the one reader: OUTER_T and OUTER_U map each outer edge
#    (left, right, bottom, top) to a function of (x, y), or to None where it is natural; an edge the per-edge data do
#    not name stops this script, it is never guessed. The served dof sets below hold exactly the edges each holds.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg_all.get("print_digits"))
try:
    OUTER_T = outer_data(T_OUTER, OUTER_PIECES, key="T_outer", interface=_ON_GAMMA)
    OUTER_U = outer_data(U_OUTER, OUTER_PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: T " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER_T.items())
      + "; u " + "; ".join(f"{_p} " + ("traction free" if _g is None else "held") for _p, _g in OUTER_U.items()))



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
    """imports.json is {partner_name: InterfaceData}; `{}` on iteration 1. InterfaceData is the partner's exports.json block: "coordinates" (its interface nodes), "values" and
    "normal_fluxes" (one row per node), "degree" and "cells" (node index lists into "coordinates", VTK order:
    a degree-2 cell [end, end, middle]; the cells tile the interface from its first node to its last)."""
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        return _partner_block(json.loads(p.read_text() or "{}"))
    except json.JSONDecodeError:
        return None


def sample(imp, key, fallback, y, cells):
    """The partner's (N, 3) samples mapped onto THIS side's interface points,
    COMPONENT BY COMPONENT (one np.interp over a flattened array interleaves
    the components: right length, every number wrong). `cells` this side's
    interface cells (positions in `y`), the partner's its exports.json "cells"
    and "degree". Returns (len(y), 3)."""
    fb = np.asarray(fallback, float).ravel()
    if not imp or not imp.get("coordinates"):
        return np.tile(fb, (len(y), 1))
    ys = np.array([c[1] for c in imp["coordinates"]], float)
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

# Uses: the box X0..X1 by Y0..Y1, NX, NY and DEGREE.
# Leaves:
#   `domain`  a Mesh of the box with NX by NY cells, triangles at DEGREE 1 and quadrilaterals at DEGREE 2.
#   `ST`  a FunctionSpace, the scalar Lagrange space of DEGREE on domain: the temperature's.
#   `SU`  a FunctionSpace, the two-component Lagrange space of DEGREE on domain: the displacement's, component c of
#     node n at index 2n + c of its arrays, as the served lines index them.
# The lines after it stop when no dof of ST lies on the interface line.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
ST = fem.functionspace(domain, ("Lagrange", 1))
SU = fem.functionspace(domain, ("Lagrange", 1, (2,)))
if DEGREE == 2:                     # Q2: quadrilaterals, degree 2
    domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                    [NX, NY], dmesh.CellType.quadrilateral)
    ST = fem.functionspace(domain, ("Lagrange", 2))
    SU = fem.functionspace(domain, ("Lagrange", 2, (2,)))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── THE INTERFACE AND OUTER DOF SETS (served: the handshake onto the dofs) ──
# tabulate_dof_coordinates() has ONE ROW PER NODE; in SU's array component c of
# node n sits at index 2*n + c. Interface rows are sorted by y so the export
# order is the same every iteration. The outer sets are the outer edges each field's
# outer data hold (OUTER_T, OUTER_U): on a coupled side the box edges but the
# interface, in the n = 1 case (no interface) every box edge, each held or natural.
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg_all.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares
fdim = domain.topology.dim - 1
domain.topology.create_connectivity(fdim, domain.topology.dim)
xyT = ST.tabulate_dof_coordinates()
xyU = SU.tabulate_dof_coordinates()


def _on_held(xy, outer):
    """True at each row of xy (points) on an outer edge the data `outer` hold (the coordinate identity TOL)."""
    on = np.zeros(len(xy), bool)
    for _p, _g in outer.items():
        if _g is not None:
            on |= np.abs(xy[:, FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) <= TOL
    return on


outer_T = np.where(_on_held(xyT, OUTER_T))[0]
outer_U = np.where(_on_held(xyU, OUTER_U))[0]
if not COUPLED:                                    # the n = 1 case: no interface; every box edge is outer
    iface_T = iface_U = np.zeros(0, int)
    y_if, iface_cells = np.zeros(0), []
else:                                              # a coupled side: its interface and outer sets
    iface_T = np.where(np.abs(xyT[:, 0] - IFACE_X) <= TOL)[0]
    iface_T = iface_T[np.argsort(xyT[iface_T, 1])]
    y_if = xyT[iface_T, 1]
    iface_U = np.where(np.abs(xyU[:, 0] - IFACE_X) <= TOL)[0]
    iface_U = iface_U[np.argsort(xyU[iface_U, 1])]
    if len(iface_T) == 0:
        sys.exit(f"no interface DOFs at x={IFACE_X}: this subdomain spans [{X0},{X1}]")
    # THE INTERFACE CORNERS A FIELD'S OUTER DATA HOLD BELONG TO THE OUTER BOUNDARY, ON BOTH SIDES:
    # they keep the outer Dirichlet value and are never interface-imposed (measured: 4.7% in the
    # displacement and 28% in the traction when they were handed over).
    iface_bc_T = iface_T[~_on_held(xyT[iface_T], OUTER_T)]
    iface_bc_U = iface_U[~_on_held(xyU[iface_U], OUTER_U)]
    facets = dmesh.locate_entities_boundary(domain, fdim, lambda x: np.abs(x[0] - IFACE_X) <= TOL)
    tags = dmesh.meshtags(domain, fdim, np.sort(facets), np.full(len(facets), 7, dtype=np.int32))
    ds_if = ufl.Measure("ds", domain=domain, subdomain_data=tags)(7)
    # THE INTERFACE CELLS: each facet ds_if measures, its nodes as positions in iface_T (iface_U: the
    # same nodes) in VTK line order [end0, end1(, mid)]. The partner's data are carried onto them,
    # the density below is taken on them, and exports.json declares them.
    _tg, _id = ds_if.subdomain_data(), np.atleast_1d(ds_if.subdomain_id())
    _pos = {int(_d): _i for _i, _d in enumerate(iface_T)}
    iface_cells = _facet_cells(ST, _tg.indices[np.isin(_tg.values, _id)], _pos)
tT, vT = ufl.TrialFunction(ST), ufl.TestFunction(ST)
uu, vu = ufl.TrialFunction(SU), ufl.TestFunction(SU)

# ── THE INTERFACE ROLE (served) ────────────────────────────────────────────
# Dirichlet role: the partner's [T, ux, uy] become interface Dirichlet
# conditions (bcs_if_T, bcs_if_U) that YOUR solves below must include.
# Neumann role: the partner's [q, qx, qy] become the natural terms L_T_if and
# L_U_if that YOUR linear forms below must include, UNCHANGED.
bcs_if_T, bcs_if_U = [], []
L_T_if, L_U_if = 0, 0                             # the n = 1 case: these stay empty, nothing at an interface
if not COUPLED:
    pass
elif SIDE == "dirichlet":
    g = sample(imp, "values", (T_INIT, UX_INIT, UY_INIT), y_if, iface_cells)
    gT = fem.Function(ST)
    gT.x.array[:] = 0.0
    gT.x.array[iface_T] = g[:, 0]
    gU = fem.Function(SU)
    gU.x.array[:] = 0.0
    gU.x.array[2 * iface_U] = g[:, 1]
    gU.x.array[2 * iface_U + 1] = g[:, 2]
    bcs_if_T = [fem.dirichletbc(gT, iface_bc_T.astype(np.int32))]
    bcs_if_U = [fem.dirichletbc(gU, iface_bc_U.astype(np.int32))]
else:
    q = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
    gq = fem.Function(ST)
    gq.x.array[:] = 0.0
    gq.x.array[iface_T] = q[:, 0]
    gt = fem.Function(SU)
    gt.x.array[:] = 0.0
    gt.x.array[2 * iface_U] = q[:, 1]
    gt.x.array[2 * iface_U + 1] = q[:, 2]
    L_T_if = gq * vT * ds_if
    L_U_if = ufl.inner(gt, vu) * ds_if

# Uses: ST, SU and domain, tT and vT (on ST), uu and vu (on SU), K, LAM, MU, BETA, F_T and F_U (the heat source and
#   the body force at points), OUTER_T and OUTER_U with outer_T and outer_U (the outer dofs of ST and of SU), and the
#   interface role's bcs_if_T, bcs_if_U, L_T_if and L_U_if.
# Leaves:
#   `aT`  the bilinear form of conduction with K, in tT and vT, with no condition in it.
#   `au`  the bilinear form of plane-strain elasticity with LAM and MU, in uu and vu, with no condition in it.
#   `L_T_vol`  the linear form of the heat source alone, in vT: the recovery subtracts it, so no interface term.
#   `L_U_vol`  the linear form of the body force and of the thermal stress of the solved Th with BETA, in vu, no
#     interface term.
#   `bcs_T`  a list of dirichletbc holding OUTER_T's data on exactly outer_T: the served lines read which dofs it
#     holds, at which values.
#   `bcs_U`  a list of dirichletbc holding OUTER_U's data on exactly outer_U, read the same way.
#   `Th`  a Function on ST, the temperature solved from aT with L_T_vol and the interface role's term or conditions,
#     held by bcs_T.
#   `Uh`  a Function on SU, the displacement solved from au with L_U_vol and the interface role's term or
#     conditions, held by bcs_U.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when a value of the solved field is not finite, when on the Dirichlet role the solution misses the
# partner's values at an interface node no outer value holds by more than the floating-point zero, when an exported
# value or flux is not finite, when on the Neumann role the recovered interface load is zero in floating point at every
# interface node no outer value holds, while the import's own load there is not, when on the Dirichlet role the exported
# flux is the partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
aT = K * ufl.inner(ufl.grad(tT), ufl.grad(vT)) * ufl.dx
fT_h = fem.Function(ST)
fT_h.interpolate(lambda X: F_T(X[0], X[1]))
L_T_vol = fT_h * vT * ufl.dx


def eps(w):
    return ufl.sym(ufl.grad(w))


au = ufl.inner(2.0 * MU * eps(uu) + LAM * ufl.tr(eps(uu)) * ufl.Identity(2), eps(vu)) * ufl.dx
fU_h = fem.Function(SU)
fU_h.interpolate(lambda X: np.vstack(F_U(X[0], X[1])))
gT_out = fem.Function(ST)
gU_out = fem.Function(SU)
for _p, _g in OUTER_T.items():              # each held edge at its data
    if _g is not None:
        _n = outer_T[_on_held(xyT[outer_T], {_p: _g})]
        gT_out.x.array[_n] = _g(xyT[_n, 0], xyT[_n, 1])
for _p, _g in OUTER_U.items():
    if _g is not None:
        _n = outer_U[_on_held(xyU[outer_U], {_p: _g})]
        gU_out.x.array[2 * _n], gU_out.x.array[2 * _n + 1] = _g(xyU[_n, 0], xyU[_n, 1])
bcs_T = [fem.dirichletbc(gT_out, outer_T.astype(np.int32))]
bcs_U = [fem.dirichletbc(gU_out, outer_U.astype(np.int32))]
Th = LinearProblem(aT, L_T_vol + L_T_if, bcs=bcs_T + bcs_if_T, petsc_options_prefix="teT",
                   petsc_options={"ksp_type": "preonly", "pc_type": "lu"}).solve()
L_U_vol = ufl.inner(fU_h, vu) * ufl.dx + BETA * Th * ufl.div(vu) * ufl.dx
Uh = LinearProblem(au, L_U_vol + L_U_if, bcs=bcs_U + bcs_if_U, petsc_options_prefix="teU",
                   petsc_options={"ksp_type": "preonly", "pc_type": "lu"}).solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here for each field, after the hole that builds
#   its conditions and runs its solve, and before anything is recovered, exported or written: a dof a dirichletbc of
#   bcs_T + bcs_if_T (the temperature) or of bcs_U + bcs_if_U (the displacement) holds (its dof_indices()) is held, at
#   the value that condition sets there, and every other is free, at every node of ST and of SU (at degree 2 the edge
#   and cell nodes too). Held values are imposed values: a dof held on an outer edge carries that edge's data at its own
#   point, OUTER_T[edge](x, y) or OUTER_U[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
for _fld, _V, _bcl, _out, _un in (("temperature", ST, bcs_T + bcs_if_T, OUTER_T, ()),
                                  ("displacement", SU, bcs_U + bcs_if_U, OUTER_U, ("ux", "uy"))):
    _bs = _V.dofmap.index_map_bs
    _hv = np.full((_V.dofmap.index_map.size_local + _V.dofmap.index_map.num_ghosts) * _bs, np.nan)
    _hd = np.zeros(len(_hv), bool)
    for _bc in _bcl:
        _hd[np.asarray(_bc.dof_indices()[0], int)] = True
        _bc.set(_hv)                                 # the value the condition holds, at each of its dofs
    _why = held_boundary_reason(_V.tabulate_dof_coordinates(), _hd.reshape(-1, _bs) if _bs > 1 else _hd, _out,
                                ((X0, X1), (Y0, Y1)), TOL, _GAMMA, SIDE == "dirichlet",
                                values=_hv.reshape(-1, _bs) if _bs > 1 else _hv, cfg=_cfg_all, unknowns=_un)
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: the {_fld}: {_why}. A held dof is one a dirichletbc of the field's "
                         f"conditions holds: they must hold exactly the dofs of the edges the field's outer data hold"
                         + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                            ", and not the interface's" if COUPLED else "") + ". Nothing was exported or written.")
from openpaso_interface import refuse_non_finite
# served: a solved field that is not finite stops every side here, with one code too
refuse_non_finite([Th.x.array, Uh.x.array])

# ── DID THE INTERFACE DATA ENTER THE SOLVE? (served) ──────────────────────
if COUPLED and SIDE == "dirichlet" and len(iface_bc_T):
    _gap = float(np.abs(Th.x.array[iface_bc_T] - gT.x.array[iface_bc_T]).max())
    _gapU = float(max(np.abs(Uh.x.array[2 * iface_bc_U] - gU.x.array[2 * iface_bc_U]).max(),
                      np.abs(Uh.x.array[2 * iface_bc_U + 1] - gU.x.array[2 * iface_bc_U + 1]).max()))
    from openpaso_interface import REL_FLOOR
    # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
    # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
    # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
    # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
    # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
    # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
    _hold = REL_FLOOR
    if _gap > _hold * float(np.abs(gT.x.array).max()) or \
            _gapU > _hold * float(np.abs(gU.x.array).max()):
        raise SystemExit("the imposed interface trace is not in the solution: pass bcs_T + bcs_if_T "
                         "and bcs_U + bcs_if_U to the two solves (measured gaps "
                         f"{_gap:.3e} in T, {_gapU:.3e} in u, against {_hold:g} of the values, the "
                         "floating-point zero: held values are imposed values)." +
                             " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                             "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                             "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                             "tolerance.")

# ── CONSISTENT OUTWARD FLUX AND TRACTION (served) ─────────────────────────
# ONE FORMULA, BOTH SIDES, BOTH FIELDS: r = A u_h - b_vol on the interface rows
# (UNCONSTRAINED residual, no bcs applied, constrained rows NOT zeroed) is
# int_Gamma (flux . n_own) phi_i ds, and the export is the density Q whose
# functional is -r (M Q = -r, M the interface mass), in the sign convention above.
# An end row an outer value also holds carries that boundary's reaction too: it is
# dropped, its value the degree-k polynomial through the next k + 1 nodes
# (openpaso_density).
def _residual(a_form, L_vol, sol, V):
    A = _fp.assemble_matrix(fem.form(a_form))       # no bcs= on purpose
    A.assemble()
    b = _fp.assemble_vector(fem.form(L_vol))        # no lifting, no set_bc
    b.ghostUpdate()
    r = A.createVecLeft()
    A.mult(sol.x.petsc_vec, r)
    r.axpy(-1.0, b)
    return r.array.copy()


if COUPLED:                                        # the n = 1 case recovers no interface flux
    rT = _residual(aT, L_T_vol, Th, ST)
    rU = _residual(au, L_U_vol, Uh, SU)
    idxU = np.column_stack([2 * iface_U, 2 * iface_U + 1])   # blocked, (n_iface, 2)
    # outer_T / outer_U AS DOF NUMBERS: np.isin reads a Python set as ONE object and
    # matches nothing (measured: the corner values went out unreplaced).
    from openpaso_density import trace_density
    heldT = np.isin(iface_T, sorted(outer_T) if isinstance(outer_T, (set, frozenset)) else outer_T)
    heldU = np.isin(iface_U, sorted(outer_U) if isinstance(outer_U, (set, frozenset)) else outer_U)
    suspect = heldT | heldU
    Q = np.column_stack([trace_density(y_if, iface_cells, -rT[iface_T], heldT),
                         trace_density(y_if, iface_cells, -rU[idxU], heldU)])

    V = np.column_stack([Th.x.array[iface_T], Uh.x.array[2 * iface_U], Uh.x.array[2 * iface_U + 1]])
    print(f"[fenics {SIDE} thermoelastic] interface n={len(V)} "
          f"T=[{V[:,0].min():.6g},{V[:,0].max():.6g}] ux=[{V[:,1].min():.6g},{V[:,1].max():.6g}] "
          f"uy=[{V[:,2].min():.6g},{V[:,2].max():.6g}] q=[{Q[:,0].min():.6g},{Q[:,0].max():.6g}]")
print(f"\nNDOF = {ST.dofmap.index_map.size_global + 2 * SU.dofmap.index_map.size_global}")

# ── EXPORT SELF-CHECK ─ keep this block ───────────────────────────────────
if not COUPLED:
    print(NO_INTERFACE)                            # the n = 1 case: nothing is exported
else:
    if not (np.isfinite(V).all() and np.isfinite(Q).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; nothing was exported")
    _qin = np.asarray((imp or {}).get("normal_fluxes") or [], float)
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (|A||u| + |b|)_i, the
    # scale of a computed residual (Higham 2002, the componentwise bound for a computed residual; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (one measured cause: an interface measure covering no facet; a solve that read
    # the volume load while the form held the import's reaches it too). An import whose own load is zero
    # by that rule cannot be told from round-off, and nothing is said (measured: a flux of 1e-15).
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


    def _abs_scale(a_form, L_vol, sol):
        """|A||u| + |b_vol| at every row, A and b_vol as _residual assembles them: the scale of a computed residual."""
        import scipy.sparse as _sps
        A = _fp.assemble_matrix(fem.form(a_form))
        A.assemble()
        b = _fp.assemble_vector(fem.form(L_vol))
        b.ghostUpdate()
        ip, ix, av = A.getValuesCSR()
        S = _sps.csr_matrix((np.abs(np.asarray(av, float)), np.asarray(ix, int), np.asarray(ip, int)), shape=A.getSize())
        return S @ np.abs(np.asarray(sol.x.array, float)[:S.shape[1]]) + np.abs(np.asarray(b.array, float)[:S.shape[0]])


    if SIDE == "neumann" and _qin.size:
        # per physical field: the heat flux on the temperature rows, the traction on the displacement rows
        from openpaso_interface import REL_FLOOR
        _qa = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
        _fa = _cell_load(y_if, iface_cells, _qa)
        for _nm, _r, _sc, _ids, _held, _f in (
                ("flux", rT, _abs_scale(aT, L_T_vol, Th), iface_T, heldT, _fa[:, 0]),
                ("traction", rU, _abs_scale(au, L_U_vol, Uh), idxU, heldU, _fa[:, 1:3])):
            _chk_on = np.where(~np.asarray(_held, bool))[0]   # the interface nodes no outer value holds
            _chk_ids = np.asarray(_ids, int)[_chk_on]
            _chk_zr = REL_FLOOR * np.asarray(_sc, float)[_chk_ids]
            _chk_ri = np.abs(np.asarray(_r, float)[_chk_ids])
            _chk_fi = np.abs(np.asarray(_f, float)[_chk_on])
            if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
                _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
                raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface {_nm} is zero in floating point: r = A u "
                                 f"- b_vol is within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                                 f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), "
                                 f"while the imported {_nm} makes a load int g phi_i ds there of up to {_chk_y:.1e}, "
                                 f"above that zero: at those nodes A u equals the volume load b_vol. Do not couple on")
    if SIDE == "neumann" and _qin.size:
        # a Neumann side's recovery reproduces the load it applied, componentwise, as its L2 projection onto the trace
        # space: q_own + q_imported is the full system's residual on the interface rows (over the trace mass), zero up to
        # the solve's own accuracy. REPORTED, NOT JUDGED: no declared number bounds it (a direct solve's residual has no
        # a-priori bound, an iterative one's is the norm its solver_tol bounds, not this row's); the interface checks of
        # the coupled result judge a load that entered the form wrongly scaled or on the wrong facets.
        _qa = sample(imp, "normal_fluxes", Q_INIT, y_if, iface_cells)
        _int = ~suspect
        _said = [f"{float(np.abs(Q[_int, c] + _qa[_int, c]).max() / np.abs(_qa[_int, c]).max()):.1e}"
                 if np.abs(_qa[_int, c]).max() > 0 else "-" for c in range(3)]
        print(f"EXPORT SELF-CHECK NOTE: max|q_own + q_imported| / max|q_imported| per component (heat flux, t_x, t_y): "
              f"{', '.join(_said)} (reported, not judged)", file=sys.stderr)
    if SIDE == "dirichlet" and _qin.shape == Q.shape and Q.size and np.array_equal(Q, -_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's array negated, bit for bit")

# PER-LEVEL PERSISTENCE: this level's whole field (x, y, T, ux, uy at the nodes)
# and its interface trace, its own outward flux and its own traction (from an element of its own at each
# interface point), named by LEVEL, never overwritten by the next level (exports.json is). Build the
# task's per-level files from these.
# Interpolate THESE onto the probe points your task names. A file the next
# level overwrites cannot carry a mesh study.
# A DUMP DEFECT MUST NOT COST YOU THE SOLVE. exports.json is the driver's
# proof that this participant succeeded, and it is written after these files,
# so an exception here would throw away a coupling iteration that worked.
try:
    xyT_all = ST.tabulate_dof_coordinates()
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,T,ux,uy\n")
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        for _i, (_px, _py) in enumerate(xyT_all[:, :2]):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(Th.x.array[_i])},"
                     f"{_num(Uh.x.array[2 * _i])},{_num(Uh.x.array[2 * _i + 1])}\n")
    # THE LEVEL'S CELLS (the contract): each cell of ST, its nodes as rows of the field file in VTK order.
    from openpaso_interface import write_cells
    _cells = _vtk_cells(ST)
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own temperature and displacement, its own outward heat flux
    # q = -K grad T . n and its own traction t = sigma_tot(u, T) n (sigma_tot = sigma_el - BETA T I) at the interface
    # points (config.json "interface_points", else every node of its interface cells), each from an element of its
    # own mesh containing the point, with its own outward normal -- not what it exports or receives.
    # openpaso_interface is on the import path couple and couple_levels give a participant.
    if COUPLED:                                    # the n = 1 case has no interface file
        from openpaso_interface import OwnElements, conormal_flux, outward_normal, points_from_config, traction
        _mT = OwnElements(xyT_all[:, :2].tolist(), _cells, DEGREE)
        _p0, _p1 = (IFACE_X, Y0), (IFACE_X, Y1)
        _pts = points_from_config(_cfg, _p0, _p1, [(float(IFACE_X), float(_y)) for _y in y_if])
        _n = outward_normal(_mT, _p0, _p1)
        _Tv = [float(_v) for _v in Th.x.array]
        _Uv = [(float(Uh.x.array[2 * _i]), float(Uh.x.array[2 * _i + 1])) for _i in range(len(xyT_all))]
        with open(f"interface_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,T,ux,uy,q,tx,ty\n")
            for _p in _pts:
                _tv, _tg = _mT.value_and_gradient(_Tv, _p)
                _uv, _ug = _mT.value_and_gradient(_Uv, _p)
                _tr = traction(_ug, _n, LAM, MU, BETA, _tv[0])
                _f.write(",".join(_num(_v) for _v in (_p[0], _p[1], _tv[0], _uv[0], _uv[1],
                                                       conormal_flux(_tg, _n, K), _tr[0], _tr[1])) + "\n")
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
    print(f"[fenics_thermoelastic per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")
# exports.json LAST: the driver takes its existence as proof of success.
if COUPLED:                                        # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "thermoelastic",
        "degree": int(DEGREE),
        "n_points": int(len(iface_T)),
        "coordinates": [[float(IFACE_X), float(y)] for y in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,                   # line cells of a 2-D side
        "values": [[float(a_) for a_ in row] for row in V],
        "normal_fluxes": [[float(a_) for a_ in row] for row in Q],
    }), indent=2))
