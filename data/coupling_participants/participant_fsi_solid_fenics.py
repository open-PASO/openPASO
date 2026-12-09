"""FEniCSx (dolfinx) STRUCTURE participant for the openPASO `couple` driver — FSI.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

Physics: plane-strain linear elasticity on a rectangular wall clamped at both
ends.  The bottom edge is the FSI interface and carries the traction handed in
by the fluid participant as a NEUMANN load.  What is exported back is the
interface displacement.

SIGN CONVENTION — the imported traction is already the load ON THIS BODY
(t = sigma_f . n_s, with n_s the structure's outward normal on the interface).
It is applied DIRECTLY, with NO further sign change.  See the fluid
participant's docstring for the derivation.

This is the SAME physics as participant_fsi_solid_skfem.py in a different code.
Running the FSI pair once with each is the same-code / cross-code comparison:
the fluid is FEniCSx either way, so any difference in the converged interface
displacement is the structure discretisation, not the coupling.
"""
import dolfinx
import json
import os
import sys
from pathlib import Path

import numpy as np
# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO)

# Uses: no name of this file: these are the imports the solve needs.
# Leaves:
#   `ufl`  the ufl module.
#   `fem`  the dolfinx.fem module.
# The lines after it stop when config.json cannot be read, when config.json states a datum under a retired name or in a
# retired form, when config.json does not state, in its form, a datum this contract reads, when the wall config.json
# states does not start at x = 0, when config.json declares an interface that cannot be read, when config.json declares
# no interface, when the declared interface is not a whole horizontal edge of the wall, when the declared edge is not
# the wall's lower edge, when config.json's u_outer does not state the data of the wall's outer pieces in the problem
# file's form, or when u_outer does not clamp both ends at zero and leave the top natural.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
import ufl
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    wall, the material, the clamped ends) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key.
PARTNER    = "fluid"     # SETTING: the fluid participant's `name` in your couple(...) call
NXS, NYS   = 46, 3       # SETTING: this body's OWN mesh; need not match the fluid's
T_INIT     = 0.0         # SETTING: iteration-1 fallback interface traction (both comps)
FEEDBACK   = True        # SETTING: SET False ONLY to suppress the fluid->structure
                         # direction (freezes the load at T_INIT). A real FSI
                         # run keeps this True.
# ─────────────────────────────────────────────────────────────────────────
# config.json "receives": ["values"]: this side reads its partner's values
# config.json (and the OPENPASO_CONFIG_JSON a multi-level couple call hands in, which wins) declares the interface
try:
    _cfg = json.loads(Path("config.json").read_text() or "{}") if Path("config.json").is_file() else {}
    _cfg.update(**json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}"))
except (ValueError, TypeError, AttributeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON could not be read ({_cfg_exc!r}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is the
#    one reader: each datum under the problem file's key, in its form; a datum this contract needs that config.json does
#    not state stops it here, naming the key. It sets LX, Y0, HS (the wall [0, LX] x [Y0, Y0 + HS]: the box x0 = 0, x1,
#    y0, y1), E_MOD, NU (E and nu, or lam and mu converted) and, below the interface block, CLAMP_X (the x of the two
#    ends u_outer clamps).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, need=("box", "material", "u_outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(_X0, LX), (Y0, _Y1) = _D["box"]
HS = _Y1 - Y0
if _X0 != 0.0:
    raise SystemExit(f"PROBLEM DATA: config.json's wall starts at x0 = {_X0:g}; this contract's wall is [0, x1] x "
                     f"[y0, y1]. Nothing was solved")
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _lam, _mu = _D["lam"], _D["mu"]
    E_MOD, NU = _mu * (3.0 * _lam + 2.0 * _mu) / (_lam + _mu), _lam / (2.0 * (_lam + _mu))
print(_D["said"])
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" or "iface" names it, and openPASO's checks judge the same
#    declaration (openpaso_interface.interface_geometry, the one reader): this body's whole lower edge y = Y0 of
#    [0, LX] x [Y0, Y0 + HS] (box_edge). THIS BODY CARRIES ONLY ITS PARTNER'S TRACTION (no body force, its ends
#    clamped), so with no interface it has no load and its solution is zero: this contract has no n = 1 case, and a
#    config.json that declares no interface stops it before it solves.
from openpaso_interface import box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
if _GAMMA is None:
    raise SystemExit("INTERFACE: config.json declares no interface (\"interface\", \"interface_legs\" or \"iface\"). "
                     "This body carries only its partner's traction (no body force, its ends clamped): with no "
                     "interface it has no load and its solution is zero, so this contract has no n = 1 case. Nothing "
                     "was solved")
try:
    _ax, _y_if = box_edge(_GAMMA, ((0.0, LX), (Y0, Y0 + HS)), _cfg.get("print_digits"), axes=(1,))
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
if _y_if != Y0:
    raise SystemExit(f"INTERFACE: this body couples on its lower edge y = Y0 = {Y0}; config.json declares its edge "
                     f"y = {_y_if}. Nothing was solved")
# THE CLAMPED ENDS (served): config.json "u_outer" in the problem file's form over this body's outer edges (left,
# right, top; the lower edge is the interface): this contract clamps its two ends, u = [0, 0] on x = 0 and x = LX
# (CLAMP_X), and leaves its top traction free; outer data that say otherwise are another problem and stop it.
from openpaso_interface import box_pieces, outer_data
_PIECES, _ON_GAMMA = box_pieces(((0.0, LX), (Y0, Y0 + HS)), _GAMMA, _cfg.get("print_digits"))
try:
    _OUTER = outer_data(_cfg.get("u_outer"), _PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
if (sorted(_p for _p, _g in _OUTER.items() if _g is not None) != ["left", "right"]
        or any(getattr(_OUTER[_p], "constant", None) != (0.0, 0.0) for _p in ("left", "right"))):
    raise SystemExit(f"OUTER DATA: this body clamps its two ends (u_outer [0, 0] on left and right) and leaves its top "
                     f"traction free (null): config.json \"u_outer\" = {_cfg.get('u_outer')!r} states another problem. "
                     f"Nothing was solved")
CLAMP_X = (0.0, LX)
from openpaso_interface import coord_tol   # two points are one at the coordinate identity (no print digits are
TOL = coord_tol(None, max(LX, HS), [(0.0, Y0), (LX, Y0 + HS)])   # read: the round-off of its own coordinates)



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


def import_traction(imp, fallback, xs, cells, degree, ncomp=2):
    """The traction this body carries at its interface nodes `xs` (positions
    along the interface, x): the L2 projection of the fluid's own traction
    field (its "degree" on the cells its export declares, imports.json "cells")
    onto this body's degree-`degree` trace space on its own interface cells
    `cells` (index lists into xs, VTK line order [end0, end1(, mid)]), the
    integrals exact on the common refinement of the two sides' cells (natural
    data: openpaso_interface.apply_trace).  The driver does no interpolation:
    non-matching interface meshes are handled here."""
    xs = np.asarray(xs, float)
    if not imp or not imp.get("coordinates"):
        return np.full((len(xs), ncomp), float(fallback))
    xp = np.asarray(imp["coordinates"], float)[:, 0]
    vals = np.asarray(imp["values"], float).reshape(len(xp), -1)
    m = min(ncomp, vals.shape[1])
    from openpaso_interface import apply_trace     # served: functional data projected onto this body's own cells
    out = np.zeros((len(xs), ncomp))
    out[:, :m] = np.asarray(apply_trace(xs.tolist(), xp.tolist(), vals[:, :m].tolist(), degree, imp["degree"], False,
                                        cells, imp["cells"]), float).reshape(len(xs), m)
    return out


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


def main():
    # Uses: the body 0..LX by Y0..Y0 + HS, NXS, NYS, E_MOD, NU and TOL.
    # Leaves:
    #   `msh`  a Mesh of this body with NXS by NYS triangles.
    #   `gdim`  the geometric dimension of msh, an int.
    #   `V`  a FunctionSpace, the two-component Lagrange space on msh: the displacement's, the test space of the load
    #     the served lines build (they read its degree from it).
    #   `v`  the test function of V: the served lines build the load with it.
    #   `ds`  a Measure on msh with its facet tags, the interface facets (y at Y0) tagged 4: the served lines integrate
    #     the fluid's traction over tag 4.
    # The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    comm = MPI.COMM_SELF
    msh = dmesh.create_rectangle(
        comm, [np.array([0.0, Y0]), np.array([LX, Y0 + HS])], [NXS, NYS],
        dmesh.CellType.triangle)
    gdim = msh.geometry.dim

    lam = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))       # plane strain
    mu = E_MOD / (2.0 * (1.0 + NU))

    V = fem.functionspace(msh, ("Lagrange", 2, (gdim,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    def eps(w):
        return ufl.sym(ufl.grad(w))

    def sig(w):
        return 2.0 * mu * eps(w) + lam * ufl.tr(eps(w)) * ufl.Identity(gdim)

    fdim = msh.topology.dim - 1
    iface = dmesh.locate_entities_boundary(msh, fdim, lambda x: np.abs(x[1] - Y0) <= TOL)
    ft = dmesh.meshtags(msh, fdim, np.sort(iface),
                        np.full(len(iface), 4, dtype=np.int32))
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # THIS BODY'S OWN TRACE on the interface: the nodes of V (its displacement space, the test space of
    # the load below) on the facets ds(4) measures, along x, and the interface cells: each facet, its
    # nodes as positions in inode in VTK line order [end0, end1(, mid)]. The traction it carries is the
    # projection of the fluid's field onto that trace (import_traction), written into t_fn, a field of V,
    # so the load below is the fluid's own field integrated against this body's own test functions.
    # exports.json declares the same nodes and cells.
    imp = read_imports() if FEEDBACK else None
    t_fn = fem.Function(V)
    deg = int(V.element.basix_element.degree)
    iface_facets = ds.subdomain_data().find(4)
    xd = V.tabulate_dof_coordinates()[:, :gdim]
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    inode = np.unique(fem.locate_dofs_topological(V, msh.topology.dim - 1, iface_facets))
    inode = inode[np.argsort(xd[inode, 0])]
    x_if = xd[inode, 0]
    iface_cells = _facet_cells(V, iface_facets, {int(_d): _i for _i, _d in enumerate(inode)})
    t_if = import_traction(imp, T_INIT, x_if, iface_cells, deg, gdim)
    t_fn.x.array.reshape(-1, gdim)[inode] = t_if

    # Uses: V and v, E_MOD and NU.
    # Leaves: no name the served lines read: the bilinear form of plane-strain elasticity hole 4 solves with.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    a = ufl.inner(sig(u), eps(v)) * ufl.dx
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    L = ufl.inner(t_fn, v) * ds(4)

    # Uses: L (the fluid's traction on tag 4), hole 3's bilinear form, V, CLAMP_X and TOL.
    # Leaves:
    #   `bcs`  a list of dirichletbc holding the two clamped ends (CLAMP_X) at the outer data: the served lines read
    #     which dofs it holds, at which values.
    #   `d`  a Function on V, the displacement solved against L, held by bcs.
    # The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
    # outer data there, when an exported displacement or traction is not finite, when the exported displacement is
    # exactly zero at every interface node while the imported traction is not, or when the export's coordinates are
    # empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    clamp_facets = dmesh.locate_entities_boundary(
        msh, fdim, lambda x: (np.abs(x[0] - CLAMP_X[0]) <= TOL) | (np.abs(x[0] - CLAMP_X[1]) <= TOL))
    zero = fem.Function(V)
    bcs = [fem.dirichletbc(zero, fem.locate_dofs_topological(V, fdim, clamp_facets))]

    d = fem.Function(V, name="displacement")
    LinearProblem(a, L, bcs=bcs, u=d, petsc_options_prefix="solid_",
                  petsc_options={"ksp_type": "preonly", "pc_type": "lu",
                                 "pc_factor_mat_solver_type": "mumps"}).solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. The rule judges
    #   discretisations that impose their essential data on dofs. This body carries its partner's traction on its lower
    #   edge (the Neumann role there): its nodes are free between the interface's ends, and its two clamped ends are
    #   held, the interface's ends on them included. Read here, after the hole that builds the conditions and solves,
    #   and before anything is exported: a dof a dirichletbc of bcs holds (its dof_indices()) is held, at the value that
    #   condition sets there, and every other is free, both dofs of every node of V. Held values are imposed values: a
    #   dof held on a clamped end carries the outer data there, to the floating-point zero.
    from openpaso_interface import held_boundary_reason
    _hv = np.full((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts) * V.dofmap.index_map_bs, np.nan)
    _hd = np.zeros(len(_hv), bool)
    for _bc in bcs:
        _hd[np.asarray(_bc.dof_indices()[0], int)] = True
        _bc.set(_hv)                                 # the value the condition holds, at each of its dofs
    _why = held_boundary_reason(V.tabulate_dof_coordinates(), _hd.reshape(-1, gdim), _OUTER, ((0.0, LX), (Y0, Y0 + HS)),
                                TOL, _GAMMA, False, values=_hv.reshape(-1, gdim), unknowns=("ux", "uy"))
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a dirichletbc of bcs holds: bcs must hold exactly "
                         f"the dofs of the two clamped ends. Nothing was exported.")

    # ── THE EXPORT: this body's own displacement and the traction it carries, at the nodes of its
    #    own trace (inode, the cells above, degree deg): its own field, not an interpolant of it ──
    disp = d.x.array.reshape(-1, gdim)[inode]
    t_applied = t_if
    ref_coords = np.column_stack([x_if, np.full_like(x_if, Y0)])

    one = fem.Constant(msh, 1.0)
    fx = fem.assemble_scalar(fem.form(t_fn[0] * one * ds(4)))
    fy = fem.assemble_scalar(fem.form(t_fn[1] * one * ds(4)))

    # ── EXPORT SELF-CHECK ─ keep this block. TWO of the three checks, and the
    #    third DELIBERATELY LEFT OUT: in FSI the two sides' tractions are
    #    anti-parallel BY CONVENTION and must sum to zero, so the scalar
    #    contracts' "exported flux is the partner's array negated" check would
    #    fault a correct export here.
    _chk_d = np.asarray(disp, float).ravel()
    _chk_t = np.asarray(t_applied, float).ravel()
    if not (np.isfinite(_chk_d).all() and np.isfinite(_chk_t).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface displacement "
                         "or traction; the solve did not produce a usable "
                         "field, so nothing was exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_tin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # A displacement is not a traction: it is judged as what a solve of zero data returns, exactly 0.0 at every
    # interface node, against an imported traction that is not zero (the Dirichlet zero-traction stop's rule).
    if _chk_tin.size and np.any(_chk_tin) and not np.any(_chk_d):
        raise SystemExit("EXPORT SELF-CHECK: the structure returns a displacement of exactly 0.0 at every "
                         "interface node against a nonzero imported traction. Do not couple on")

    out = {
        "field_name": "interface_displacement",
        "n_points": int(len(x_if)),
        "coordinates": ref_coords.tolist(),
        "cells": iface_cells,        # the interface cells: node index lists into `coordinates`, VTK order
        "degree": deg,               # the degree of V: this body's own trace
        "cell_dim": 1,               # line cells of a 2-D side
        "values": disp.tolist(),
        # w.r.t. THIS body's own outward normal n_s, so this and the fluid's
        # normal_fluxes (w.r.t. n_f = -n_s) must SUM to zero.
        "normal_fluxes": t_applied.tolist(),
        "meta": {
            "net_force_received": [float(fx), float(fy)],
            "feedback": bool(FEEDBACK),
            "max_abs_disp": [float(np.max(np.abs(disp[:, 0]))),
                             float(np.max(np.abs(disp[:, 1])))],
            "n_dofs": int(V.dofmap.index_map.size_global * gdim),
        },
    }
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface(out), indent=2))
    print(f"[solid-fenics] recv_force=({fx:.6e},{fy:.6e}) "
          f"max|dy|={np.max(np.abs(disp[:, 1])):.6e}", flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
