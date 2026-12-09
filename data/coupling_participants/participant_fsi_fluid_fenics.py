"""FEniCSx (dolfinx) FLUID participant for the openPASO `couple` driver — FSI.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

Physics: incompressible Navier-Stokes (Taylor-Hood P2/P1) on a rectangular
channel whose ONE moving boundary is the FSI interface.  The interface
displacement handed in by the structure participant is extended into the fluid
domain by a harmonic (Laplace) ALE lift and the mesh is moved by it before the
flow is solved.  What is exported back is the traction the fluid exerts ON THE
STRUCTURE.

SIGN CONVENTION — the single most common FSI wiring error, so it is written
down here and nowhere else is allowed to re-derive it:

    exported traction  t = sigma_f . n_s        with n_s = -n_f

    n_f  outward unit normal of the FLUID domain on the interface
    n_s  outward unit normal of the STRUCTURE on the same surface = -n_f

  Cauchy's t(n) = sigma.n is the traction exerted BY the material n points INTO,
  ON the material n points OUT OF.  So sigma_f . n_f is what the STRUCTURE does
  to the FLUID; the load on the structure is its negative.  Check: static fluid
  at pressure p>0 under a wall gives sigma_f = -p I, n_f = +e_y, and the export
  t = -sigma_f . n_f = +p e_y  — the fluid pushes the wall AWAY from itself.

  The structure participant applies the imported t DIRECTLY as a Neumann load
  (no further sign change).  Flipping this sign is a physics mutation: it turns
  a bulging wall into a collapsing one.

The traction is not evaluated pointwise (sigma.n of a Taylor-Hood solution is
discontinuous and inaccurate at nodes).  It is the VARIATIONALLY CONSISTENT
traction: the L2(Gamma) projection of sigma.n onto the interface trace of the
continuous P1 vector space, i.e. the consistent nodal forces divided through by
the interface mass matrix.  That is the field whose integral over Gamma is the
exact discrete interface force, which is what the equilibrium check needs.

Interface parametrisation is LAGRANGIAN: exported/imported coordinates are the
REFERENCE (undeformed) positions of the interface nodes, on both sides.  The
interface is a material surface, so this is the stable parametrisation; using
deformed coordinates makes the exchange chase its own tail.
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
#   `dmesh`  the dolfinx.mesh module: the served lines find the mesh's boundary facets with it.
#   `PETSc`  the PETSc module of petsc4py.
# The lines after it stop when config.json's level, nx or ny cannot be read, when config.json states a datum under a
# retired name or in a retired form, when config.json does not state, in its form, a datum this contract reads, when the
# channel config.json states does not start at x = 0, y = 0, when config.json declares an interface that cannot be read,
# or when the declared interface is not the channel's whole top or bottom edge.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
import ufl
import basix.ufl
from dolfinx import fem, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem, NonlinearProblem
from mpi4py import MPI
from petsc4py import PETSc
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    channel, the viscosity, the density, the inflow) come from config.json alone, read by the served block THE
#    PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER    = "solid"     # SETTING: the structure participant's `name` in your couple(...) call
NX, NY     = 46, 6       # SETTING: fluid mesh; config.json's nx, ny set it per level (below)
DT         = 0.0         # SETTING: 0.0 -> STEADY. >0 -> ONE backward-Euler step from rest:
                         # the unsteady term rho_f/dt * (u - 0) enters, and the
                         # interface is a MOVING wall with u = d/dt rather than a
                         # stationary one. This is the setting in which the
                         # added-mass instability of partitioned FSI exists at all;
                         # a steady coupling has no added mass.
D_INIT     = 0.0         # SETTING: iteration-1 fallback interface displacement (both comps)
MOVE_MESH  = True        # SETTING: False ONLY to suppress the structure->fluid direction
                         # (the one-way control). A real FSI run keeps this True.
# ─────────────────────────────────────────────────────────────────────────
# config.json "receives": ["values"]: this side reads its partner's values


# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": ..} next to this
#    script, and the keys a multi-level couple call hands in OPENPASO_CONFIG_JSON (they win), set
#    NX, NY and name the level; the per-level dumps below carry that level, so the coarse levels
#    survive the fine ones. A config that cannot be read stops the run: a level run on the edit
#    block's mesh would hand in the wrong level.
LEVEL = 1
try:
    _cfg = json.loads(Path("config.json").read_text() or "{}") if Path("config.json").is_file() else {}
    _cfg.update(**json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}"))
    LEVEL = int(_cfg.get("level", LEVEL))
    NX, NY = int(_cfg.get("nx", NX)), int(_cfg.get("ny", NY))
except (ValueError, TypeError, AttributeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON: the level and the mesh keys nx, ny could "
                     f"not be read ({_cfg_exc!r}); fix them, nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is the
#    one reader: each datum under its key, in its form; a datum this contract needs that config.json does not state
#    stops it here, naming the key. It sets LX, HY (the channel [0, LX] x [0, HY]: the box x0 = 0, x1, y0 = 0, y1), MU
#    ("viscosity", the dynamic viscosity of -p I + MU (grad u + grad u^T)), RHO_F ("density", the fluid's) and U_MEAN
#    ("u_mean", the mean speed of the parabolic inflow 6 U_MEAN y (HY - y) / HY^2 on x = 0).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, numbers=("viscosity", "density", "u_mean"),
                      need=("box", "viscosity", "density", "u_mean"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(_X0, LX), (_Y0, HY) = _D["box"]
if (_X0, _Y0) != (0.0, 0.0):
    raise SystemExit(f"PROBLEM DATA: config.json's channel starts at x0 = {_X0:g}, y0 = {_Y0:g}; this contract's "
                     f"channel is [0, x1] x [0, y1]. Nothing was solved")
MU, RHO_F, U_MEAN = _D["viscosity"], _D["density"], _D["u_mean"]
print(_D["said"])
# THE OUTER CONDITIONS OF THIS SIDE ARE YOUR SOLVE'S AND ARE NOT COMPARED WITH DATA: config.json states no outer data
#   for this side's field in the problem file's form (a piece held in every component, or natural), so no served line
#   judges which nodes the solve holds on its outer boundary. The flow's conditions on its outer boundary are the
#   solve region's; config.json states the inflow's mean speed (u_mean) alone.

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" or "iface" (a face of the box config.json states) names it,
#    and openPASO's checks judge the same declaration (openpaso_interface.interface_geometry, the one reader). This
#    contract couples on the channel's whole top or bottom edge, y = HY or y = 0 (box_edge on [0, LX] x [0, HY]).
#    NO DECLARATION IS THE n = 1 CASE: a single-code flow run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_SIDE = IFACE_Y = NF_SIGN = None            # the interface edge, its y and the fluid's normal sign: coupled only
if COUPLED:
    try:
        _ax, IFACE_Y = box_edge(_GAMMA, ((0.0, LX), (0.0, HY)), _cfg.get("print_digits"), axes=(1,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_SIDE = "top" if IFACE_Y == HY else "bottom"
    NF_SIGN = 1.0 if IFACE_SIDE == "top" else -1.0   # outward normal of the FLUID on the interface, as a sign on e_y
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), max(LX, HY), [(0.0, 0.0), (LX, HY)])   # config.json declares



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
        return _partner_block(json.loads(p.read_text()))
    except json.JSONDecodeError:
        return None


def sample_vec(imp, x_targets, fallback, ncomp=2):
    """Map the partner's samples onto THIS participant's interface points.

    The driver does no interpolation — non-matching interface meshes are handled
    here, component by component, by 1-D interpolation along the interface
    parameter (the x coordinate): the partner's own field on its exports.json
    "cells" and "degree", evaluated at each point (imposed data: no cells of this
    side are read). A point beyond the partner's cells is refused, not
    extrapolated.
    """
    if not imp or not imp.get("coordinates"):
        return np.full((len(x_targets), ncomp), float(fallback))
    xs = np.asarray(imp["coordinates"], float)[:, 0]
    vals = np.asarray(imp["values"], float).reshape(len(xs), -1)
    out = np.zeros((len(x_targets), ncomp))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    m = min(ncomp, vals.shape[1])
    out[:, :m] = np.asarray(apply_trace(x_targets, xs, vals[:, :m], 1, imp["degree"], True, None, imp["cells"]),
                            float).reshape(len(x_targets), -1)
    return out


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


# Uses: np.
# Leaves: no name the served lines read.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def _signed_areas(msh) -> np.ndarray:
    """Twice the signed area of every (P1, triangular) cell, from the geometry
    as it stands. Sign is per-cell and arbitrary — dolfinx does not orient all
    cells the same way — so it is only ever compared with the SAME cell's value
    on the undeformed mesh."""
    cells = np.asarray(msh.geometry.dofmap).reshape(-1, 3)
    px = msh.geometry.x[:, :2]
    v0 = px[cells[:, 1]] - px[cells[:, 0]]
    v1 = px[cells[:, 2]] - px[cells[:, 0]]
    return v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end




def main():
    # Uses: the channel 0..LX by 0..HY, NX, NY and TOL.
    # Leaves:
    #   `msh`  a Mesh of the channel with NX by NY triangles: hole 4 moves it before the flow is solved on it.
    #   `gdim`  the geometric dimension of msh, an int.
    #   `dofc`  the dof coordinates of the continuous P1 VECTOR space that tt and vv belong to (its tabulated
    #     coordinates, the first gdim columns), taken BEFORE the mesh moves: one row per mesh node, in that space's
    #     dof order. The served lines pick the interface rows out of it and index the projected traction, one row per
    #     node of that space, with them. Not W's: a mixed space cannot tabulate.
    # The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    comm = MPI.COMM_SELF
    msh = dmesh.create_rectangle(
        comm, [np.array([0.0, 0.0]), np.array([LX, HY])], [NX, NY],
        dmesh.CellType.triangle)
    gdim = msh.geometry.dim

    # ── P1 vector space used for BOTH the ALE lift and the traction projection.
    #    Its dof ordering must coincide with the geometry node ordering for the
    #    in-place mesh move below; assert it rather than trust it.
    V1 = fem.functionspace(msh, ("Lagrange", 1, (gdim,)))
    dofc = V1.tabulate_dof_coordinates()[:, :gdim]
    if dofc.shape[0] != msh.geometry.x.shape[0] or not np.all(
            np.abs(dofc - msh.geometry.x[:, :gdim]) <= TOL):
        raise RuntimeError(
            "P1 dof ordering does not match the geometry node ordering; the "
            "in-place mesh move would scramble the mesh")
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # REFERENCE interface node coordinates (Lagrangian parametrisation); the n = 1 case has none
    iface_nodes = np.where(np.abs(dofc[:, 1] - IFACE_Y) <= TOL)[0] if COUPLED else np.zeros(0, int)
    x_iface = dofc[iface_nodes, 0]
    order = np.argsort(x_iface)
    iface_nodes = iface_nodes[order]
    x_iface = x_iface[order]
    ref_coords = np.column_stack([x_iface, np.full_like(x_iface, IFACE_Y)])

    # ── imported interface displacement ────────────────────────────────────
    imp = read_imports() if COUPLED else None         # the n = 1 case reads no imports
    d_iface = sample_vec(imp, x_iface, D_INIT, ncomp=2) if COUPLED else np.zeros((0, 2))

    # Uses: msh, gdim and dofc from hole 3, iface_nodes and d_iface (the imported displacement at them), MOVE_MESH,
    #   MU, RHO_F, U_MEAN, DT, LX, HY, IFACE_Y, TOL and COUPLED.
    # Leaves:
    #   `msh`  moved by d_ale before the flow is solved on it.
    #   `d_ale`  a Function of the P1 VECTOR space of dofc, the ALE displacement msh was moved by (zero where the mesh
    #     did not move): the served lines export its interface rows as the displacement imposed.
    #   `W`  the function space the flow is solved on, velocity and pressure together, the velocity its first part:
    #     its dof count is printed as NDOF, and the per-level dump writes the field at the nodes and cells of its
    #     velocity part.
    #   `w`  a Function of W, the solved flow, velocity and pressure together: the served lines take the stated
    #     equation's residual at it.
    #   `ds`  a Measure, the boundary measure of msh with its facet tags, the interface facets tagged 4 and the inlet
    #     facets tagged 1.
    #   `n`  a FacetNormal of msh, the fluid's outward unit normal.
    #   `nit`  the Newton iteration count of the flow solve, an int.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # ── facet tags: 1 inflow, 2 outflow, 3 fixed wall, 4 FSI interface ─────
    def _inflow(x):
        return np.abs(x[0]) <= TOL

    def _outflow(x):
        return np.abs(x[0] - LX) <= TOL

    def _iface(x):                                    # the n = 1 case has no interface
        return np.abs(x[1] - IFACE_Y) <= TOL if COUPLED else np.zeros(x.shape[1], bool)

    def _wall(x):                                     # the other horizontal boundary; with one code, both
        return (np.abs(x[1] - (HY - IFACE_Y)) <= TOL if COUPLED else
                (np.abs(x[1]) <= TOL) | (np.abs(x[1] - HY) <= TOL))

    fdim = msh.topology.dim - 1
    marks, facets = [], []
    for tag, fn in ((1, _inflow), (2, _outflow), (3, _wall), (4, _iface)):
        f = dmesh.locate_entities_boundary(msh, fdim, fn)
        facets.append(f)
        marks.append(np.full(len(f), tag, dtype=np.int32))
    facets = np.concatenate(facets)
    marks = np.concatenate(marks)
    srt = np.argsort(facets)
    ft = dmesh.meshtags(msh, fdim, facets[srt], marks[srt])

    # ── ALE lift: harmonic extension of the interface displacement ─────────
    area0 = _signed_areas(msh)          # undeformed reference for the guard
    d_ale = fem.Function(V1, name="ale_displacement")
    if MOVE_MESH and np.any(np.abs(d_iface) > 0):
        u_, v_ = ufl.TrialFunction(V1), ufl.TestFunction(V1)
        # JACOBIAN STIFFENING: weight the extension by 1/|cell| raised to
        # ALE_STIFF, so SMALL cells are stiff and take less of the deformation
        # than large ones. That is what keeps a graded mesh from inverting near
        # the interface first, where the cells are smallest and the motion is
        # largest. ALE_STIFF = 0 is the plain harmonic extension.
        #
        # On a UNIFORM mesh every cell has the same volume, so the weight is a
        # single constant multiplying a bilinear form whose right-hand side is
        # zero — it cannot change the answer there, by construction. This knob
        # earns its place only on a graded mesh, and it is written this way
        # rather than as a bare `ALE_STIFF *` factor because a bare factor is a
        # NO-OP EVERYWHERE and would have read as a stiffening that was never
        # applied.
        ALE_STIFF = 1.0          # Jacobian stiffening exponent; 0.0 = plain harmonic
        a = ((1.0 / ufl.CellVolume(msh)) ** ALE_STIFF
             * ufl.inner(ufl.grad(u_), ufl.grad(v_)) * ufl.dx)
        L = ufl.inner(fem.Constant(msh, np.zeros(gdim)), v_) * ufl.dx
        g_iface = fem.Function(V1)
        g_iface.x.array.reshape(-1, gdim)[iface_nodes] = d_iface
        zero = fem.Function(V1)
        bcs = [fem.dirichletbc(g_iface, fem.locate_dofs_topological(
                   V1, fdim, ft.find(4))),
               fem.dirichletbc(zero, fem.locate_dofs_topological(
                   V1, fdim, np.concatenate([ft.find(1), ft.find(2), ft.find(3)])))]
        pr = LinearProblem(a, L, bcs=bcs, u=d_ale,
                           petsc_options_prefix="ale_",
                           petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
        pr.solve()
        msh.geometry.x[:, :gdim] += d_ale.x.array.reshape(-1, gdim)

        # ── REFUSE AN INVERTED MESH. A partitioned FSI that is diverging hands
        # over a displacement larger than the domain within a few iterations;
        # the ALE lift then folds cells over and the flow solve that follows is
        # on a mesh with negative volumes. What that produced before this guard
        # was not an error but a HANG: the Newton solve on a folded mesh neither
        # converges nor fails, the participant sits inside its timeout, and the
        # coupling looks like a slow run rather than a divergence. Exiting here
        # turns it into the finding it is.
        moved = _signed_areas(msh)
        # Each cell against ITS OWN undeformed area, not against a global sign:
        # dolfinx does not give every triangle the same node orientation, so
        # half the cells have negative signed area on a perfectly good mesh.
        # A guard that compares against the median sign reports exactly half the cells as inverted on an undeformed mesh — and a guard that fires on every correct run is worse than none.
        bad = int(np.sum(moved * area0 <= 0.0))
        shrunk = float(np.min(np.abs(moved) / np.maximum(np.abs(area0), 1e-300)))
        if bad or shrunk < 1e-6:
            raise RuntimeError(
                f"ALE mesh INVERTED or DEGENERATE: {bad} of {len(moved)} cells "
                f"changed orientation and the smallest cell retained "
                f"{shrunk:.2e} of its undeformed area, after applying an "
                f"interface displacement of max |d| = "
                f"{np.max(np.abs(d_iface)):.3e} against a domain height of "
                f"{HY:.3e}. The coupling iteration is DIVERGING (added mass, "
                f"too large a theta, or a sign error) — it is not converging "
                f"slowly.")

    # ── Navier-Stokes, Taylor-Hood P2/P1, monolithic Newton ────────────────
    Ve = basix.ufl.element("Lagrange", msh.basix_cell(), 2, shape=(gdim,))
    Qe = basix.ufl.element("Lagrange", msh.basix_cell(), 1)
    W = fem.functionspace(msh, basix.ufl.mixed_element([Ve, Qe]))
    w = fem.Function(W)
    u, p = ufl.split(w)
    v, q = ufl.TestFunctions(W)

    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    n = ufl.FacetNormal(msh)

    F = (RHO_F * ufl.inner(ufl.dot(ufl.grad(u), u), v) * ufl.dx
         + MU * ufl.inner(ufl.grad(u) + ufl.grad(u).T, ufl.grad(v)) * ufl.dx
         - ufl.inner(p, ufl.div(v)) * ufl.dx
         + ufl.inner(ufl.div(u), q) * ufl.dx)
    if DT > 0.0:
        # backward Euler, ONE step from rest: (u - u_old)/dt with u_old = 0
        F += (RHO_F / DT) * ufl.inner(u, v) * ufl.dx

    W0 = W.sub(0)
    Vsub, _ = W0.collapse()

    def _parabolic(x):
        vals = np.zeros((gdim, x.shape[1]))
        vals[0] = 6.0 * U_MEAN * x[1] * (HY - x[1]) / HY**2
        return vals

    u_in = fem.Function(Vsub)
    u_in.interpolate(_parabolic)
    u_zero = fem.Function(Vsub)
    # THE INTERFACE VELOCITY. Steady: the interface is a stationary no-slip wall
    # in its DEFORMED position, so u = 0 there and the mesh carries the whole
    # coupling. Transient: the wall is MOVING, u = d/dt, and the kinematic
    # condition is what makes the fluid feel the structure's inertia — this term
    # is the added mass.
    if DT > 0.0:
        u_iface = fem.Function(Vsub)
        u_iface.interpolate(d_ale)
        u_iface.x.array[:] /= DT
    else:
        u_iface = u_zero
    bcs = [
        fem.dirichletbc(u_in, fem.locate_dofs_topological(
            (W0, Vsub), fdim, ft.find(1)), W0),
        fem.dirichletbc(u_zero, fem.locate_dofs_topological(
            (W0, Vsub), fdim, ft.find(3)), W0),
        fem.dirichletbc(u_iface, fem.locate_dofs_topological(
            (W0, Vsub), fdim, ft.find(4)), W0),
    ]

    problem = NonlinearProblem(
        F, w, bcs=bcs, petsc_options_prefix="ns_",
        petsc_options={"snes_type": "newtonls", "snes_rtol": 1e-11,
                       "snes_atol": 1e-12, "snes_max_it": 40,
                       "ksp_type": "preonly", "pc_type": "lu",
                       "pc_factor_mat_solver_type": "mumps",
                       "snes_error_if_not_converged": True,
                       "ksp_error_if_not_converged": True})
    problem.solve()
    reason = problem.solver.getConvergedReason()
    nit = problem.solver.getIterationNumber()
    if reason <= 0:
        raise RuntimeError(f"fluid Newton did not converge (reason={reason}, "
                           f"{nit} iterations)")
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # ── variationally consistent traction on the interface ─────────────────
    #   t = sigma_f . n_s = -sigma_f . n_f    (see the module docstring)
    # Uses: w and W from hole 4, MU, gdim and the P1 VECTOR space of dofc.
    # Leaves:
    #   `uh`  the solved velocity, a Function (the solution's velocity sub-function) or a UFL expression of it,
    #     written at the nodes of its own space (W's velocity part) by the per-level dump.
    #   `ph`  the solved pressure, a Function (the solution's pressure sub-function) or a UFL expression of it: the
    #     served lines integrate it over the inlet facets and write it at the velocity's nodes.
    #   `sigma`  the fluid's Cauchy stress of the solved flow, a gdim by gdim UFL expression: the served lines project
    #     its traction on the interface facets.
    #   `tt`  the trial function of that same P1 VECTOR space.
    #   `vv`  the test function of that same P1 VECTOR space.
    # The lines after it stop when a value of the solved field is not finite, when an exported traction or imposed
    # displacement is not finite, when the exported traction is exactly zero at every interface point, when the backward
    # error of the stated flow equation off every boundary is above the solver_tol config.json declares with its test,
    # or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    uh, ph = w.sub(0), w.sub(1)
    sigma = -ph * ufl.Identity(gdim) + MU * (ufl.grad(uh) + ufl.grad(uh).T)
    tt, vv = ufl.TrialFunction(V1), ufl.TestFunction(V1)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    from openpaso_interface import refuse_non_finite
    refuse_non_finite(w.x.array)   # served: a solved field that is not finite stops every side here, with one code too
    if COUPLED:                                      # the n = 1 case recovers no interface traction
        a_m = ufl.inner(tt, vv) * ds(4)
        L_t = ufl.inner(-ufl.dot(sigma, n), vv) * ds(4)

        from dolfinx.fem.petsc import assemble_matrix, assemble_vector
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        A = assemble_matrix(fem.form(a_m))
        A.assemble()
        ai, aj, av = A.getValuesCSR()
        M = sp.csr_matrix((av, aj, ai), shape=A.getSize())
        b = assemble_vector(fem.form(L_t))
        b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
        bvec = b.array.copy()
        # the mass matrix is singular off the interface: put 1 on those diagonals (a row off ds(4) holds no entry at all:
        # exactly zero by construction, so it is tested as zero; was |M_ii| < 1e-14, a number of its own)
        diag = M.diagonal().copy()
        dead = np.where(diag == 0.0)[0]
        Mfix = M.tolil()
        for i in dead:
            Mfix[i, i] = 1.0
        bvec[dead] = 0.0
        t_all = spla.spsolve(Mfix.tocsc(), bvec).reshape(-1, gdim)
        traction = t_all[iface_nodes]
        # THE INTERFACE CELLS: each facet ds(4) measures, its nodes as positions in iface_nodes in VTK
        # line order [end0, end1]; exports.json declares them.
        iface_cells = _facet_cells(tt.ufl_function_space(), ds.subdomain_data().find(4),
                                   {int(_d): _i for _i, _d in enumerate(iface_nodes)})

        # net interface force, for the equilibrium check on the other side
        fx = fem.assemble_scalar(fem.form(-ufl.dot(sigma, n)[0] * ds(4)))
        fy = fem.assemble_scalar(fem.form(-ufl.dot(sigma, n)[1] * ds(4)))

    # THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN, printed
    # PER LEVEL. It is how anyone checking the result tells a refined mesh from the same mesh run
    # three times. The LEADING NEWLINE is deliberate: a program that writes without
    # a trailing newline glues its text onto the front of the next line.
    try:
        print(f"\nNDOF = {int(W.dofmap.index_map.size_global * W.dofmap.index_map_bs)}")
    except Exception as _ndof_exc:
        print(f"[fsi-fluid] could not report NDOF: {_ndof_exc!r}. Your task's execution"
              f" log needs `NDOF = <integer>` on a line of its own, so print your"
              f" own degree-of-freedom count here.")

    # ── EXPORT SELF-CHECK ─ keep this block. TWO of the three checks, and the
    #    third DELIBERATELY LEFT OUT. A non-finite export is worthless, and so
    #    is a fluid that reports ~0 traction on a nonzero interface: the load
    #    path is not there, and it still couples and still converges. The
    #    "exported flux is the partner's array negated" check that the scalar
    #    contracts carry does NOT belong here: in FSI the two sides' tractions
    #    are anti-parallel BY CONVENTION and must sum to zero, so that check
    #    would fault a correct export.
    if not COUPLED:
        print(NO_INTERFACE)                          # the n = 1 case: nothing is exported
    else:
        _chk_t = np.asarray(traction, float).ravel()
        _chk_d = np.asarray(d_iface, float).ravel()
        if not (np.isfinite(_chk_t).all() and np.isfinite(_chk_d).all()):
            raise SystemExit("EXPORT SELF-CHECK: non-finite interface traction or "
                             "imposed displacement; the solve did not produce a "
                             "usable field, so nothing was exported")
        if _chk_t.size and np.abs(_chk_t).max() == 0.0:
            raise SystemExit("EXPORT SELF-CHECK: the exported traction is "
                             "identically zero on every interface point. A viscous "
                             "channel flow exerts a load on its wall; a zero here "
                             "means the stress was never evaluated on the interface "
                             "facets. Fix the recovery; do not couple on")

    # ── THE STATED EQUATION AT THE SOLVED FLOW (served) ─ keep this block. The equation is that of an
    #    incompressible Newtonian fluid of config.json's MU and RHO_F, stress -p I + MU (grad u + grad u^T)
    #    = -p I + 2 MU sym(grad u) (and the step's inertia RHO_F / DT u when DT > 0).
    #    (1) ITS RESIDUAL, the solver-test rule (SPEC 6.6): the stated momentum and continuity form F at the solved
    #    w, on the dofs off every boundary (no boundary condition acts there), its normwise backward error
    #    eta = ||F||_2 / (||J||_2 ||w||_2 + ||J w - F||_2), J = F'(w) (Rigal & Gaches 1967; Higham 2002, Thm 7.1, for
    #    the linear system J x = J w - F that w solves to the residual F), judged ONLY against a solver_tol config.json
    #    declares with the test it bounds ("solver_test": "relative_residual_2norm"); any other: reported, not judged.
    #    (2) TWO FINDINGS, PRINTED, NOT JUDGED: no declared stop test bounds them. sigma.n beside the pressure on the
    #    interface against MU (grad u + grad u^T).n, and the net force of the stated stress over the whole boundary
    #    less the momentum the flow carries out (and the step's inertia), as a share of the forces that make it up:
    #    it carries the discretisation error. MEASURED over agent-written fluid sides of coupled runs, each
    #    carrying half of the viscous part, MU sym(grad u), in sigma or in the momentum form, every coupling check
    #    passing them: a sigma with half the viscous part gives 0.5 (those that solved exported half the traction,
    #    x2.00 and x1.99 when corrected; a gradient-form stress -p I + MU grad u differs by MU (grad u)^T n, not by a
    #    factor); on the served flow at four meshes, with a moved interface, a time step and a hundred times smaller
    #    MU, a solved flow left at most 0.7 % of the forces, a momentum form with half the viscous term 24-34 %, and a
    #    solve that returned after 0 Newton iterations 62-99 %.
    try:                                   # MU as config.json states it, or a fem.Constant of it
        _mu = f"{float(np.asarray(getattr(MU, 'value', MU), dtype=float).reshape(-1)[0]):g}"
    except (TypeError, ValueError, IndexError):
        _mu = str(MU)
    import scipy.sparse as _sps
    from dolfinx.fem.petsc import assemble_matrix as _am, assemble_vector as _av
    _ws = fem.Function(W)
    _ws.x.array[:] = w.x.array
    (_us, _ps), (_vs, _qs) = ufl.split(_ws), ufl.TestFunctions(W)
    _F = (RHO_F * ufl.inner(ufl.dot(ufl.grad(_us), _us), _vs) * ufl.dx
          + MU * ufl.inner(ufl.grad(_us) + ufl.grad(_us).T, ufl.grad(_vs)) * ufl.dx
          - ufl.inner(_ps, ufl.div(_vs)) * ufl.dx + ufl.inner(ufl.div(_us), _qs) * ufl.dx)
    if DT > 0.0:
        _F += (RHO_F / DT) * ufl.inner(_us, _vs) * ufl.dx
    _Fv = _av(fem.form(_F))
    _Fv.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    _Jm = _am(fem.form(ufl.derivative(_F, _ws)))
    _Jm.assemble()
    _ji, _jj, _jv = _Jm.getValuesCSR()
    _J = _sps.csr_matrix((_jv, _jj, _ji), shape=_Jm.getSize())
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    _bf = dmesh.exterior_facet_indices(msh.topology)
    _bd = np.unique(np.concatenate([np.asarray(fem.locate_dofs_topological(W.sub(_k), msh.topology.dim - 1, _bf),
                                               int).ravel() for _k in range(W.num_sub_spaces)]))
    _in = np.setdiff1d(np.arange(_J.shape[0]), _bd)          # the dofs off every boundary
    _w = np.asarray(_ws.x.array, float)[:_J.shape[1]]
    _r = np.asarray(_Fv.array, float)[:_J.shape[0]][_in]
    _Jin = _J[_in]
    try:
        from scipy.sparse.linalg import svds as _svds
        _J2 = (float(np.linalg.norm(_Jin.toarray(), 2)) if min(_Jin.shape) <= 400 else
               float(_svds(_Jin, k=1, return_singular_vectors=False)[0]))
    except Exception:                                    # noqa: BLE001 -- the Frobenius norm bounds it from above
        _J2 = float(np.sqrt((_Jin.multiply(_Jin)).sum()))
    _den = _J2 * float(np.linalg.norm(_w)) + float(np.linalg.norm(_Jin @ _w - _r))
    _eta = float(np.linalg.norm(_r)) / _den if _den > 0 else None
    try:
        _tol = float(_cfg.get("solver_tol"))
        _test = str(_cfg.get("solver_test") or "").strip().lower() == "relative_residual_2norm"
        _bound = _tol if _tol > 0 and _test else None
        _says = (f"the solver_tol config.json declares ({_tol:g}, test relative_residual_2norm: on the system of "
                 f"the dofs no condition holds, with the held values moved to its right-hand side, from a "
                 f"zero guess there)" if _bound else
                 "a direct solve declared (solver_tol 0): reported, not judged" if not _tol > 0 else
                 f"solver_tol {_tol:g} declared without the test it bounds (config.json \"solver_test\": "
                 f"\"relative_residual_2norm\"): reported, not judged")
    except (TypeError, ValueError):
        _bound, _says = None, "no solver_tol declared: reported, not judged"
    print(f"SOLVE RESIDUAL: the stated equation (-p I + MU (grad u + grad u^T), MU = {_mu}, RHO_F = {RHO_F:g}) at the "
          f"solved flow, off every boundary: normwise backward error "
          f"{'undefined' if _eta is None else f'{_eta:.2e}'}" + ("" if _bound is not None else f" ({_says})"),
          flush=True)
    if _eta is not None and _bound is not None and _eta > _bound:
        raise SystemExit(f"SOLVE SELF-CHECK: off every boundary ({_in.size} dofs), the normwise backward error of the "
                         f"stated equation at the solved flow is {_eta:.2e}, above {_says}: the flow in w does not "
                         f"solve the equation of an incompressible Newtonian fluid of config.json's MU = {_mu} to "
                         f"the tolerance its solve states (a momentum form with half the viscous term, MU sym(grad u),"
                         f" or a solve that returned without converging). Nothing was exported; do not couple on")
    _sv = MU * (ufl.grad(uh) + ufl.grad(uh).T)
    _sn = -ph * ufl.Identity(gdim) + _sv
    _tv = ufl.dot(_sv, n)
    _ts = ufl.dot(sigma + ph * ufl.Identity(gdim), n)
    _vv = float(fem.assemble_scalar(fem.form(ufl.inner(_tv, _tv) * ds(4))))
    if _vv > 0.0:                          # a viscous traction on the interface (the n = 1 case has no interface)
        _gap = (float(fem.assemble_scalar(fem.form(ufl.inner(_ts - _tv, _ts - _tv) * ds(4)))) / _vv) ** 0.5
        _scl = float(fem.assemble_scalar(fem.form(ufl.inner(_ts, _tv) * ds(4)))) / _vv
        print(f"[fluid self-check] sigma.n beside the pressure: {_scl:.4g} x MU (grad u + grad u^T).n "
              f"on the interface, gap {_gap:.2e}", flush=True)
        print(f"STRESS (printed, not judged): on the interface, sigma.n beside the pressure is {_scl:.3g} times "
              f"MU (grad u + grad u^T).n, with MU = {_mu} from config.json, and differs from it by {_gap:.1%}. "
              f"The stress of an incompressible Newtonian fluid is -p I + MU (grad u + grad u^T) = -p I + 2 MU "
              f"sym(grad u): MU sym(grad u) is half of its viscous part (a ratio of 0.5); a gradient-form -p I + MU grad u "
              f"differs by MU (grad u)^T n.", flush=True)
    _bal, _mag = [], []
    for _i in range(gdim):
        _flux = RHO_F * uh[_i] * ufl.dot(uh, n)
        _f = float(fem.assemble_scalar(fem.form((ufl.dot(_sn, n)[_i] - _flux) * ufl.ds(domain=msh))))
        _m = float(fem.assemble_scalar(fem.form((abs(ufl.dot(_sn, n)[_i]) + abs(_flux)) * ufl.ds(domain=msh))))
        if DT > 0.0:
            _f -= float(fem.assemble_scalar(fem.form((RHO_F / DT) * uh[_i] * ufl.dx(domain=msh))))
            _m += float(fem.assemble_scalar(fem.form(abs((RHO_F / DT) * uh[_i]) * ufl.dx(domain=msh))))
        _bal.append(_f)
        _mag.append(_m)
    _rel = [abs(_f) / _m if _m > 0.0 else 0.0 for _f, _m in zip(_bal, _mag)]
    print(f"[fluid self-check] momentum balance of -p I + MU (grad u + grad u^T): "
          + ", ".join(f"{'xyz'[_k]} {_r:.2e}" for _k, _r in enumerate(_rel)), flush=True)
    print(f"MOMENTUM BALANCE (printed, not judged): over the whole boundary the net force of the stated stress, less "
          f"the momentum the flow carries out" + (" and the step's inertia" if DT > 0.0 else "")
          + f", is {max(_rel):.1%} of the forces that make it up ({'xyz'[int(np.argmax(_rel))]}); a solved flow leaves "
          f"its discretisation error (measured: at most 0.7 %), a momentum form with half the viscous term 24-34 %, a "
          f"flow solve that returned after 0 Newton iterations 62-99 %. Read the solve's converged reason "
          f"(problem.solver.getConvergedReason() for a NonlinearProblem) and the viscous term of your form when it "
          f"is large.", flush=True)


    # PER-LEVEL PERSISTENCE: this level's whole flow field, at the nodes of the moved mesh, and its
    # interface data -- the reference coordinates, the displacement imposed there, the traction
    # exported -- named by LEVEL and never overwritten by the next level (exports.json is).
    # Interpolate THESE onto the points your task names. A DUMP DEFECT MUST NOT COST THE SOLVE:
    # exports.json is written after them either way, and a failed dump keeps neither file (nor
    # the field file's cells file).
    # THE FIELD IN ITS OWN ELEMENT: the velocity at the nodes of its own space (W's velocity part; Taylor-Hood's P2:
    # vertices and edge midpoints) with that space's cells and degree, so a file reader holds the solved velocity
    # itself; the pressure at the same nodes, its own interpolant evaluated there (Taylor-Hood's P1 pressure, which
    # the P2 nodes hold exactly). A dump that wrote the P2 velocity at the P1 nodes with degree-1 cells gave a reader
    # its P1 interpolant: an exact P2 flow read at order 2.00 against Taylor-Hood's 3 (measured).
    _dumps = (f"field_level{LEVEL}.csv", f"interface_level{LEVEL}.csv", f"cells_level{LEVEL}.json")
    try:
        def _at_nodes(value, space):
            _f = fem.Function(space)
            if isinstance(value, fem.Function):
                _f.interpolate(value)
            else:                                   # a UFL expression of the solution
                _ip = space.element.interpolation_points
                _f.interpolate(fem.Expression(value, _ip() if callable(_ip) else _ip))
            return _f.x.array.reshape(-1, space.dofmap.index_map_bs)
        _Vn = W.sub(0).collapse()[0]                # the velocity's own space (Taylor-Hood: P2)
        _Pn = fem.functionspace(msh, ("Lagrange", int(_Vn.element.basix_element.degree)))   # its nodes, scalar
        _xv = _Vn.tabulate_dof_coordinates()[:, :gdim]
        _xp = _Pn.tabulate_dof_coordinates()[:, :gdim]
        _iv = np.lexsort((np.round(_xv[:, 1] / TOL), np.round(_xv[:, 0] / TOL)))   # rows by node, at the
        _ip = np.lexsort((np.round(_xp[:, 1] / TOL), np.round(_xp[:, 0] / TOL)))   # coordinate identity
        if _xv.shape != _xp.shape or not np.array_equal(_xv[_iv], _xp[_ip]):
            raise ValueError("the pressure's nodes are not the velocity's: the velocity's element is not a Lagrange "
                             "element of its degree, so the pressure cannot be written at its nodes")
        _vel, _pre = _at_nodes(uh, _Vn)[_iv], _at_nodes(ph, _Pn)[_ip, 0]
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        with open(_dumps[0], "w") as _f:
            _f.write("x,y,vx,vy,p\n")
            for (_px, _py), (_vx, _vy), _pp in zip(_xv[_iv], _vel, _pre):
                _f.write(",".join(_num(_v) for _v in (_px, _py, _vx, _vy, _pp)) + "\n")
        # THE LEVEL'S CELLS (the contract): each cell of _Vn, the velocity's space, its nodes as rows of the field file
        # (the nodes in the order _iv) in VTK order, with that space's degree.
        from openpaso_interface import write_cells
        _row = np.empty(len(_iv), int)
        _row[_iv] = np.arange(len(_iv))
        write_cells(_dumps[2], [[int(_row[_i]) for _i in _c] for _c in _vtk_cells(_Vn)],
                    int(_Vn.element.basix_element.degree))
        if COUPLED:                                 # the n = 1 case has no interface file
            with open(_dumps[1], "w") as _f:
                _f.write("x,y,dx,dy,tx,ty\n")
                for (_px, _py), (_dx, _dy), (_tx, _ty) in zip(ref_coords, d_iface, traction):
                    _f.write(",".join(_num(_v) for _v in (_px, _py, _dx, _dy, _tx, _ty)) + "\n")
    except Exception as _dump_exc:
        for _partial in _dumps:                     # all of them or none, whatever they hold
            try:
                Path(_partial).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[fsi-fluid per-level dump] level {LEVEL} dump failed: {_dump_exc!r}. exports.json is "
              f"still written, so the coupling continues, but this level has no field file to hand "
              f"in. Fix the names the dump reads and run this level again.")

    if not COUPLED:                                  # exports.json LAST; the n = 1 case writes none
        return 0
    out = {
        "field_name": "traction_on_structure",
        "n_points": int(len(x_iface)),
        "coordinates": ref_coords.tolist(),
        "cells": iface_cells,        # the interface cells: node index lists into `coordinates`, VTK order
        "degree": int(tt.ufl_function_space().element.basix_element.degree),   # the P1 trace
        "cell_dim": 1,               # line cells of a 2-D side
        "values": traction.tolist(),
        # `normal_fluxes` is the SAME traction expressed w.r.t. THIS
        # participant's own outward normal, which is the convention every
        # served contract shares: the two participants' normals are
        # anti-parallel, so the two exported flux fields must SUM to zero.
        "normal_fluxes": (-traction).tolist(),
        "meta": {
            "sign_convention": "values = sigma_f . n_s (load ON the structure); "
                               "normal_fluxes = sigma_f . n_f (own outward normal)",
            "net_force": [float(fx), float(fy)],
            "mesh_moved": bool(MOVE_MESH),
            "dt": float(DT),
            "newton_iterations": int(nit),
            # what this participant ACTUALLY imposed on the interface, at its own
            # interface nodes: the mesh motion there (the ALE displacement the
            # mesh was moved by; zero where the mesh did not move, MOVE_MESH False
            # or a zero displacement), not the displacement it was handed. The
            # kinematic-continuity check compares this against the structure's
            # displacement and so measures the transfer in the structure->fluid
            # direction rather than assuming it
            "displacement_imposed": d_ale.x.array.reshape(-1, gdim)[iface_nodes].tolist(),
            "p_inlet_mean": float(
                fem.assemble_scalar(fem.form(ph * ds(1)))
                / fem.assemble_scalar(fem.form(fem.Constant(msh, 1.0) * ds(1)))),
        },
    }
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface(out), indent=2))
    print(f"[fluid] newton={nit} net_force=({fx:.6e},{fy:.6e}) "
          f"|d_iface|max={np.max(np.abs(d_iface)):.4e}", flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
