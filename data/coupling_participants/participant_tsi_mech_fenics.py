"""FEniCSx (dolfinx) STRUCTURAL half of a TWO-WAY thermo-structural coupling.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

WHAT THIS SOLVES — quasi-static linear elasticity on the WHOLE body, in plane
strain, with the thermal stress the imported temperature field produces:

    div(sigma) = 0,   sigma = 2 mu eps(u) + lambda tr(eps(u)) I - beta (T-T_ref) I

`beta = (3 lambda + 2 mu) * alpha` is the thermal stress modulus. This is THE
THERMAL -> MECHANICAL DIRECTION.

  Exchanged quantity IN  : temperature CHANGE theta = T - T_ref in K, nodal
                           values on the PARTNER's mesh (non-matching).
  Exchanged quantity OUT : volumetric strain e = tr(eps(u)), dimensionless,
                           nodal values on THIS mesh.

WHY THE VOLUMETRIC STRAIN AND NOT THE DISPLACEMENT. The energy equation couples
to d/dt tr(eps), not to u. Exporting u would make the thermal side
differentiate a field it had interpolated off a foreign mesh — a derivative of
an interpolant, one order of accuracy down. Exporting the strain takes that
derivative in the space where u actually lives.

DISPLACEMENT ORDER. u is quadratic (P2) and T linear (P1), so tr(eps(u)) is
piecewise linear: the same space the temperature lives in. With P1 displacement
the strain is piecewise CONSTANT, one order below the temperature, and the
coupled answer settles on a slightly different fixed point than the monolithic
one for that reason alone.

UNITS: SI throughout (m, K, Pa). PLANE STRAIN, so lambda and mu are the 3-D
Lame constants and eps_zz = 0.
"""
import dolfinx
import json
from pathlib import Path

import numpy as np
# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO)

import ufl
from dolfinx import default_scalar_type, fem, mesh as dmesh
from dolfinx.fem.petsc import LinearProblem
from mpi4py import MPI


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    body, the material, beta) come from config.json alone, read by the served block THE PROBLEM'S DATA below,
#    and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER    = "thermal"    # SETTING: the thermal participant's `name` in couple(...)
NX, NY     = 34, 8        # SETTING: this participant's OWN mesh; need not match the partner
THETA_INIT = 10.0         # SETTING: iteration-1 fallback for the imported theta = T-T_ref, K
# ─────────────────────────────────────────────────────────────────────────
# config.json "receives": ["values"]: this side reads its partner's values
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. ./config.json (and the
#    OPENPASO_CONFIG_JSON a couple call hands in, which wins) states them; openpaso_interface.problem_data is the one
#    reader, each datum under the problem file's key, in its form, and a datum this contract needs that config.json
#    does not state stops it here, naming the key. It sets X0, X1, Y0, Y1 (the body x0 .. y1: BOTH participants the
#    same body), E_MOD, NU (E and nu, Pa; or lam and mu converted) and BETA (beta, the thermal stress modulus
#    (3*lam+2*mu)*alpha, Pa/K).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", __import__("os").environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import problem_data, retired_stop
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
try:
    _D = problem_data(_cfg, need=("box", "material", "beta"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _lam, _mu = _D["lam"], _D["mu"]
    E_MOD, NU = _mu * (3.0 * _lam + 2.0 * _mu) / (_lam + _mu), _lam / (2.0 * (_lam + _mu))
BETA = _D["beta"]
print(_D["said"])
# THE OUTER CONDITIONS OF THIS SIDE ARE YOUR SOLVE'S AND ARE NOT COMPARED WITH DATA: config.json states no outer data
#   for this side's field in the problem file's form (a piece held in every component, or natural), so no served line
#   judges which nodes the solve holds on its outer boundary. A support that holds one component of the displacement
#   (a roller) is one that form cannot state.

LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
MU = E_MOD / (2.0 * (1.0 + NU))
from openpaso_interface import coord_tol   # two points are one at the coordinate identity (no print digits are
GEOM_TOL = coord_tol(None, max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # read: its own coordinates' round-off)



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


def sample(imp, key, fallback, pts):
    """Map the partner's nodal samples onto THIS participant's nodes (see the
    thermal participant for why this is the partner's own field, evaluated in 2-D
    on its declared cells)."""
    if not imp or not imp.get("coordinates"):
        return np.full(pts.shape[0], float(fallback))
    src = np.asarray(imp["coordinates"], float)[:, :2]
    val = np.asarray(imp.get(key, []), float).ravel()
    if val.size != src.shape[0]:
        raise SystemExit(f"imports.json holds {val.size} values of {key!r} for {src.shape[0]} coordinates: one "
                         f"value per coordinate is needed, and nothing is carried from a block that does not "
                         f"say where its values are")
    from openpaso_interface import OwnElements     # the partner's own field, on its declared cells
    own = OwnElements(src.tolist(), imp["cells"], imp["degree"])
    vals = val.tolist()
    return np.array([own.evaluate(vals, p)[0][0] for p in np.asarray(pts, float).tolist()])


def _vtk_cells(V):
    """V's cells in VTK order (vtk_permutation of its basix element's reference points), as rows of
    V.tabulate_dof_coordinates()."""
    from openpaso_interface import vtk_permutation
    p = vtk_permutation(V.element.basix_element.points.tolist())
    return [[int(c[i]) for i in p] for c in np.asarray(V.dofmap.list)]


imp = read_imports()

# Uses: the body X0..X1 by Y0..Y1, NX and NY.
# Leaves:
#   `domain`  a Mesh of the body with NX by NY triangles.
#   `Vt`  a FunctionSpace, the scalar P1 space on domain, where the fields are exchanged.
# The lines after it stop when the partner's block in imports.json holds other than one value per coordinate.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
Vu = fem.functionspace(domain, ("Lagrange", 2, (domain.geometry.dim,)))
Vt = fem.functionspace(domain, ("Lagrange", 1))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
pts = Vt.tabulate_dof_coordinates()[:, :2]      # where fields are exchanged

theta = fem.Function(Vt)
theta.x.array[:] = sample(imp, "values", THETA_INIT, pts)

# Uses: domain, theta (the imported temperature change, a Function on Vt), LAM, MU, BETA and GEOM_TOL.
# Leaves:
#   `uh`  a Function, the displacement solved with the thermal stress of theta.
# The lines after it stop when an exported value is not finite, when the exported volumetric strain is exactly zero at
# every point, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
u, v = ufl.TrialFunction(Vu), ufl.TestFunction(Vu)
eu, ev = ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))
a = (2.0 * MU * ufl.inner(eu, ev) + LAM * ufl.tr(eu) * ufl.tr(ev)) * ufl.dx
L = fem.Constant(domain, default_scalar_type(BETA)) * theta * ufl.div(v) * ufl.dx

fdim = domain.topology.dim - 1
domain.topology.create_connectivity(fdim, domain.topology.dim)


def _bc(sub: int, where):
    Vs = Vu.sub(sub)
    Q, _ = Vs.collapse()
    facets = dmesh.locate_entities_boundary(domain, fdim, where)
    dofs = fem.locate_dofs_topological((Vs, Q), fdim, facets)
    z = fem.Function(Q)
    z.x.array[:] = 0.0
    return fem.dirichletbc(z, dofs, Vs)


# u_x = 0 on x = X0; u_y = 0 on y = Y0 and y = Y1 (transverse rollers)
bcs = [_bc(0, lambda x: np.abs(x[0] - X0) <= GEOM_TOL),
       _bc(1, lambda x: np.abs(x[1] - Y0) <= GEOM_TOL),
       _bc(1, lambda x: np.abs(x[1] - Y1) <= GEOM_TOL)]

uh = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="tsi_me",
                   petsc_options={"ksp_type": "preonly",
                                  "pc_type": "lu"}).solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# volumetric strain, L2-projected onto P1 so it lands on the exchange nodes
p_, q_ = ufl.TrialFunction(Vt), ufl.TestFunction(Vt)
eh = LinearProblem(p_ * q_ * ufl.dx, ufl.div(uh) * q_ * ufl.dx,
                   petsc_options_prefix="tsi_ev",
                   petsc_options={"ksp_type": "preonly",
                                  "pc_type": "lu"}).solve()
evol = eh.x.array.real
ux = uh.x.array.real[0::domain.geometry.dim]

print(f"[fenics mech] n={len(evol)} "
      f"theta_in=[{theta.x.array.min():.6f},{theta.x.array.max():.6f}] "
      f"ux=[{ux.min():.6e},{ux.max():.6e}] "
      f"e=[{evol.min():.6e},{evol.max():.6e}]")

# ── EXPORT SELF-CHECK ─ keep this block. An export that is not finite is
#    worthless however well the iteration behaved, and a field that came out
#    identically zero still couples, still converges and still hands in tidy
#    levels.
_chk_vals = np.asarray(evol, float).ravel()
if not np.isfinite(_chk_vals).all():
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface values; the "
                     "solve did not produce a usable field, so nothing was "
                     "exported")
if _chk_vals.size and np.abs(_chk_vals).max() == 0.0:
    raise SystemExit(f"EXPORT SELF-CHECK: the exported volumetric strain is exactly 0.0 at all "
                     f"{_chk_vals.size} of its points. Do not couple on")

from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "volumetric_strain",
    "n_points": int(len(evol)),
    "coordinates": [[float(a_), float(b_)] for a_, b_ in pts],
    "cells": _vtk_cells(Vt),         # the body's cells: node index lists into `coordinates`, VTK order
    "degree": int(Vt.element.basix_element.degree),
    "cell_dim": int(Vt.mesh.topology.dim),  # a whole-body field
    "values": [float(e) for e in evol],
}), indent=2))
