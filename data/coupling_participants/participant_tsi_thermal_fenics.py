"""FEniCSx (dolfinx) THERMAL half of a TWO-WAY thermo-structural (TSI) coupling.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

WHAT THIS SOLVES — one backward-Euler step of the energy equation of linear
coupled thermoelasticity, on the WHOLE body (a FIELD coupling, not a domain
decomposition: the two participants occupy the same body and exchange volume
fields, so there is no interface, no normal and no flux to balance):

    rho_c (T - T_old)/dt  -  div(k grad T)  +  T_ref*beta*(e - e_old)/dt  =  0

The last term is THE MECHANICAL -> THERMAL DIRECTION. `e = tr(eps(u))` is the
volumetric strain imported from the structural participant and
`beta = (3 lambda + 2 mu) * alpha` is the thermal stress modulus. Drop it and
the coupling is one-way — a different and much weaker capability. `COUPLING` is
that switch, so a COUPLING=0.0 run is the control that shows the reverse
direction does something.

  Exchanged quantity IN  : volumetric strain e = tr(eps(u)), dimensionless,
                           nodal values on the PARTNER's mesh (non-matching).
  Exchanged quantity OUT : temperature CHANGE theta = T - T_ref in K, nodal
                           values on THIS mesh.

EXPORT THE TEMPERATURE CHANGE, NOT THE ABSOLUTE TEMPERATURE. The driver's
convergence test is a RELATIVE norm, so an exchanged quantity carrying a large
constant offset makes that norm small for free — the same coupling exchanging T
in kelvin and in celsius reports residuals a factor of ~20 apart. The offset
also makes the temperature block dominate the global norm, so the strain block,
which is what is actually still moving, hides behind it and the run stops early.
theta is in any case the only thing the constitutive law sees.

THE SIGN IS THE SILENT-WRONG. Compressing a body heats it and expanding it cools
it, so the term enters with a PLUS on the left-hand side as written above.
Flipping it converges just as prettily onto a temperature field wrong by twice
the coupling effect, and no convergence, balance or finiteness check can see
that — only a monolithic or native TSI comparison can.

UNITS: SI throughout (m, s, K, Pa, W/(m K), J/(m^3 K)). `RHO_C` is the
VOLUMETRIC heat capacity rho*c, not the specific one.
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
#    body, k, rhoc, beta, the reference temperature, the state at the start of the step, the outer
#    temperatures) come from config.json alone, read by the served block THE PROBLEM'S DATA below,
#    and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER   = "mech"        # SETTING: the structural participant's `name` in couple(...)
NX, NY    = 38, 14        # SETTING: this participant's OWN mesh; need not match the partner
DT        = 1.0e4         # SETTING: the time step of the single implicit step, s
COUPLING  = 1.0           # SETTING: 1.0 = two-way; 0.0 SUPPRESSES mechanical -> thermal
EVOL_INIT = 2.2285714285714287e-3   # SETTING: iteration-1 fallback for the imported strain
# ─────────────────────────────────────────────────────────────────────────
# config.json "receives": ["values"]: this side reads its partner's values
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. ./config.json (and the
#    OPENPASO_CONFIG_JSON a couple call hands in, which wins) states them; openpaso_interface.problem_data is the one
#    reader, each datum under the problem file's key, in its form, and a datum this contract needs that config.json
#    does not state stops it here, naming the key. It sets X0, X1, Y0, Y1 (the body x0 .. y1: BOTH participants the
#    same body), K_COND (k, W/(m K)), RHO_C (rhoc, the VOLUMETRIC heat capacity rho*c, J/(m^3 K)), BETA (beta, the
#    thermal stress modulus (3*lam+2*mu)*alpha, Pa/K), T_REF ("T_ref", the stress-free reference temperature, K),
#    T_OLD and EVOL_OLD (the state at the START of the step, "initial" {"T": one number, "e_vol": one number}: the
#    temperature and the volumetric strain) and OUTER (the temperature's outer data "T_outer" per face, {"left": ..,
#    "right": .., "bottom": null, "top": null}: each held face to a function of (x, y), None where it is insulated).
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
from openpaso_interface import box_pieces, outer_data, problem_data, retired_stop
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
try:
    _D = problem_data(_cfg, numbers=("T_ref",), initial_fields=("T", "e_vol"),
                      need=("box", "k", "rhoc", "beta", "T_ref", "initial", "T_outer"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K_COND, RHO_C, BETA, T_REF = _D["k"], _D["rhoc"], _D["beta"], _D["T_ref"]
if not all(hasattr(_D["initial_" + _f], "constant") for _f in ("T", "e_vol")):
    raise SystemExit("PROBLEM DATA: config.json \"initial\" states the start of the step as a field; this contract "
                     "takes one number for \"T\" and one for \"e_vol\" (a uniform state). Nothing was solved")
T_OLD, EVOL_OLD = _D["initial_T"].constant, _D["initial_e_vol"].constant
try:
    OUTER = outer_data(_cfg.get("T_outer"), box_pieces(((X0, X1), (Y0, Y1)))[0], key="T_outer")
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print(_D["said"])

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


def project(imp, key, fallback, pts, cells, degree):
    """The partner's field carried onto THIS participant's mesh as a LOAD DENSITY.

    The driver does no interpolation. For a VOLUME coupling the partner's points
    are a scattered 2-D cloud rather than a line, so `np.interp` is not enough.
    The imported strain enters this side only as the source
    T_ref*beta*(e - e_old)/dt, integrated against its test functions, so it is
    carried by the consistent L2 projection of the partner's own field (on its
    exports.json "cells" and "degree") onto this side's degree-`degree` space on
    its own cells `cells` (index lists into pts, VTK order), the integrals exact
    on the common refinement of the two meshes (openpaso_interface.
    project_volume): (e_h, s) = (e, s) for every test function s, so the load
    assembled from e_h is the partner's own field integrated against this side's
    test functions. A cell of this side outside the partner's cells is refused,
    not extrapolated.
    """
    if not imp or not imp.get("coordinates"):
        return np.full(pts.shape[0], float(fallback))
    src = np.asarray(imp["coordinates"], float)[:, :2]
    val = np.asarray(imp.get(key, []), float).ravel()
    if val.size != src.shape[0]:
        raise SystemExit(f"imports.json holds {val.size} values of {key!r} for {src.shape[0]} coordinates: one "
                         f"value per coordinate is needed, and nothing is carried from a block that does not "
                         f"say where its values are")
    from openpaso_interface import project_volume     # the partner's own field, on its declared cells
    return np.asarray(project_volume(np.asarray(pts, float)[:, :2].tolist(), src.tolist(), val.tolist(), degree,
                                     imp["degree"], cells, imp["cells"]), float)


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
#   `V`  a FunctionSpace, the scalar P1 space on domain, where the fields are exchanged.
# The lines after it stop when the partner's block in imports.json holds other than one value per coordinate.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
pts = V.tabulate_dof_coordinates()[:, :2]

# the imported volumetric strain, as a load density on THIS mesh (project): onto V on its own cells
evol = fem.Function(V)
evol.x.array[:] = project(imp, "values", EVOL_INIT, pts, _vtk_cells(V), int(V.element.basix_element.degree))

# Uses: V and domain, RHO_C, DT and K_COND.
# Leaves:
#   `s`  the test function of V: the served lines build the step's load with it.
#   `c`  a Constant on domain holding RHO_C over DT, the backward-Euler mass coefficient: the served load multiplies
#     T_OLD by it.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
T, s = ufl.TrialFunction(V), ufl.TestFunction(V)
c = fem.Constant(domain, default_scalar_type(RHO_C / DT))
a = c * T * s * ufl.dx + fem.Constant(domain, default_scalar_type(K_COND)) * \
    ufl.dot(ufl.grad(T), ufl.grad(s)) * ufl.dx
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
L = c * fem.Constant(domain, default_scalar_type(T_OLD)) * s * ufl.dx \
    - fem.Constant(domain, default_scalar_type(COUPLING * T_REF * BETA / DT)) * \
    (evol - fem.Constant(domain, default_scalar_type(EVOL_OLD))) * s * ufl.dx

# Uses: L (the step's load, the coupling term in it), hole 2's bilinear form, V, pts, OUTER and GEOM_TOL.
# Leaves:
#   `bcs`  a list of dirichletbc holding exactly the dofs of the faces OUTER holds at their data: the served lines
#     read which dofs it holds, at which values.
#   `uh`  a Function on V, the temperature at the end of the step, held by bcs.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when an exported value is not finite, when the exported temperature change is exactly zero at every
# point, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
g = fem.Function(V)
hot = np.where(np.abs(pts[:, 0] - X0) < GEOM_TOL)[0]
cold = np.where(np.abs(pts[:, 0] - X1) < GEOM_TOL)[0]
g.x.array[hot] = OUTER["left"](pts[hot, 0], pts[hot, 1])
g.x.array[cold] = OUTER["right"](pts[cold, 0], pts[cold, 1])
bcs = [fem.dirichletbc(g, np.unique(np.concatenate([hot, cold])))]

uh = LinearProblem(a, L, bcs=bcs, petsc_options_prefix="tsi_th",
                   petsc_options={"ksp_type": "preonly",
                                  "pc_type": "lu"}).solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. The rule judges discretisations that impose their
#   essential data on dofs. This side couples over its body, not over a piece of its boundary: every edge of the box is
#   an outer piece, with one code and with two. Read here, after the hole that builds the conditions and solves, and
#   before anything is exported: a dof a dirichletbc of bcs holds (its dof_indices()) is held, at the value that
#   condition sets there, and every other is free, at every node of V. Held values are imposed values: a dof held on an
#   outer edge carries that edge's data at its own point, OUTER[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
_hv = np.full(len(pts), np.nan)
_hd = np.zeros(len(pts), bool)
for _bc in bcs:
    _hd[np.asarray(_bc.dof_indices()[0], int)] = True
    _bc.set(_hv)                                     # the value the condition holds, at each of its dofs
_why = held_boundary_reason(pts, _hd, OUTER, ((X0, X1), (Y0, Y1)), GEOM_TOL, values=_hv)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a dirichletbc of bcs holds: bcs must hold exactly "
                     f"the dofs of the edges the outer data hold. Nothing was exported.")
sol = uh.x.array.real

print(f"[fenics thermal] n={len(sol)} coupling={COUPLING} "
      f"e_in=[{evol.x.array.min():.6e},{evol.x.array.max():.6e}] "
      f"T=[{sol.min():.6f},{sol.max():.6f}]")

# exports.json LAST: the driver takes its existence as proof of success.
# ── EXPORT SELF-CHECK ─ keep this block. An export that is not finite is
#    worthless however well the iteration behaved, and a field that came out
#    identically zero still couples, still converges and still hands in tidy
#    levels.
_chk_vals = np.asarray([t - T_REF for t in sol], float).ravel()
if not np.isfinite(_chk_vals).all():
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface values; the "
                     "solve did not produce a usable field, so nothing was "
                     "exported")
if _chk_vals.size and np.abs(_chk_vals).max() == 0.0:
    raise SystemExit(f"EXPORT SELF-CHECK: the exported temperature change T - T_ref is exactly 0.0 at all "
                     f"{_chk_vals.size} of its points. Do not couple on")

from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "temperature_change",
    "n_points": int(len(sol)),
    "coordinates": [[float(a_), float(b_)] for a_, b_ in pts],
    "cells": _vtk_cells(V),          # the body's cells: node index lists into `coordinates`, VTK order
    "degree": int(V.element.basix_element.degree),
    "cell_dim": int(V.mesh.topology.dim),   # a whole-body field
    "values": [float(t - T_REF) for t in sol],
}), indent=2))
