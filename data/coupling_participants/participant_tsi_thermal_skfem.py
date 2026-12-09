"""scikit-fem THERMAL half of a TWO-WAY thermo-structural (TSI) coupling.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

WHAT THIS SOLVES — one backward-Euler step of the energy equation of linear
coupled thermoelasticity, on the WHOLE body (this is a FIELD coupling, not a
domain decomposition: there is no interface, the two participants overlap
completely and exchange volume fields):

    rho_c (T - T_old)/dt  -  div(k grad T)  +  T_ref*beta*(e - e_old)/dt  =  0

The last term is THE MECHANICAL -> THERMAL DIRECTION. `e = tr(eps(u))` is the
volumetric strain imported from the structural participant, and
`beta = (3 lambda + 2 mu) * alpha` is the thermal stress modulus. Without it the
coupling is one-way (temperature drives deformation and nothing comes back) —
which is a different, much weaker capability. `COUPLING` is exactly that switch,
and it is here so that a run with COUPLING=0.0 can be used as the control that
shows the reverse direction is doing something.

  Exchanged quantity IN  : volumetric strain e = tr(eps(u)), dimensionless,
                           nodal values on the PARTNER's mesh (non-matching).
  Exchanged quantity OUT : temperature CHANGE theta = T - T_ref in K, nodal
                           values on THIS mesh.

EXPORT THE TEMPERATURE CHANGE, NOT THE ABSOLUTE TEMPERATURE. The driver's
convergence test is a RELATIVE norm, so an exchanged quantity carrying a large
constant offset makes that norm small for free: the same coupling exchanging T
in kelvin and in celsius reports residuals a factor of ~20 apart, and neither
number describes the field that drives the mechanics. Worse, the offset is what
makes the temperature block dominate the global norm, so the strain block — the
one that is actually still moving — hides behind it and the run stops early.
Measured on this pair: exporting absolute T, the driver reported 6e-11 global
while the strain block was still changing by 3e-9 per iteration. theta is also
the only thing the constitutive law ever sees.

THE SIGN IS THE SILENT-WRONG. Compressing a body (e < 0) HEATS it and expanding
it cools it, so the term enters with a PLUS on the left-hand side as written
above. Flipping it converges just as prettily onto a temperature field that is
wrong by twice the coupling effect, and no convergence, balance or finiteness
check can see that. Only a comparison against a monolithic or native TSI solve
can.

UNITS: SI throughout (m, s, K, Pa, W/(m K), J/(m^3 K)). `RHO_C` is the
VOLUMETRIC heat capacity rho*c, not the specific one.
"""
import logging
import json
from pathlib import Path

import numpy as np
# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
logging.basicConfig(level=logging.INFO)

from skfem import (Basis, BilinearForm, ElementTriP1, LinearForm, MeshTri,
                   asm, condense, solve)
from skfem.helpers import dot, grad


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
TOL = coord_tol(None, max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # read: its own coordinates' round-off)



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

    The driver does no interpolation: non-matching meshes are the participant's
    problem, and for a VOLUME coupling the partner's points are a scattered 2-D
    cloud rather than a line, so `np.interp` is not enough. The imported strain
    enters this side only as the source T_ref*beta*(e - e_old)/dt, integrated
    against its test functions, so it is carried by the consistent L2
    projection of the partner's own field (on the cells its export declares,
    imports.json "cells", VTK order, and "degree") onto this side's degree-
    `degree` space on its own cells `cells` (index lists into pts, VTK order),
    the integrals exact on the common refinement of the two meshes
    (openpaso_interface.project_volume): (e_h, s) = (e, s) for every test
    function s, so the load assembled from e_h is the partner's own field
    integrated against this side's test functions. A cell of this side that
    the partner's cells do not cover is refused, not extrapolated.
    """
    if not imp or not imp.get("coordinates"):
        return np.full(pts.shape[0], float(fallback))
    src = np.asarray(imp["coordinates"], float)[:, :2]
    val = np.asarray(imp.get(key, []), float).ravel()
    if val.size != src.shape[0]:
        raise SystemExit(f"imports.json holds {val.size} values of {key!r} for {src.shape[0]} coordinates: one "
                         f"value per coordinate is needed, and nothing is carried from a block that does not "
                         f"say where its values are")
    from openpaso_interface import project_volume
    return np.asarray(project_volume(np.asarray(pts, float)[:, :2].tolist(), src.tolist(), val.tolist(), degree,
                                     imp["degree"], cells, imp["cells"]), float)


imp = read_imports()

# Uses: the body X0..X1 by Y0..Y1, NX and NY.
# Leaves:
#   `basis`  a CellBasis of P1 on the body's mesh, where the fields are exchanged: the served lines read its nodes.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
mesh = MeshTri.init_tensor(np.linspace(X0, X1, NX + 1),
                           np.linspace(Y0, Y1, NY + 1))
basis = Basis(mesh, ElementTriP1(), intorder=4)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
pts = basis.doflocs.T                      # (ndof, 2) node coordinates


# Uses: basis, RHO_C, DT and K_COND.
# Leaves:
#   `M`  the mass matrix of basis, a SciPy sparse matrix: the served lines build the step's load with it.
# The lines after it stop when the partner's block in imports.json holds other than one value per coordinate.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
@BilinearForm
def lhs(T, s, w):
    return RHO_C / DT * T * s + K_COND * dot(grad(T), grad(s))


@BilinearForm
def mass(T, s, w):
    return T * s


A = asm(lhs, basis)
M = asm(mass, basis)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# THIS SIDE'S OWN CELLS: the cells of basis, each cell's dofs put into VTK order from the element's reference dof
# locations (basis.elem.doflocs) by vtk_permutation, as indices into pts (the dofs, in dof order); their degree is
# the element's (a 3- or 4-node cell: 1; 6 or 9: 2). The import is projected onto them; the export declares them.
from openpaso_interface import vtk_permutation
_perm = vtk_permutation(basis.elem.doflocs)
own_cells = np.asarray(basis.element_dofs).T[:, _perm].tolist()
own_degree = {3: 1, 4: 1, 6: 2, 9: 2}[len(_perm)]

# volumetric strain imported from the structural participant, as a load density on THIS mesh (project)
evol = project(imp, "values", EVOL_INIT, pts, own_cells, own_degree)

# rho_c/dt * (T_old, s)  -  COUPLING * T_ref*beta/dt * (e - e_old, s)
b = (RHO_C / DT) * (M @ np.full(basis.N, float(T_OLD))) \
    - COUPLING * (T_REF * BETA / DT) * (M @ (evol - float(EVOL_OLD)))

# Uses: b (the step's load, the coupling term in it), hole 2's operator, basis, pts, OUTER and TOL.
# Leaves:
#   `D`  the dofs the solve holds, exactly the dofs of the faces OUTER holds: dof numbers or a mask.
#   `sol`  the temperature at the end of the step, a dof vector of basis: its held values at D, each face's data,
#     and the assembled system solved on the free dofs.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when an exported value is not finite, when the exported temperature change is exactly zero at every
# point, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
sol = basis.zeros()
hot = np.where(np.abs(pts[:, 0] - X0) < TOL)[0]
cold = np.where(np.abs(pts[:, 0] - X1) < TOL)[0]
sol[hot] = OUTER["left"](pts[hot, 0], pts[hot, 1])
sol[cold] = OUTER["right"](pts[cold, 0], pts[cold, 1])
D = np.unique(np.concatenate([hot, cold]))

sol = solve(*condense(A, b, x=sol, D=D))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. The rule judges discretisations that impose their
#   essential data on dofs. This side couples over its body, not over a piece of its boundary: every edge of the box is
#   an outer piece, with one code and with two. Read here, after the hole that sets D and solves, and before anything is
#   exported: a dof in D, the set the solve condensed, is held, at its value in sol, and every other is free, at every
#   dof of basis. Held values are imposed values: a dof held on an outer edge carries that edge's data at its own point,
#   OUTER[edge](x, y), to the floating-point zero.
from openpaso_interface import held_boundary_reason
_hd = np.zeros(basis.N, bool)
_hd[np.flatnonzero(np.asarray(D)) if np.asarray(D).dtype == bool else np.asarray(D, int).ravel()] = True
_why = held_boundary_reason(pts, _hd, OUTER, ((X0, X1), (Y0, Y1)), TOL, values=np.asarray(sol, float))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one in D, the set the solve condenses, at its value in "
                     f"sol: D must hold exactly the dofs of the edges the outer data hold. Nothing was exported.")

print(f"[skfem thermal] n={basis.N} coupling={COUPLING} "
      f"e_in=[{evol.min():.6e},{evol.max():.6e}] "
      f"T=[{sol.min():.6f},{sol.max():.6f}]")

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

# THE EXPORT DECLARES ITS CELLS: this side's own cells (own_cells above, indices into `coordinates`, VTK order)
# and their degree.
from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "temperature_change",
    "n_points": int(basis.N),
    "coordinates": [[float(a), float(b_)] for a, b_ in pts],
    "cells": own_cells,
    "degree": own_degree,
    "cell_dim": 2,                   # a whole-body field of a 2-D side
    "values": [float(t - T_REF) for t in sol],
}), indent=2))
