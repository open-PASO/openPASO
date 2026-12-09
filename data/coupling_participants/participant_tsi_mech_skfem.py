"""scikit-fem STRUCTURAL half of a TWO-WAY thermo-structural (TSI) coupling.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

WHAT THIS SOLVES — quasi-static linear elasticity on the WHOLE body, in plane
strain, with the thermal stress that the imported temperature field produces:

    div(sigma) = 0,   sigma = 2 mu eps(u) + lambda tr(eps(u)) I - beta (T - T_ref) I

`beta = (3 lambda + 2 mu) * alpha` is the thermal stress modulus. This is THE
THERMAL -> MECHANICAL DIRECTION.

  Exchanged quantity IN  : temperature CHANGE theta = T - T_ref in K, nodal
                           values on the PARTNER's mesh (non-matching). The
                           thermal participant exports the CHANGE, not the
                           absolute temperature — see its header for why.
  Exchanged quantity OUT : volumetric strain e = tr(eps(u)), dimensionless,
                           nodal values on THIS mesh — the quantity the energy
                           equation needs to close the loop back to the thermal
                           participant.

WHY THE VOLUMETRIC STRAIN AND NOT THE DISPLACEMENT. The energy equation couples
to `d/dt tr(eps)`, not to u itself; exporting u would make the thermal side
differentiate a field it interpolated from a foreign mesh, which is a derivative
of an interpolant and loses an order of accuracy. Exporting the strain computes
that derivative in the space where u actually lives.

DISPLACEMENT ORDER. u is quadratic (P2) while T is linear (P1), so tr(eps(u)) is
piecewise linear — the same space the temperature lives in. With P1 displacement
the strain would be piecewise CONSTANT, one order below the temperature, and the
coupled answer converges to a slightly different fixed point than the monolithic
one for that reason alone.

UNITS: SI throughout (m, K, Pa). PLANE STRAIN, so lambda and mu are the 3-D
Lame constants and eps_zz = 0.
"""
import json
from pathlib import Path

import numpy as np
from skfem import (Basis, BilinearForm, ElementTriP1, ElementTriP2,
                   ElementVector, LinearForm, MeshTri, asm, condense, solve)
from skfem.helpers import ddot, sym_grad, trace

import logging

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    body, the material, beta) come from config.json alone, read by the served block THE PROBLEM'S DATA below,
#    and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER   = "thermal"     # SETTING: the thermal participant's `name` in couple(...)
NX, NY    = 34, 8         # SETTING: this participant's OWN mesh; need not match the partner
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


def sample(imp, key, fallback, pts):
    """Map the partner's nodal samples onto THIS participant's nodes: the
    partner's own field on the cells its export declares (imports.json "cells",
    VTK order, and "degree"), evaluated at each node by those cells' shape
    functions (openpaso_interface.OwnElements); a node in none of its cells is
    refused, not extrapolated (see the thermal participant for why this is a
    2-D field, not a line)."""
    if not imp or not imp.get("coordinates"):
        return np.full(pts.shape[0], float(fallback))
    src = np.asarray(imp["coordinates"], float)[:, :2]
    val = np.asarray(imp.get(key, []), float).ravel()
    if val.size != src.shape[0]:
        raise SystemExit(f"imports.json holds {val.size} values of {key!r} for {src.shape[0]} coordinates: one "
                         f"value per coordinate is needed, and nothing is carried from a block that does not "
                         f"say where its values are")
    from openpaso_interface import OwnElements
    own = OwnElements(src.tolist(), imp["cells"], imp["degree"])
    return np.array([own.evaluate(val.tolist(), p)[0][0] for p in np.asarray(pts, float).tolist()])


imp = read_imports()

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
logging.basicConfig(level=logging.INFO)

# Uses: the body X0..X1 by Y0..Y1, NX and NY.
# Leaves:
#   `tb`  a CellBasis of P1 on the body's mesh, where the fields are exchanged: the served lines read its nodes.
#   `ub`  a CellBasis of the two-component P2 element on the same mesh, the displacement's: the served lines
#     interpolate on it and split its components.
# The lines after it stop when the partner's block in imports.json holds other than one value per coordinate.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
mesh = MeshTri.init_tensor(np.linspace(X0, X1, NX + 1),
                           np.linspace(Y0, Y1, NY + 1))
ub = Basis(mesh, ElementVector(ElementTriP2()), intorder=4)
tb = Basis(mesh, ElementTriP1(), intorder=4)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
pts = tb.doflocs.T                        # (nnode, 2) — where fields are exchanged

# theta = T - T_ref imported from the thermal participant, as a P1 field here
theta = sample(imp, "values", THETA_INIT, pts)


# Uses: ub and tb, theta (the imported temperature change at tb's nodes), LAM, MU, BETA and TOL.
# Leaves:
#   `u`  the displacement, a dof vector of ub, solved with the thermal stress of theta.
# The lines after it stop when an exported value is not finite, when the exported volumetric strain is exactly zero at
# every point, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
@BilinearForm
def elasticity(u, v, w):
    eu, ev = sym_grad(u), sym_grad(v)
    return 2.0 * MU * ddot(eu, ev) + LAM * trace(eu) * trace(ev)


@LinearForm
def thermal_load(v, w):
    return BETA * w["th"] * trace(sym_grad(v))


K = asm(elasticity, ub)
f = asm(thermal_load, ub, th=tb.interpolate(theta))

# u_x = 0 on x = X0; u_y = 0 on y = Y0 and y = Y1 (transverse rollers)
dx0 = ub.get_dofs(lambda x: np.abs(x[0] - X0) < TOL).all("u^1")
dy0 = ub.get_dofs(lambda x: np.abs(x[1] - Y0) < TOL).all("u^2")
dy1 = ub.get_dofs(lambda x: np.abs(x[1] - Y1) < TOL).all("u^2")
D = np.unique(np.concatenate([dx0, dy0, dy1]))

u = solve(*condense(K, f, D=D))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# volumetric strain, L2-projected onto P1 so it lives on the exchange nodes
@BilinearForm
def mass(p, q, w):
    return p * q


@LinearForm
def evol_rhs(q, w):
    return trace(sym_grad(w["uh"])) * q


evol = solve(asm(mass, tb), asm(evol_rhs, tb, uh=ub.interpolate(u)))

ix, iy = ub.split_indices()
print(f"[skfem mech] n={tb.N} theta_in=[{theta.min():.6f},{theta.max():.6f}] "
      f"ux=[{u[ix].min():.6e},{u[ix].max():.6e}] "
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

# THE EXPORT DECLARES ITS CELLS: the cells of tb (the exchanged field's own), each cell's dofs put into VTK order
# from the element's reference dof locations (tb.elem.doflocs) by vtk_permutation, as indices into `coordinates`
# (the dofs, in dof order); their degree is the element's (a 3- or 4-node cell: 1; 6 or 9: 2).
from openpaso_interface import vtk_permutation
_perm = vtk_permutation(tb.elem.doflocs)
from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "volumetric_strain",
    "n_points": int(tb.N),
    "coordinates": [[float(a), float(b)] for a, b in pts],
    "cells": np.asarray(tb.element_dofs).T[:, _perm].tolist(),
    "degree": {3: 1, 4: 1, 6: 2, 9: 2}[len(_perm)],
    "cell_dim": 2,                   # a whole-body field of a 2-D side
    "values": [float(e) for e in evol],
}), indent=2))
