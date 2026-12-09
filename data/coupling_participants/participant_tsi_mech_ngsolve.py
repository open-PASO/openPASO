"""NGSolve STRUCTURAL half of a TWO-WAY thermo-structural (TSI) coupling.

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
derivative in the space where u lives.

DISPLACEMENT ORDER. u is quadratic (VectorH1 order 2) and T linear, so
tr(eps(u)) is piecewise linear: the space the temperature lives in. With linear
displacement the strain is piecewise CONSTANT, one order below the temperature,
and the coupled answer settles on a slightly different fixed point than the
monolithic one for that reason alone.

BOUNDARY CONDITIONS PER COMPONENT. `dirichletx=` / `dirichlety=` constrain ONE
component of VectorH1 on a named boundary; a plain `dirichlet=` would clamp
BOTH and turn transverse rollers into a fully built-in edge, which changes the
problem without changing anything visible in the iteration.

UNITS: SI throughout (m, K, Pa). PLANE STRAIN, so lambda and mu are the 3-D
Lame constants and eps_zz = 0.
"""
import ngsolve
import json
from pathlib import Path

import numpy as np
# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS. It is silent by default, and a
# per-level run log carrying no line the solver itself emitted cannot
# establish which code ran on this side, however right its numbers are.
# It sits HERE, beside the level rule, and not up with the imports: a line
# placed in the import block goes when that block is rewritten.
ngsolve.ngsglobals.msg_level = 3

from netgen.geom2d import SplineGeometry
from ngsolve import (VERTEX, BilinearForm, CoefficientFunction, GridFunction,
                     H1, InnerProduct, LinearForm, Mesh, NodeId, Sym,
                     TaskManager, VectorH1, div, dx, grad)


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    body, the material, beta) come from config.json alone, read by the served block THE PROBLEM'S DATA below,
#    and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER    = "thermal"    # SETTING: the thermal participant's `name` in couple(...)
NX, NY     = 34, 8        # SETTING: sets netgen's maxh; the mesh is UNSTRUCTURED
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
MAXH = min((X1 - X0) / NX, (Y1 - Y0) / NY)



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
    """Map the partner's nodal samples onto THIS participant's nodes: its own
    field on the cells it declares (see the thermal participant)."""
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
    try:
        return np.array([own.evaluate(val.tolist(), p)[0][0] for p in np.asarray(pts, float).tolist()], float)
    except ValueError as exc:
        raise SystemExit(f"the partner's declared cells do not hold this side's node ({exc}): the two meshes are not "
                         f"of one body")


imp = read_imports()

# Uses: the body X0..X1 by Y0..Y1 and MAXH.
# Leaves:
#   `mesh`  a Mesh of the body: its vertices are the exchange points.
#   `fesq`  an H1 space of order 1 on mesh, where the fields are exchanged: one dof per vertex.
# The lines after it stop when the partner's block in imports.json holds other than one value per coordinate, or when
# the partner's declared cells do not hold a node of this side.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
geo = SplineGeometry()
geo.AddRectangle((X0, Y0), (X1, Y1), bcs=("bottom", "right", "top", "left"))
mesh = Mesh(geo.GenerateMesh(maxh=MAXH))

fesq = H1(mesh, order=1)                   # where fields are exchanged
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
vdof = np.array([fesq.GetDofNrs(NodeId(VERTEX, i))[0] for i in range(mesh.nv)], int)
pts = np.array([mesh.vertices[i].point for i in range(mesh.nv)], float)[:, :2]

theta_nodal = sample(imp, "values", THETA_INIT, pts)
gth = GridFunction(fesq)
gth.vec[:] = 0.0
for i, d in enumerate(vdof):
    gth.vec[int(d)] = float(theta_nodal[i])

# Uses: mesh, fesq, gth (the imported temperature change on fesq), LAM, MU and BETA.
# Leaves:
#   `m`  a BilinearForm, the mass form of fesq, not yet assembled: the served lines assemble it and project the
#     volumetric strain with it.
#   `w_`  the test function of fesq: the served lines build the projection's load with it.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# u_x = 0 on x = X0 ("left"); u_y = 0 on y = Y0/Y1 ("bottom"/"top")
fes = VectorH1(mesh, order=2, dirichletx="left", dirichlety="bottom|top")
u, v = fes.TnT()
a = BilinearForm(fes)
a += (2.0 * MU * InnerProduct(Sym(grad(u)), Sym(grad(v)))
      + LAM * div(u) * div(v)) * dx
f = LinearForm(fes)
f += BETA * gth * div(v) * dx

gfu = GridFunction(fes)
gfu.vec[:] = 0.0

m = BilinearForm(fesq)
p_, w_ = fesq.TnT()
m += p_ * w_ * dx
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# THE SOLVE AND THE PROJECTION RUN AT MODULE LEVEL, NOT INSIDE A `with` BLOCK:
# the solve hole sat inside `with TaskManager():`, and a fill written at column 0
# ends that block, so the served lines after it no longer parse (IndentationError).
# Wrap your own solve in `with TaskManager():` if you want its threads.
# Uses: the forms and the displacement's space of hole 2.
# Leaves:
#   `gfu`  a GridFunction, the displacement solved with the thermal stress of the imported temperature change: the
#     served lines project its divergence onto fesq.
# The lines after it stop when an exported value is not finite, when the exported volumetric strain is exactly zero at
# every point, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
with TaskManager():
    a.Assemble()
    f.Assemble()
    r = f.vec.CreateVector()
    r.data = f.vec - a.mat * gfu.vec
    gfu.vec.data += a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky") * r
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# volumetric strain, L2-projected onto the order-1 space
m.Assemble()
fq = LinearForm(fesq)
fq += div(gfu) * w_ * dx
fq.Assemble()
gev = GridFunction(fesq)
gev.vec.data = m.mat.Inverse(fesq.FreeDofs(),
                             inverse="sparsecholesky") * fq.vec

evol = np.array([gev.vec[int(d)] for d in vdof], float)
print(f"[ngsolve mech] n={len(evol)} "
      f"theta_in=[{theta_nodal.min():.6f},{theta_nodal.max():.6f}] "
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

# THE CELLS THIS EXPORT DECLARES: every triangle of this mesh, its vertices (the rows of `coordinates`) in VTK order:
# NGSolve's own vertex order, at the reference coordinates ngsolve.fem.ElementTopology states, put into VTK's by
# vtk_permutation. No node position is read.
from openpaso_interface import vtk_permutation
_cells = [[_el.vertices[_i].nr for _i in vtk_permutation(ngsolve.fem.ElementTopology(_el.type).vertices)]
          for _el in mesh.Elements(ngsolve.VOL)]

from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "volumetric_strain",
    "n_points": int(len(evol)),
    "coordinates": [[float(a_), float(b_)] for a_, b_ in pts],
    "cells": _cells,                 # this mesh's triangles: node index lists into `coordinates`
    "degree": 1,                     # the exchanged field's Lagrange degree (fesq, order 1: its vertices)
    "cell_dim": 2,                   # a whole-body field: the body's own cells
    "values": [float(e) for e in evol],
}), indent=2))
