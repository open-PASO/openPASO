"""scikit-fem STRUCTURE participant for the openPASO `couple` driver — FSI.

CONTRACT (do not change): runs in its work_dir with no arguments, reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

Physics: plane-strain linear elasticity on a rectangular wall clamped at both
ends.  The bottom edge is the FSI interface and carries the traction handed in
by the fluid participant as a NEUMANN load.  What is exported back is the
interface displacement.

SIGN CONVENTION — the imported traction is already the load ON THIS BODY
(t = sigma_f . n_s, n_s the structure's outward normal on the interface).  It is
applied DIRECTLY, with NO further sign change.  See the fluid participant's
docstring for the derivation; re-deriving it on this side is how the sign gets
flipped twice.

The interface parametrisation is LAGRANGIAN on both sides: the exported
coordinates are the REFERENCE (undeformed) interface node positions.
"""
import logging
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
logging.basicConfig(level=logging.INFO)

# Uses: no name of this file: these are the imports the solve needs.
# Leaves:
#   `FacetBasis`  scikit-fem's class of a basis on facets: the served lines build the interface's with it.
#   `LinearForm`  scikit-fem's decorator of a linear form: the served lines define the interface load with it.
#   `asm`  scikit-fem's assembly function: the served lines assemble the interface load with it.
# The lines after it stop when config.json cannot be read, when config.json states a datum under a retired name or in a
# retired form, when config.json does not state, in its form, a datum this contract reads, when the wall config.json
# states does not start at x = 0, when config.json declares an interface that cannot be read, when config.json declares
# no interface, when the declared interface is not a whole horizontal edge of the wall, when the declared edge is not
# the wall's lower edge, when config.json's u_outer does not state the data of the wall's outer pieces in the problem
# file's form, or when u_outer does not clamp both ends at zero and leave the top natural.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
from skfem import (Basis, FacetBasis, ElementVector, ElementTriP2, MeshTri,
                   asm, condense, solve, BilinearForm, LinearForm)
from skfem.helpers import dot
from skfem.models.elasticity import linear_elasticity
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    wall, the material, the clamped ends, the density) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key.
PARTNER    = "fluid"     # SETTING: the fluid participant's `name` in your couple(...) call
NXS, NYS   = 46, 3       # SETTING: this body's OWN mesh; need not match the fluid's
DT         = 0.0         # SETTING: 0.0 -> STATIC. >0 -> ONE backward-Euler step from rest,
                         # which adds rho_s/dt^2 * M to the stiffness. Pair it with
                         # the same DT in the fluid participant.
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
#    y0, y1), E_MOD, NU (E and nu, or lam and mu converted), RHO_S ("density", the structure's: read where DT > 0, None
#    otherwise) and, below the interface block, CLAMP_X (the x of the two ends u_outer clamps).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, numbers=("density",),
                      need=("box", "material", "u_outer") + (("density",) if DT > 0.0 else ()))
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
RHO_S = _D.get("density")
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
    vals = np.asarray(imp["values"], float)
    vals = vals.reshape(len(vals), -1)
    m = min(ncomp, vals.shape[1])
    from openpaso_interface import apply_trace     # served: functional data projected onto this body's own cells
    out = np.zeros((len(xs), ncomp))
    out[:, :m] = np.asarray(apply_trace(xs.tolist(), xp.tolist(), vals[:, :m].tolist(), degree, imp["degree"], False,
                                        cells, imp["cells"]), float).reshape(len(xs), m)
    return out


def main():
    # Uses: the body 0..LX by Y0..Y0 + HS, NXS, NYS, E_MOD, NU, DT and RHO_S.
    # Leaves:
    #   `m`  a MeshTri of this body with NXS by NYS cells, two triangles each.
    #   `e`  the element of the displacement, two-component P2: the served lines read its trace at the vertices and
    #     the edge midpoints.
    #   `basis`  a CellBasis of e on m: the served lines write the traction into its nodal and facet dofs.
    #   `K`  the stiffness matrix of basis (with the mass term where DT and RHO_S are above zero), a SciPy sparse matrix
    #     with no condition in it.
    # The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    lam = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))       # plane strain
    mu = E_MOD / (2.0 * (1.0 + NU))

    m = MeshTri().init_tensor(np.linspace(0.0, LX, NXS + 1),
                              np.linspace(Y0, Y0 + HS, NYS + 1))
    e = ElementVector(ElementTriP2())
    basis = Basis(m, e)

    K = asm(linear_elasticity(lam, mu), basis)
    if DT > 0.0 and RHO_S > 0.0:
        # backward Euler from rest: d_tt ~ d/dt^2, so the effective operator is
        # K + rho_s/dt^2 * M. Lowering rho_s (or dt) is what makes the structure
        # light against the fluid it has to push, which is the added-mass regime.
        @BilinearForm
        def _mass(u, v, w):
            return dot(u, v)
        K = K + (RHO_S / DT**2) * asm(_mass, basis)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    imp = read_imports() if FEEDBACK else None

    iface_facets = m.facets_satisfying(lambda x: np.abs(x[1] - Y0) <= TOL)
    fb = FacetBasis(m, e, facets=iface_facets)
    # THIS BODY'S P2 TRACE on the interface: each facet's two vertices and its
    # midpoint (VTK line order [end0, end1, mid]), the rows of x2 the vertices
    # first, then the midpoints. The traction it carries is the projection of
    # the fluid's field onto that trace (import_traction), written into the P2
    # dofs of those nodes, so the load below is the fluid's own field
    # integrated against this body's own test functions.
    fv = m.facets[:, iface_facets]                  # (2, nfacets): each facet's vertices
    v2 = np.unique(fv)
    at = {int(v): j for j, v in enumerate(v2)}
    x2 = np.concatenate([m.p[0, v2], 0.5 * (m.p[0, fv[0]] + m.p[0, fv[1]])])
    cells2 = [[at[int(a)], at[int(b)], len(v2) + j] for j, (a, b) in enumerate(fv.T)]
    t2 = import_traction(imp, T_INIT, x2, cells2, 2, ncomp=2)
    tw = np.zeros(basis.N)
    for c in (0, 1):
        tw[basis.nodal_dofs[c, v2]] = t2[:len(v2), c]
        tw[basis.facet_dofs[c, iface_facets]] = t2[len(v2):, c]
    tq = fb.interpolate(tw).value               # (2, nfacets, nqp): the traction at the facets' quadrature points

    @LinearForm
    def neumann(v, w):
        return w["tx"] * v[0] + w["ty"] * v[1]

    # skfem passes extra kwargs through as quadrature-point arrays.
    f = asm(neumann, fb, tx=tq[0], ty=tq[1])

    # Uses: K, f (the fluid's traction, assembled above), basis, CLAMP_X and TOL.
    # Leaves:
    #   `D`  the dofs the solve holds, every dof of the two clamped ends (CLAMP_X): the served lines read which.
    #   `d`  the displacement, a dof vector of basis, solved from K and f with D held.
    # The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
    # outer data there, when an exported displacement or traction is not finite, when the exported displacement is
    # exactly zero at every interface node while the imported traction is not, or when the export's coordinates are
    # empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # clamped ends: every dof on x = CLAMP_X
    D = basis.get_dofs(
        lambda x: (np.abs(x[0] - CLAMP_X[0]) <= TOL) | (np.abs(x[0] - CLAMP_X[1]) <= TOL))
    d = solve(*condense(K, f, D=D))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. The rule judges
    #   discretisations that impose their essential data on dofs. This body carries its partner's traction on its lower
    #   edge (the Neumann role there): its nodes are free between the interface's ends, and its two clamped ends are
    #   held, the interface's ends on them included. Read here, after the hole that condenses and solves, and before
    #   anything is exported: a dof in D, the set the solve condensed (scikit-fem's dofs view, dof numbers, or a mask
    #   over the dofs), is held, at its value in d, and every other is free, both dofs of every node of basis. Held
    #   values are imposed values: a dof held on a clamped end carries the outer data there, to the floating-point zero.
    from openpaso_interface import held_boundary_reason
    _dd = np.asarray(D.flatten() if hasattr(D, "flatten") else D)
    _hd = np.zeros(basis.N, bool)
    _hd[np.flatnonzero(_dd) if _dd.dtype == bool else _dd.astype(int).ravel()] = True
    _nd = np.vstack(basis.split_indices())           # (2, number of nodes): each node's x-dof and y-dof
    _why = held_boundary_reason(np.asarray(basis.doflocs, float)[:, _nd[0]].T,
                                np.column_stack([_hd[_nd[0]], _hd[_nd[1]]]), _OUTER, ((0.0, LX), (Y0, Y0 + HS)), TOL,
                                _GAMMA, False, values=np.column_stack([d[_nd[0]], d[_nd[1]]]), unknowns=("ux", "uy"))
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one in D, the set the solve condenses: D must hold "
                         f"exactly the dofs of the two clamped ends. Nothing was exported.")

    # ── THE EXPORT: this body's own displacement and the traction it carries, on
    #    its own P2 trace (the nodes x2 and cells cells2 above, put in order
    #    along x): its own field, not an interpolant of it ──────────────────
    o2 = np.argsort(x2)
    pos2 = np.empty(len(o2), int)
    pos2[o2] = np.arange(len(o2))
    x_if = x2[o2]
    iface_cells = [[int(pos2[i]) for i in c] for c in cells2]      # [end0, end1, mid], VTK order
    dof2 = [np.concatenate([basis.nodal_dofs[c, v2], basis.facet_dofs[c, iface_facets]])[o2] for c in (0, 1)]
    disp = np.column_stack([d[dof2[0]], d[dof2[1]]])
    ref_coords = np.column_stack([x_if, np.full_like(x_if, Y0)])

    # net force actually received on the interface, for the equilibrium check
    fx = float(np.sum(asm(neumann, fb, tx=tq[0], ty=0.0 * tq[1])))
    fy = float(np.sum(asm(neumann, fb, tx=0.0 * tq[0], ty=tq[1])))

    # ── what this body ACTUALLY received on the interface ───────────────────
    # This is the fluid's traction carried from its (different) interface cells
    # onto this body's own P2 trace by the projection the load above
    # integrates (t2), so its integral is the force applied above. It is
    # what `normal_fluxes` carries, so comparing it with the fluid's exported
    # traction (the integrals of the two) measures THE FORCE TRANSFER: whether
    # the mapping between two
    # non-matching interface discretisations conserved the interface force.
    # That is the conservation question a partitioned FSI actually has to
    # answer, and a lossy or partially-covering mapping shows up here.
    #
    # It is NOT an independent statement about the structure's stress state,
    # and it therefore cannot catch a sign convention that is wrong on BOTH
    # sides — only a reference solve can. Do not read a clean balance as more
    # than it is.
    #
    # WHY NOT THE TRACTION RECOVERED FROM THE STRUCTURE'S OWN STRESS FIELD,
    # which would be independent: on a bending structure with clamped ends it
    # does not converge, so it cannot be used as a check.
    #
    # The mechanism: where the clamped Dirichlet boundary meets the loaded face
    # there is a genuine stress singularity. The pointwise traction there
    # DIVERGES under refinement, and a nodal quadrature of it converges to the
    # wrong number.
    #
    # What that looks like if you try it, on a four-level refinement of any
    # clamped bending wall: the applied net force settles immediately and agrees
    # with the fluid's to four digits, while the recovered net climbs level by
    # level and is still less than half the applied one at the finest mesh, and
    # the recovered POINTWISE maximum grows monotonically — ending orders of
    # magnitude above the applied maximum rather than approaching it. Both
    # behaviours are correct; they are what a singularity does. A conservation
    # check built on the recovered traction would therefore fault a coupling
    # that is right, which is why `normal_fluxes` carries the APPLIED traction.
    t_applied = t2[o2]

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
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "degree": 2,                     # this body's own P2 trace
        "cell_dim": 1,                   # line cells: the interface of a 2-D side
        "values": disp.tolist(),
        # w.r.t. THIS body's own outward normal n_s, so that this and the
        # fluid's `normal_fluxes` (w.r.t. n_f = -n_s) must SUM to zero.
        "normal_fluxes": t_applied.tolist(),
        "meta": {
            "net_force_received": [fx, fy],
            "feedback": bool(FEEDBACK),
            "max_abs_disp": [float(np.max(np.abs(disp[:, 0]))),
                             float(np.max(np.abs(disp[:, 1])))],
            "n_dofs": int(K.shape[0]),
            "dt": float(DT), "rho_s": None if RHO_S is None else float(RHO_S),
        },
    }
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface(out), indent=2))
    print(f"[solid] recv_force=({fx:.6e},{fy:.6e}) "
          f"max|dy|={np.max(np.abs(disp[:, 1])):.6e}", flush=True)


if __name__ == "__main__":
    sys.exit(main() or 0)
