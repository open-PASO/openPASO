"""Kratos Multiphysics participant for the openPASO `couple` driver (DIRICHLET side).

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads imports.json (`{}` on
iteration 1), writes exports.json LAST; the interpreter in `command` must import KratosMultiphysics +
ConvectionDiffusionApplication.

DIRICHLET side: imports the partner's `values` (interface temperature), fixes them as nodal TEMPERATURE,
exports the temperature and its own outward normal flux, the CONSISTENT (reaction) flux, not a
difference quotient (see the block above the export). Slab [X0, X1] x [Y0, Y1], conductivity K, volume
source F_SRC, all from config.json alone (no value of the problem is in this file): x = X1 the interface,
T = the partner's values; the outer edges held or natural as the outer data say (config.json "outer").
"""
import json
import os
from pathlib import Path

import numpy as np
import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication  # noqa: F401

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    slab, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER = "right"        # SETTING: the partner's `name` in your couple(...) call
T_INIT = 62.0            # SETTING: iteration-1 fallback interface temperature (no partner export yet)
nx, ny = 32, 32          # SETTING: this side's own mesh (config.json's nx, ny set it per level)
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": .., "degree": ..}
#    next to this script overrides nx, ny, DEGREE and names the level; the per-level
#    dumps below carry that level so the coarse levels survive the fine ones.
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL = int(_cfg.get("level", LEVEL))
        nx = int(_cfg.get("nx", nx))
        ny = int(_cfg.get("ny", ny))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the
#    slab x0 .. y1; for a disk, center and radius, the box around it; a domain stated by "regions" stops it), K (k,
#    one number), F_SRC (source_expr, a function of x, y) and T_OUTER (outer, read in its form by the outer-data block
#    below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import NO_REGIONS_NODAL, problem_data   # NO_REGIONS_NODAL: why it takes no regions
try:
    _D = problem_data(_cfg, need=("box", "k", "source_expr", "outer"), regions=NO_REGIONS_NODAL)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, F_SRC, T_OUTER = _D["k"], _D["source"], _cfg.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (P1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
MX, MY = DEGREE * nx, DEGREE * ny        # the node lattice nid[(i, j)], i <= MX, j <= MY
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on its slab's edge x = X1 (box_edge).
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
if COUPLED:
    try:
        _ax, _at = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    if _at != X1:
        raise SystemExit(f"INTERFACE: this contract couples on its slab's edge x = X1 = {X1}; config.json declares "
                         f"the edge x = {_at}. Nothing was solved")
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares
# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x and y holds every outer edge of this side, its slab's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y), or to None where the edge
#    is natural; an edge the per-edge data do not name stops this script, it is never guessed. Your solve fixes
#    exactly the nodes of the edges OUTER holds, each at its data.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))
_HELD_IJ = [_ij for _p, _g in OUTER.items() if _g is not None    # the lattice points (i, j) of the held edges
            for _ij in ([(0 if FACE_OF[_p][1] == 0 else MX, j) for j in range(MY + 1)] if FACE_OF[_p][0] == 0 else
                        [(i, 0 if FACE_OF[_p][1] == 0 else MY) for i in range(MX + 1)])]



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


def imported_T(y_coords: np.ndarray) -> np.ndarray:
    p = Path("imports.json")
    imp = json.loads(p.read_text() or "{}") if p.is_file() else {}
    d = _partner_block(imp)
    if not d or "values" not in d:
        return np.full_like(y_coords, float(T_INIT))
    src_y = np.asarray(d["coordinates"], float)[:, 1]
    src_v = np.asarray(d["values"], float).ravel()
    # both sides' interface cells, VTK order: this side's edges as index lists into y_coords, the partner's its own
    cells = [[DEGREE * e, DEGREE * e + DEGREE] + ([DEGREE * e + 1] if DEGREE == 2 else []) for e in range(ny)]
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y_coords, src_y, src_v, DEGREE, d.get("degree"), essential=True, cells=cells,
                                  src_cells=d.get("cells")), float)


def build_model():
    """This side's model part on its box: its nodes, elements, nodal data and the outer edges OUTER holds, each fixed
    at its data; returns (mp, nid)."""
    # Uses: the box X0..X1 by Y0..Y1, nx, ny, MX and MY (the node lattice), DEGREE, K, F_SRC, OUTER, FACE_OF and KM.
    # Leaves: no name the served lines read: it is the body of build_model, which returns the model part and its
    #   node map for hole 3.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    model = KM.Model()
    mp = model.CreateModelPart("thermal")
    mp.ProcessInfo[KM.DOMAIN_SIZE] = 2
    settings = KM.ConvectionDiffusionSettings()
    settings.SetUnknownVariable(KM.TEMPERATURE)
    settings.SetDiffusionVariable(KM.CONDUCTIVITY)
    settings.SetVolumeSourceVariable(KM.HEAT_FLUX)
    settings.SetSurfaceSourceVariable(KM.FACE_HEAT_FLUX)
    mp.ProcessInfo.SetValue(KM.CONVECTION_DIFFUSION_SETTINGS, settings)
    for v in (KM.TEMPERATURE, KM.CONDUCTIVITY, KM.HEAT_FLUX, KM.FACE_HEAT_FLUX,
              KM.REACTION_FLUX):   # REACTION_FLUX carries the interface reaction
        mp.AddNodalSolutionStepVariable(v)
    mp.SetBufferSize(1)

    props = mp.CreateNewProperties(1)
    nid, cnt = {}, 1
    for j in range(MY + 1):
        for i in range(MX + 1):
            mp.CreateNewNode(cnt, X0 + (X1 - X0) * i / MX, Y0 + (Y1 - Y0) * j / MY, 0.0)
            nid[(i, j)] = cnt
            cnt += 1
    eid = 1
    for j in range(ny):
        for i in range(nx):
            if DEGREE == 1:
                a, b, c, d = nid[(i, j)], nid[(i+1, j)], nid[(i+1, j+1)], nid[(i, j+1)]
                mp.CreateNewElement("LaplacianElement2D3N", eid, [a, b, d], props); eid += 1
                mp.CreateNewElement("LaplacianElement2D3N", eid, [b, c, d], props); eid += 1
            else:   # Kratos's Quadrilateral2D9 order: 4 corners counter-clockwise, 4 edge midpoints, centre
                I, J = 2 * i, 2 * j
                mp.CreateNewElement("LaplacianElement2D9N", eid, [
                    nid[(I, J)], nid[(I+2, J)], nid[(I+2, J+2)], nid[(I, J+2)],
                    nid[(I+1, J)], nid[(I+2, J+1)], nid[(I+1, J+2)], nid[(I, J+1)], nid[(I+1, J+1)]], props)
                eid += 1

    for node in mp.Nodes:
        node.SetSolutionStepValue(KM.CONDUCTIVITY, K)
        node.SetSolutionStepValue(KM.HEAT_FLUX, float(F_SRC(node.X, node.Y)))   # the source's nodal interpolant
        node.SetSolutionStepValue(KM.FACE_HEAT_FLUX, 0.0)
    for _p, _g in OUTER.items():                  # the outer edges OUTER holds, each at its data
        if _g is None:
            continue
        for _ij in ([(0 if FACE_OF[_p][1] == 0 else MX, j) for j in range(MY + 1)] if FACE_OF[_p][0] == 0 else
                    [(i, 0 if FACE_OF[_p][1] == 0 else MY) for i in range(MX + 1)]):
            n = mp.Nodes[nid[_ij]]
            n.SetSolutionStepValue(KM.TEMPERATURE, float(_g(n.X, n.Y)))
            n.Fix(KM.TEMPERATURE)
    return mp, nid
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def solve(mp):
    """Solve the model part, its interface held at the partner's values (main, served)."""
    # Uses: mp, the model part main passes in, and KM.
    # Leaves:
    #   `mp`  solved: every node's TEMPERATURE its solved value and every fixed node's REACTION_FLUX its reaction, which
    #     the interface flux is read from: the temperature dofs added with REACTION_FLUX as their reaction (the second
    #     argument of VariableUtils' AddDof), and the strategy run with its reactions computed (CalculateReactionsFlag,
    #     the strategy's fourth argument). A solve that computes no reactions exports a flux of exactly zero.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # AddDof with a REACTION variable: without the second argument the fixed
    # dofs have nowhere to store their reaction and it is silently discarded.
    KM.VariableUtils().AddDof(KM.TEMPERATURE, KM.REACTION_FLUX, mp)
    scheme = KM.ResidualBasedIncrementalUpdateStaticScheme()
    builder = KM.ResidualBasedBlockBuilderAndSolver(KM.SkylineLUFactorizationSolver())
    # arg 4 is CalculateReactionsFlag: it must be True, the interface flux below
    # is read out of the reactions.
    strategy = KM.ResidualBasedLinearStrategy(mp, scheme, builder,
                                              True, False, False, False)
    strategy.Initialize()
    strategy.Solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def main() -> None:
    # Uses: build_model.
    # Leaves:
    #   `mp`  a ModelPart of the box's mesh, LaplacianElement2D3N triangles at DEGREE 1 or LaplacianElement2D9N
    #     quadrilaterals at DEGREE 2, its nodes carrying TEMPERATURE, CONDUCTIVITY K, HEAT_FLUX the source there,
    #     FACE_HEAT_FLUX and REACTION_FLUX, with the TEMPERATURE of every node of the edges OUTER holds fixed at that
    #     edge's data and no other node fixed: the served lines hold the interface at the partner's trace and solve it.
    #   `nid`  a dict from each lattice point (i, j), i up to MX and j up to MY, to its node's id in mp: the served lines
    #     read the held edges' nodes through it.
    # The lines after it stop when the elements' areas do not add up to the box's within their floating-point zero, when
    # an edge between two corners off the box's boundary is not run once each way, when this side's nodes do not cover
    # the declared interface from end to end, once, when imports.json holds several blocks and none is PARTNER's, when a
    # node is held or free otherwise than the data say, or held at another value than the outer data there, when a
    # value of the solved field is not finite, when an element's corners run clockwise, when an exported value or flux
    # is not finite, when on the Dirichlet role the exported flux is the partner's array negated, bit for bit, or when
    # the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    mp, nid = build_model()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # ── THE ELEMENTS FILL THE BOX ONCE (served) ─ keep this block. Kratos solves on any elements it is given: measured,
    #    a Q2 lattice stepped by 1 instead of 2 (elements overlapping, part of the box bare) was solved, and with one code
    #    ran to its end, its field off by 0.96 of the solution's size. Read here from each element's corners (Kratos lists
    #    them first), turned counter-clockwise where they run the other way: (a) their areas add up to the box's, to the
    #    floating-point zero REL_FLOOR x the sum of the magnitudes of their terms plus 2 TOL x (X1 - X0 + Y1 - Y0) (the
    #    box's edges within TOL of the mesh's); (b) every edge between two corners off the box's boundary is run once
    #    each way, by the element on each side of it. Together they hold only when each point of the box lies in one
    #    element (the edges' winding number); elements filling the box once, node to node, pass both. The lattice
    #    stepped by 1 keeps (a) and fails (b). Judged where config.json states the domain as the box (x0 .. y1): a
    #    disk's mesh (center, radius) fills the disk, not the box around it, and is not judged here.
    import math
    from openpaso_interface import REL_FLOOR
    _ma, _mt, _mrun, _mxy = [], [], {}, {_n.Id: (_n.X, _n.Y) for _n in mp.Nodes}
    for _el in mp.Elements:
        _c = list(_el.GetNodes())
        _c = _c[:3 if len(_c) in (3, 6) else 4]
        _q = _c + _c[2:] if len(_c) == 3 else _c                   # a triangle as the quadrilateral 0, 1, 2, 2
        _d = ((_q[2].X - _q[0].X) * (_q[3].Y - _q[1].Y), (_q[3].X - _q[1].X) * (_q[2].Y - _q[0].Y))
        _ma.append(0.5 * (_d[0] - _d[1]))
        _mt.append(0.5 * (abs(_d[0]) + abs(_d[1])))
        for _a, _b in zip(*((_c, _c[1:] + _c[:1]) if _ma[-1] >= 0 else (_c[1:] + _c[:1], _c))):
            _r = _mrun.setdefault((min(_a.Id, _b.Id), max(_a.Id, _b.Id)), [0, 0, []])
            _r[_a.Id > _b.Id] += 1
            _r[2].append(_el.Id)
    _mA, _mB = math.fsum(abs(_v) for _v in _ma), (X1 - X0) * (Y1 - Y0)
    _mZ = REL_FLOOR * math.fsum(_mt) + 2 * TOL * (X1 - X0 + Y1 - Y0)
    _mbox = all(_cfg.get(_k) is not None for _k in ("x0", "x1", "y0", "y1"))   # the domain is the box itself
    if _mbox and abs(_mA - _mB) > _mZ:
        raise SystemExit(f"MESH: the {len(_ma)} elements' areas add up to {_mA:.12g} and the box's is {_mB:.12g}: "
                         f"{abs(_mA - _mB):.3e} apart, above their floating-point zero {_mZ:.3e}. Nothing was solved.")
    _inner = [_k for _k in _mrun if not any(all(abs(_mxy[_i][_x] - _v) < TOL for _i in _k)
                                            for _x, _v in ((0, X0), (0, X1), (1, Y0), (1, Y1)))]
    _odd = [_k for _k in _inner if _mrun[_k][0] != _mrun[_k][1]] if _mbox else []
    if _odd:
        (_a, _b), (_p, _q, _h) = _odd[0], _mrun[_odd[0]]
        raise SystemExit(f"MESH: the edge from node {_a} to node {_b} is off the box's boundary; of the elements {_h} "
                         f"holding it, {_p} run it from {_a} to {_b} and {_q} from {_b} to {_a} (corners "
                         f"counter-clockwise). Elements filling the box once, node to node, run each such edge once "
                         f"each way; {len(_odd)} of the {len(_inner)} such edges are not. Nothing was solved.")

    # THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes): which nodes
    # lie on the interface is the coupling's bookkeeping, not the solve's, so they are read here from the model part's
    # own nodes, never by a place in the mesh's numbering: _if_nodes, every node on the line x = X1, sorted along it;
    # y_if their y; a mesh that does not cover the line from end to end, once, stops there. Each is held at the
    # partner's trace there (imported_T), after the outer data: an interface end node on a held edge carries the
    # outer data (held_trace), and its row is left out of the flux below.
    _if_nodes, y_if = [], np.zeros(0)
    if COUPLED:                                     # the n = 1 case reads no imports: no interface values
        from openpaso_interface import interface_nodes
        _all = list(mp.Nodes)
        _rows, _at = interface_nodes([[n.X, n.Y] for n in _all], TOL, 0, X1, (Y0, Y1))
        _if_nodes, y_if = [_all[_r] for _r in _rows], np.asarray(_at, float)
        from openpaso_interface import held_trace
        for _n, _t in zip(_if_nodes, held_trace(imported_T(y_if), [[n.X, n.Y] for n in _if_nodes], OUTER,
                                                ((X0, X1), (Y0, Y1)), TOL, _GAMMA)):
            _n.SetSolutionStepValue(KM.TEMPERATURE, float(_t))
            _n.Fix(KM.TEMPERATURE)
    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve,
    #   from the model part: a node whose TEMPERATURE is fixed (IsFixed) is held, at the value it carries, and every
    #   other is free, at every node of the model part. Held values are imposed values: a node fixed on an outer edge
    #   carries that edge's data at its own point, to the floating-point zero. The interface's nodes are fixed by the
    #   served lines above, at the partner's trace.
    from openpaso_interface import held_boundary_reason
    _hn = list(mp.Nodes)
    _why = held_boundary_reason([[_n.X, _n.Y] for _n in _hn], [_n.IsFixed(KM.TEMPERATURE) for _n in _hn], OUTER,
                                ((X0, X1), (Y0, Y1)), TOL, _GAMMA, True,
                                values=[_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in _hn], cfg=_cfg)
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: {_why}. A held node is one whose TEMPERATURE is fixed "
                         f"(node.Fix(KM.TEMPERATURE)), at the value it carries: your build_model() fixes exactly the "
                         f"nodes of the edges the outer data hold, each at its data. Nothing was solved.")
    solve(mp)
    from openpaso_interface import refuse_non_finite
    # served: a solved field that is not finite stops every side here, with one code too
    refuse_non_finite([_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in mp.Nodes])
    # EVERY ELEMENT COUNTER-CLOCKWISE (Q2: its 4 corners): measured, a clockwise mesh keeps the field
    # bit for bit and silently flips the sign of the reaction read below.
    _cw = sum(sum(q[a].X * q[(a + 1) % len(q)].Y - q[(a + 1) % len(q)].X * q[a].Y for a in range(len(q))) < 0
              for q in (list(e.GetNodes())[:3 if len(e.GetNodes()) == 3 else 4] for e in mp.Elements))
    if _cw:
        raise SystemExit(f"MESH: {_cw} of {len(mp.Elements)} {'triangles' if DEGREE == 1 else 'elements'} "
                         f"run clockwise; order each element's corner nodes counter-clockwise.")

    if not COUPLED:
        print(NO_INTERFACE)                     # the n = 1 case: nothing is exported
    else:
        T_if = np.array([n.GetSolutionStepValue(KM.TEMPERATURE) for n in _if_nodes])

        # Outward normal flux density q = -(K grad T).n on the interface.
        #
        # NOT A DIFFERENCE QUOTIENT OR A PROJECTED GRADIENT: the gradient of a P1
        # solution is only O(h) accurate ON the boundary, which is exactly what the
        # coupling reads. Measured against a manufactured solution with a known
        # exact interface flux: order ~1 for those, ~2 for the consistent flux below.
        #
        # THE CONSISTENT (REACTION) FLUX. From
        #     a(u,v) - (f,v) = int_dOmega (K grad u . n) v ds = -int_Gamma qn v ds
        # it follows that for every basis function phi_i on the interface
        #     int_Gamma qn phi_i ds = -r_i,   r = A u_h - b
        # with r the UNCONSTRAINED residual on the constrained rows — which is
        # precisely what Kratos calls the REACTION: its builder recomputes the RHS
        # with NO Dirichlet condition applied and stores -b_i = (A u_h - b)_i at
        # every fixed dof. The export is the density whose functional this is: int q phi_i ds = -r_i, the
        # interface mass solved (openpaso_density). An interface node that ALSO lies on the outer Dirichlet
        # boundary carries the OUTER reaction as well: its row is dropped, its value the degree-k polynomial
        # through the next k + 1 nodes. With nx >= 1 the two x-faces share no node, but the rule is kept
        # because an edited geometry can make them coincide.
        r = np.array([n.GetSolutionStepValue(KM.REACTION_FLUX) for n in _if_nodes])
        outer_ids = {nid[_ij] for _ij in _HELD_IJ}      # the nodes of the edges the outer data hold
        suspect = np.array([n.Id in outer_ids for n in _if_nodes])
        # the interface cells: each element's nodes on the interface, where they form an edge of it (k + 1 nodes), in
        # the element's own order, which lists the corners before the edge midpoints: VTK's [end, end, mid]
        _pos = {n.Id: j for j, n in enumerate(_if_nodes)}
        iface_cells = [_c for _c in ([_pos[n.Id] for n in e.GetNodes() if n.Id in _pos] for e in mp.Elements)
                       if len(_c) == DEGREE + 1]
        from openpaso_density import trace_density
        q_out = np.asarray(trace_density(y_if, iface_cells, -r, suspect))

        # ── EXPORT SELF-CHECK ─ keep. It stops a non-finite field and a flux that is the partner's array
        #    negated instead of a recovery from THIS side's own system.
        _chk_vals = np.asarray(T_if, float).ravel()
        _chk_flux = np.asarray(q_out, float).ravel()
        if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
            raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                             "the solve did not produce a usable field, so nothing was "
                             "exported")
        _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                    if Path("imports.json").is_file() else {})
        _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                    for _d in _chk_imp.values()])
                    if _chk_imp else np.zeros(0))
        # (Dirichlet only: a Neumann side's recovery of a CONSTANT flux may reproduce it bit for bit.)
        if _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
                and np.array_equal(_chk_flux, -_chk_qin):
            raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                             "array negated, bit for bit: a copy, not a recovery from "
                             "this side's own assembled system")

    # THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN.
    # The audit reads that exact shape, and they read it PER
    # LEVEL: it is how anyone checking the result tells a refined mesh from the same mesh run
    # three times. A number inside a prose sentence does not count, and a
    # wrong number is worse than none: an NDOF that is the same at every level
    # cannot tell a refined mesh from an unrefined one.
    try:
        print(f"\nNDOF = {int(len(mp.Nodes))}")
    except Exception as _ndof_exc:
        print(f"[kratos] could not report NDOF: {_ndof_exc!r}. Your task's"
              f" execution log needs `NDOF = <integer>` on a line of its own,"
              f" so print your own degree-of-freedom count here.")

    # PER-LEVEL PERSISTENCE: this level's field and interface data, by LEVEL; kept (exports.json is not).
    # Interpolate THESE onto the probe points your task names. A file the next
    # level overwrites cannot carry a mesh study.
    # A DUMP DEFECT MUST NOT COST YOU THE SOLVE: exports.json, the driver's proof of success, comes after.
    try:
        with open(f"field_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,u\n")
            from openpaso_interface import number_format   # the digits config.json declares (17 where none)
            _num = number_format(_cfg.get("print_digits"))
            for n in mp.Nodes:
                _f.write(f"{_num(n.X)},{_num(n.Y)},{_num(n.GetSolutionStepValue(KM.TEMPERATURE))}\n")
        # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
        # interface points (config.json "interface_points", else every node of its interface cells), each from an
        # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
        # receives. openpaso_interface is on the import path couple and couple_levels give a participant.
        from openpaso_interface import OwnElements, write_cells, write_side_interface
        _ids = {n.Id: _i for _i, n in enumerate(mp.Nodes)}
        # THE LEVEL'S CELLS (cells_level<k>.json): each element's nodes as rows of the field file. Kratos's order
        # (Triangle2D3; Quadrilateral2D9: the corners counter-clockwise, the midpoints of the edges 0-1, 1-2, 2-3,
        # 3-0, the centre) is VTK's.
        _cells = [[_ids[q.Id] for q in e.GetNodes()] for e in mp.Elements]
        write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
        if COUPLED:                               # the n = 1 case has no interface file
            write_side_interface(f"interface_level{LEVEL}.csv",
                                 OwnElements([(n.X, n.Y) for n in mp.Nodes], _cells, DEGREE),
                                 [float(n.GetSolutionStepValue(KM.TEMPERATURE)) for n in mp.Nodes],
                                 [((X1, Y0), (X1, Y1))], _cfg, k=K)
    except Exception as _dump_exc:
        # AND KEEP ALL OF THEM OR NONE. A dump that failed part-way can leave a
        # truncated file, a whole field file with no interface file, or a file an
        # earlier run wrote, and any of them could be read as this level's result.
        # So all of this level's files go, whatever they hold.
        for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
            try:
                Path(_partial).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[kratos per-level dump] level {LEVEL} dump failed: "
              f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
              f"continues, but this level has no field file to hand in. Fix the\n"
              f"names the dump reads and run this level again.")
    if not COUPLED:                               # exports.json LAST; the n = 1 case writes none
        return
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": len(T_if),
        "coordinates": [[X1, float(y)] for y in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,
        "values": [float(v) for v in T_if],
        "normal_fluxes": [float(v) for v in q_out],
        "degree": DEGREE,
    }), indent=2))
    print("kratos DIRICHLET side: T_if(applied)=%.6f q_out(computed)=%.6f"
          % (float(T_if.mean()), float(q_out.mean())))


if __name__ == "__main__":
    main()
