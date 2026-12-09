"""Kratos Multiphysics participant for the openPASO `couple` driver (NEUMANN side).

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads imports.json (`{}` on
iteration 1, so an iteration-1 fallback is mandatory), writes exports.json LAST, exits 0. The
interpreter in `command` must import KratosMultiphysics + ConvectionDiffusionApplication: take it from
`discover(query='list')`, never a guessed system python3 (it exists and raises ModuleNotFoundError:
the Kratos build targets another Python).

THE OTHER HALF OF participant_kratos.py (the DIRICHLET side: imports the partner's `values`, fixes
them as TEMPERATURE, exports the consistent REACTION_FLUX). This NEUMANN side imports the partner's
`normal_fluxes`, applies them as the natural boundary condition and exports the interface TEMPERATURE
its solve produced, which a Dirichlet partner consumes.

Physics: steady conduction -div(K grad T) = f on one rectangle of a domain split at x = IFACE_X; the
outer edges (the box's edges less the interface) held or natural as the outer data say.

  x = IFACE_X : INTERFACE, natural BC = the partner's imported flux
  outer edges : held at their data or natural -- the outer data ("outer"), from your problem

THE SIGN, THE ONLY THING A NEUMANN PARTICIPANT CAN GET SILENTLY WRONG. Each side exports
q = -(K grad T) . n_own (its OWN outward normal), so the two sides carry OPPOSITE signs. The weak form
on THIS subdomain, int K grad T . grad v = int f v + int_dOmega (K grad T . n) v ds, with
n = n_own = -n_partner on the interface, gives K grad T . n_own = -q_own = +q_partner: the partner's
number is applied UNCHANGED, no minus sign. Kratos's FluxCondition2D2N enforces exactly
K grad T . n = FACE_HEAT_FLUX (patch test: T = 0 at x=0, FACE_HEAT_FLUX = 1 on x=1, K=1, no source ->
T(1) = +1.000000, dT/dx = +1), so

      FACE_HEAT_FLUX  :=  the imported `normal_fluxes`, verbatim.

A flipped sign "to make the temperatures look right" drives heat the wrong way and still converges;
the guard is the self-check at the end (the discrete divergence theorem, at round-off).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication  # noqa: F401

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
PARTNER   = "left"        # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 46, 26        # SETTING: this subdomain's OWN mesh; need not match the partner (nx, ny per level)
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux density
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). ./config.json names the level and sets the mesh, and states the problem's data:
#      {"level": k, "nx": .., "ny": .., "degree": .., "x0": .., "x1": .., "y0": .., "y1": ..,
#       the interface (the block below), "k": <diffusivity>,
#       "source_expr": "<f(x, y), or 0.0>", "outer": <the outer data: the outer-data block below>}
#    openPASO judges this side's field against them; without them it abstains.
LEVEL = 1
_cfg = {}
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        if retired_stop(_cfg):                     # before any value is read in its form
            raise SystemExit(retired_stop(_cfg))
        LEVEL = int(_cfg.get("level", LEVEL))
        NX = int(_cfg.get("nx", NX))
        NY = int(_cfg.get("ny", NY))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the
#    box x0 .. y1), K (k, one number for the side: its served conservation check takes it), F_SRC (source_expr) with
#    source(x, y), its nodal interpolant (called ONCE PER NODE with SCALAR coordinates), and T_OUTER (outer, read in
#    its form by the outer-data block below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import NO_REGIONS_NODAL, problem_data   # NO_REGIONS_NODAL: why it takes no regions
try:
    _D = problem_data(_cfg, k_needed=True,             # its served conservation check takes k on every side
                      need=("box", "k", "source_expr", "outer"), regions=NO_REGIONS_NODAL)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, F_SRC, T_OUTER = _D["k"], _D["source"], _cfg.get("outer")
_REACTION = _D["reaction"]                       # 0 where config.json states none: the term absent
print(_D["said"])


def source(x, y):
    """F_SRC at the nodes: its nodal interpolant, an O(h^2) load error like the discretisation's."""
    return F_SRC(x, y)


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
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None                        # the interface line (axis "x": x = IFACE_X): a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]

AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
ON_MAX_X = OUTER_X = S = None              # the interface's side, opposite face and normal (coupled only)
if COUPLED:
    ON_MAX_X = abs(IFACE_X - HI) < abs(IFACE_X - LO)   # interface at this side's MAX of that axis?
    OUTER_X = LO if ON_MAX_X else HI
    S = 1.0 if ON_MAX_X else -1.0          # outward normal at the interface = S * e_x
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares
# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x and y holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y), or to None where the edge
#    is natural; no outer data, or an edge the per-edge data do not name, stops this script: it is never guessed. Your
#    solve fixes exactly the nodes of the edges OUTER holds, each at its data.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))


def _on_held(x, y):
    """True where (x, y) lies on an outer edge the outer data hold (the coordinate identity TOL)."""
    return any(_g is not None and abs((x, y)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]])
               < TOL for _p, _g in OUTER.items())
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (P1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
MX, MY = DEGREE * NX, DEGREE * NY        # the node lattice nid[(i, j)], i <= MX, j <= MY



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
    """imports.json is {partner_name: InterfaceData}; `{}` on iteration 1 (the caller falls back).
    InterfaceData is the partner's exports.json block: "coordinates" (its interface nodes), "values" and
    "normal_fluxes" (one row per node), "degree" and "cells" (node index lists into "coordinates", VTK order:
    a degree-2 cell [end, end, middle]; the cells tile the interface from its first node to its last)."""
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        return _partner_block(json.loads(p.read_text() or "{}"))
    except json.JSONDecodeError:
        return None


def sample(imp, key, fallback, y):
    """The partner's samples on THIS side's interface points (non-matching meshes are handled here)."""
    if not imp or not imp.get("coordinates"):
        return np.full(len(y), float(fallback))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    # `or []`, not `.get(key, [])`: an explicit null falls through to the fallback, not a TypeError.
    vs = np.asarray(imp.get(key) or [], float).ravel()
    if vs.size != ys.size:
        return np.full(len(y), float(fallback))
    # both sides' interface cells, VTK order: this side's edges as index lists into y (the conditions below), the
    # partner's its own
    cells = [[DEGREE * e, DEGREE * e + DEGREE] + ([DEGREE * e + 1] if DEGREE == 2 else []) for e in range(NY)]
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp.get("degree"), essential=(key == "values"), cells=cells,
                                  src_cells=imp.get("cells")), float)


def build_model():
    """Structured mesh of [X0,X1] x [Y0,Y1] (P1 triangles or Q2 quadrilaterals); returns (mp, nid)."""
    # Uses: the box X0..X1 by Y0..Y1, NX, NY, MX and MY (the node lattice), DEGREE and KM.
    # Leaves: no name the served lines read: it is the body of build_model, which returns the model part and its
    #   node map for hole 2.
    # The lines after it stop when config.json states a reaction, or on a coupled side the interface is not the line x =
    # X0 or x = X1, or when NX or NY is less than one.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    model = KM.Model()
    mp = model.CreateModelPart("thermal")
    mp.ProcessInfo[KM.DOMAIN_SIZE] = 2
    settings = KM.ConvectionDiffusionSettings()
    settings.SetUnknownVariable(KM.TEMPERATURE)
    settings.SetDiffusionVariable(KM.CONDUCTIVITY)
    settings.SetVolumeSourceVariable(KM.HEAT_FLUX)
    # FluxCondition2D2N reads its load from the SURFACE source variable named
    # here; leave it FACE_HEAT_FLUX or the condition assembles nothing and the
    # interface silently becomes insulated.
    settings.SetSurfaceSourceVariable(KM.FACE_HEAT_FLUX)
    mp.ProcessInfo.SetValue(KM.CONVECTION_DIFFUSION_SETTINGS, settings)
    for v in (KM.TEMPERATURE, KM.CONDUCTIVITY, KM.HEAT_FLUX, KM.FACE_HEAT_FLUX,
              KM.REACTION_FLUX):
        mp.AddNodalSolutionStepVariable(v)
    mp.SetBufferSize(1)

    props = mp.CreateNewProperties(1)
    nid, cnt = {}, 1
    for j in range(MY + 1):
        for i in range(MX + 1):
            mp.CreateNewNode(cnt, X0 + (X1 - X0) * i / MX,
                             Y0 + (Y1 - Y0) * j / MY, 0.0)
            nid[(i, j)] = cnt
            cnt += 1
    eid = 1
    for j in range(NY):
        for i in range(NX):
            if DEGREE == 1:
                a, b, c, d = nid[(i, j)], nid[(i+1, j)], nid[(i+1, j+1)], nid[(i, j+1)]
                mp.CreateNewElement("LaplacianElement2D3N", eid, [a, b, d], props)
                eid += 1
                mp.CreateNewElement("LaplacianElement2D3N", eid, [b, c, d], props)
                eid += 1
            else:   # Kratos's Quadrilateral2D9 order: 4 corners counter-clockwise, 4 edge midpoints, centre
                I, J = 2 * i, 2 * j
                mp.CreateNewElement("LaplacianElement2D9N", eid, [
                    nid[(I, J)], nid[(I+2, J)], nid[(I+2, J+2)], nid[(I, J+2)],
                    nid[(I+1, J)], nid[(I+2, J+1)], nid[(I+1, J+2)], nid[(I, J+1)], nid[(I+1, J+1)]], props)
                eid += 1
    return mp, nid
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def main():
    """Solve once and write exports.json. Returns (model_part, node_index_map) for a verification
    script that imports this file; the coupling needs only the file handshake."""
    if _REACTION or (COUPLED and (IFACE_AXIS != "x" or min(abs(IFACE_X - X0), abs(IFACE_X - X1)) > TOL)):
        sys.exit(f"this side solves -div(K grad T) = f (no reaction) across x = IFACE_X, X0 or X1; "
                 f"got reaction {_REACTION:g}, axis {IFACE_AXIS}, IFACE_X {IFACE_X} on [{X0},{X1}]")
    # NX < 1 puts the interface and the outer Dirichlet column on the SAME nodes: the Dirichlet
    # condition wins, the imported flux is discarded, and the run exits 0 with a plausible export.
    if NX < 1 or NY < 1:
        sys.exit(f"NX,NY = {NX},{NY}: need at least one element in each "
                 "direction, and NX >= 1 so the interface and the outer "
                 "Dirichlet boundary do not land on the same nodes")

    # Uses: build_model.
    # Leaves:
    #   `mp`  a ModelPart of the box's mesh, LaplacianElement2D3N triangles at DEGREE 1 or LaplacianElement2D9N
    #     quadrilaterals at DEGREE 2, its nodes carrying TEMPERATURE, CONDUCTIVITY, HEAT_FLUX, FACE_HEAT_FLUX and
    #     REACTION_FLUX, its convection-diffusion settings naming them the unknown, the diffusion, the volume source
    #     and the surface source (the interface's flux conditions read FACE_HEAT_FLUX), with properties 1: the served
    #     lines read every node and add the interface's conditions with properties 1.
    #   `nid`  a dict from each lattice point (i, j), i up to MX and j up to MY, to its node's id in mp, which hole 3
    #     reads. The hole sets both as names of main and returns nothing: a return in it ends main before the served
    #     lines after it run, and the side exits 0 with no exports.json and no message (measured). The served lines
    #     return mp and nid at main's end, for a script that imports this file.
    # The lines after it stop when the elements' areas do not add up to the box's within their floating-point zero, when
    # an edge between two corners off the box's boundary is not run once each way, when this side's nodes do not cover
    # the declared interface from end to end, once, or when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    mp, nid = build_model()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # ── THE ELEMENTS FILL THE BOX ONCE (served) ─ keep this block. Kratos solves on any elements it is given: measured,
    #    a Q2 lattice stepped by 1 instead of 2 (elements overlapping, part of the box bare) and a mesh missing one
    #    triangle each ran to an export with no partner flux. Read here from each element's corners (Kratos lists them
    #    first), turned counter-clockwise where they run the other way: (a) their areas add up to the box's, to the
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
    # own nodes, never by a place in the mesh's numbering: _if_nodes, every node on the line x = IFACE_X, sorted along
    # it; y_if their y; a mesh that does not cover the line from end to end, once, stops there. (Measured: fills that
    # read the interface by a column index exported the outer column's temperature, exit 0, coupled on.)
    _if_nodes, y_if = [], np.zeros(0)
    if COUPLED:                                       # the n = 1 case has no interface
        from openpaso_interface import interface_nodes
        _all = list(mp.Nodes)
        _rows, _at = interface_nodes([[n.X, n.Y] for n in _all], TOL, 0, IFACE_X, (Y0, Y1))
        _if_nodes, y_if = [_all[_r] for _r in _rows], np.asarray(_at, float)

    # the partner's flux (the n = 1 case reads no imports and applies no interface load: q_in empty)
    q_in = sample(read_imports(), "normal_fluxes", Q_INIT, y_if) if COUPLED else np.zeros(0)

    # Uses: mp and nid, K, source (the source at a point), OUTER, FACE_OF, MX, MY and KM.
    # Leaves:
    #   `mp`  with every node's CONDUCTIVITY K, its HEAT_FLUX the source there and its FACE_HEAT_FLUX zero, and the
    #     TEMPERATURE of every node of the edges OUTER holds fixed at that edge's data, the interface's ends on such an
    #     edge included, no other node fixed. The three data go into each node's solution-step data, the store the
    #     elements and the flux conditions read, written with the node's SetSolutionStepValue, the variable first
    #     and the value second. The node's SetValue writes its other store, which the Laplacian elements never read
    #     (measured: K and the source set so assemble a zero element matrix and a zero load, and Kratos prints
    #     "ATTENTION! setting the RHS to zero!" and skips the solve).
    # The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
    # outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    for n in mp.Nodes:
        n.SetSolutionStepValue(KM.CONDUCTIVITY, K)
        n.SetSolutionStepValue(KM.HEAT_FLUX, float(source(n.X, n.Y)))
        n.SetSolutionStepValue(KM.FACE_HEAT_FLUX, 0.0)

    for _p, _g in OUTER.items():            # the outer edges OUTER holds, each at its data: an interface corner
        if _g is None:                      # on a held y-edge remains an outer-boundary Dirichlet node even
            continue                        # though adjacent interface facets carry flux
        _a, _e = FACE_OF[_p]
        for _ij in ([(0 if _e == 0 else MX, j) for j in range(MY + 1)] if _a == 0 else
                    [(i, 0 if _e == 0 else MY) for i in range(MX + 1)]):
            n = mp.Nodes[nid[_ij]]
            n.SetSolutionStepValue(KM.TEMPERATURE, float(_g(n.X, n.Y)))
            n.Fix(KM.TEMPERATURE)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # ── the interface: the partner's flux, applied UNCHANGED (see the header) ──
    for j, _n in enumerate(_if_nodes):
        # THE NODAL VALUE IS THE LOAD: FluxCondition2D2N / 2D3N integrate FACE_HEAT_FLUX from their NODES;
        # without this SetSolutionStepValue a condition assembles zero and exits 0 (measured).
        _n.SetSolutionStepValue(KM.FACE_HEAT_FLUX, float(q_in[j]))
    props = mp.GetProperties()[1]
    # Q2 (Line2D3): the two end nodes, then the midpoint
    _ids = [_n.Id for _n in _if_nodes]
    for j in range((len(_ids) - 1) // DEGREE):
        mp.CreateNewCondition("FluxCondition2D2N" if DEGREE == 1 else "FluxCondition2D3N", j + 1,
                              [_ids[j], _ids[j + 1]] if DEGREE == 1 else
                              [_ids[2 * j], _ids[2 * j + 2], _ids[2 * j + 1]], props)

    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve,
    #   from the model part: a node whose TEMPERATURE is fixed (IsFixed) is held, at the value it carries, and every
    #   other is free, at every node of the model part. Held values are imposed values: a node fixed on an outer edge
    #   carries that edge's data at its own point, to the floating-point zero. An end of the interface on a held edge is
    #   held with that edge (measured: fills that skipped the interface column on the held edges left its two end nodes
    #   free).
    from openpaso_interface import held_boundary_reason
    _hn = list(mp.Nodes)
    _why = held_boundary_reason([[_n.X, _n.Y] for _n in _hn], [_n.IsFixed(KM.TEMPERATURE) for _n in _hn], OUTER,
                                ((X0, X1), (Y0, Y1)), TOL, _GAMMA, False,
                                values=[_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in _hn], cfg=_cfg)
    if _why:
        sys.exit(f"OUTER BOUNDARY: {_why}. A held node is one whose TEMPERATURE is fixed "
                 f"(node.Fix(KM.TEMPERATURE)), at the value it carries: fix exactly the nodes of the edges the outer "
                 f"data hold, the interface's end nodes on a held edge included, each at its data, and no other. "
                 f"Nothing was solved.")

    # Uses: mp and KM.
    # Leaves:
    #   `mp`  solved: every node's TEMPERATURE its solved value and every fixed node's REACTION_FLUX its reaction,
    #     which the conservation self-check reads: the temperature dofs added with REACTION_FLUX as their reaction
    #     (the second argument of VariableUtils' AddDof, there is no KM.AddDof), and the strategy run with its
    #     reactions computed (CalculateReactionsFlag, the strategy's fourth argument).
    # The lines after it stop when a value of the solved field is not finite, when an element's corners run clockwise,
    # when the reactions, the source and the applied flux do not balance to their floating-point zero, when an exported
    # value or flux is not finite, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # AddDof with a REACTION variable: without the second argument the fixed
    # dofs have nowhere to store their reaction and it is silently discarded.
    # This side does not export the reaction, but the conservation self-check
    # below is built from it.
    KM.VariableUtils().AddDof(KM.TEMPERATURE, KM.REACTION_FLUX, mp)
    scheme = KM.ResidualBasedIncrementalUpdateStaticScheme()
    builder = KM.ResidualBasedBlockBuilderAndSolver(KM.SkylineLUFactorizationSolver())
    # arg 4 is CalculateReactionsFlag: True, or the self-check has no reactions.
    strategy = KM.ResidualBasedLinearStrategy(mp, scheme, builder,
                                              True, False, False, False)
    strategy.Initialize()
    strategy.Solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    from openpaso_interface import refuse_non_finite
    # served: a solved field that is not finite stops every side here, with one code too
    refuse_non_finite([_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in mp.Nodes])

    # ── served: the trace is read from the interface nodes served above, the nodes AT x = IFACE_X.
    wq = np.zeros(0)                                  # the n = 1 case: no interface, no interface load
    if COUPLED:
        T = np.array([n.GetSolutionStepValue(KM.TEMPERATURE) for n in _if_nodes])

        # ── this side's own outward normal flux, from what the CONDITIONS assembled. NOT a gradient
        # projection (REACTION_FLUX lives on FIXED dofs only, so it reads zero here, and projecting the P1
        # gradient is O(h)); measured on the 3-D sibling, q(y,z) = 2 + 3 sin(4y) cos(3z) imposed and read back:
        #     gradient averaging  1.27e+00, 8.37e-01, 3.95e-01   order 0.60, 1.08
        #     assembled conditions 5.16e-01, 1.77e-01, 4.77e-02  order 1.55, 1.89
        # NOT an echo of q_in either: an echo skips the discretisation and reads the same on wrong facets or
        # with a wrong sign. The conditions' own right-hand sides MEASURE what entered the system
        # (int_Gamma g phi_i ds when built right): r_i = +load, the outward density's functional -r_i, as on the
        # Dirichlet side (openpaso_density; an end an outer value holds: its row dropped, as there).
        info = mp.ProcessInfo
        rhs_i = np.zeros(len(mp.Nodes) + 1)
        w_i = np.zeros(len(mp.Nodes) + 1)
        for cond in mp.Conditions:
            vec = KM.Vector()
            cond.CalculateRightHandSide(vec, info)
            nds = cond.GetNodes()
            # w_i = int_Gamma phi_i ds: half of each segment a node belongs to (Q2: 1/6, 1/6, 2/3).
            p0, p1 = nds[0], nds[1]
            seg = ((p1.X - p0.X) ** 2 + (p1.Y - p0.Y) ** 2) ** 0.5
            share = (0.5, 0.5) if len(nds) == 2 else (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
            for k, nd in enumerate(nds):
                rhs_i[nd.Id] += float(vec[k])
                w_i[nd.Id] += share[k] * seg
        ids_if = [n.Id for n in _if_nodes]
        r_if = np.array([rhs_i[i] for i in ids_if])
        wq = np.array([w_i[i] for i in ids_if])
        # the interface cells: the nodes of each condition, as positions in _if_nodes (Line2D2 / Line2D3: the two
        # ends, then the midpoint -- VTK's order)
        _pos = {n.Id: _i for _i, n in enumerate(_if_nodes)}
        iface_cells = [[_pos[nd.Id] for nd in cond.GetNodes()] for cond in mp.Conditions
                       if all(nd.Id in _pos for nd in cond.GetNodes())]
        from openpaso_density import trace_density
        Q = np.asarray(trace_density([(n.X, n.Y)[AL] for n in _if_nodes], iface_cells, -r_if,
                                     [n.IsFixed(KM.TEMPERATURE) for n in _if_nodes]))

    # ── CONSERVATION SELF-CHECK: the discrete divergence theorem ──────────────
    # The phi_i are a partition of unity, so sum_i A_ij = 0 and sum_i r_i = -sum_i b_i for r = A u - b;
    # r vanishes on free rows, hence on ANY mesh, at round-off:
    #       sum_{fixed} r_i  +  int_Omega f dOmega  +  int_Gamma q_applied ds  =  0
    load_iface = float(np.dot(wq, q_in))          # the w_i above: exact for the P1 and the Q2 trace
    load_vol = 0.0
    _cw = 0                                           # elements whose corners run clockwise
    for el in mp.Elements:
        nds = el.GetNodes()
        x = [n.X for n in nds]
        y = [n.Y for n in nds]
        if len(nds) == 3:
            det = (x[1]-x[0])*(y[2]-y[0]) - (x[2]-x[0])*(y[1]-y[0])
            _cw += det < 0
            load_vol += (0.5 * abs(det)) * sum(
                n.GetSolutionStepValue(KM.HEAT_FLUX) for n in nds) / 3.0
        else:   # Q2 (corners, edge midpoints, centre): int N = area/36 (1, 4, 16)
            area = 0.5 * sum(x[a] * y[(a + 1) % 4] - x[(a + 1) % 4] * y[a] for a in range(4))
            _cw += area < 0
            load_vol += abs(area) * sum(c * n.GetSolutionStepValue(KM.HEAT_FLUX) for c, n in
                                        zip((1, 1, 1, 1, 4, 4, 4, 4, 16), nds)) / 36.0
    if _cw:
        raise SystemExit(f"MESH: {_cw} of {len(mp.Elements)} {'triangles' if DEGREE == 1 else 'elements'} "
                         f"run clockwise; order each element's corner nodes counter-clockwise.")
    # Over EVERY fixed row: held y-edges' reactions belong to the sum too.
    react = sum(n.GetSolutionStepValue(KM.REACTION_FLUX) for n in mp.Nodes
                if n.IsFixed(KM.TEMPERATURE))
    imb_abs = abs(react + load_vol + load_iface)
    # ITS FLOATING-POINT ZERO, the library's one definition (OwnElements.residual_scale): the identity sums every row
    # of r = A u - b (the free rows' residuals of the direct solve included), each an element sum, so it reads zero
    # within REL_FLOOR x (sum over the rows of (sum_c |A_c||u_c| + |b_c|)_i + sum_i |w_i q_i|), the form of Higham
    # 2002, eq. 3.5 with the stated convention REL_FLOOR. A load of a wrong sign or size, or none, is above it, and so
    # is an iterative solve stopped at a tolerance above round-off (measured: CG and AMGCL to 1e-6 on 48 x 64 cells);
    # the stop states the two numbers and that reading, and no cause.
    from openpaso_interface import OwnElements, REL_FLOOR
    _row = {_n.Id: _k for _k, _n in enumerate(mp.Nodes)}
    _own = OwnElements([(_n.X, _n.Y) for _n in mp.Nodes],
                       [[_row[_nd.Id] for _nd in _el.GetNodes()] for _el in mp.Elements], DEGREE)
    _zero = REL_FLOOR * (sum(_own.residual_scale([_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in mp.Nodes], K,
                                                 [_n.GetSolutionStepValue(KM.HEAT_FLUX) for _n in mp.Nodes]).values())
                         + float(np.sum(np.abs(wq * q_in))))
    # No source and no applied flux (the data, no number): the identity has no load term and proves nothing about the
    # coupling, though it is still judged.
    _trivial = not any(_n.GetSolutionStepValue(KM.HEAT_FLUX) for _n in mp.Nodes) and not np.any(q_in)
    bal = (f"balance |sum(reactions)+vol+iface| = {imb_abs:.3e}, its floating-point zero {_zero:.3e}"
           + (" (trivially satisfied: no source and no applied flux)" if _trivial else ""))
    if imb_abs > _zero:
        raise SystemExit(f"CONSERVATION SELF-CHECK: imbalance {imb_abs:.3e} above its floating-point zero {_zero:.3e} "
                         f"(REL_FLOOR x the rows' sum_c |A_c||u_c| + |b_c| and the interface load's terms), a zero "
                         f"that reads the free rows as a direct solve leaves them. Nothing exported.")

    if COUPLED:
        print(f"[kratos neumann] interface n={len(T)} "
              f"q_applied=[{q_in.min():.6g},{q_in.max():.6g}] "
              f"T=[{T.min():.6g},{T.max():.6g}] {bal}")
    else:
        print(f"[kratos] {bal}")
    print(f"\nNDOF = {len(mp.Nodes)}")

    # ── EXPORT SELF-CHECK (served) ─ keep this block. A singular system leaves NaN
    #    behind ("Error zero sum"), and nothing else would stop its export.
    if not COUPLED:
        print(NO_INTERFACE)                       # the n = 1 case: nothing is exported
    elif not (np.isfinite(np.asarray(T, float)).all() and np.isfinite(np.asarray(Q, float)).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes, nothing exported. "
                         "After Kratos's 'Error zero sum' / 'Error zero in diagonal' the system is singular: "
                         "a clockwise element, a node in no element, or no held value anywhere.")

    # PER-LEVEL PERSISTENCE: this level's field, trace and flux, named by LEVEL, kept across levels
    # (exports.json is not): interpolate THESE onto your task's probe points. A dump defect must not cost
    # the solve: exports.json, the driver's proof of success, is written after these files.
    try:
        with open(f"field_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,u\n")
            from openpaso_interface import number_format   # the digits config.json declares (17 where none)
            _num = number_format(_cfg.get("print_digits"))
            for n in mp.Nodes:
                _f.write(f"{_num(n.X)},{_num(n.Y)},{_num(n.GetSolutionStepValue(KM.TEMPERATURE))}\n")
        # THE INTERFACE FILE (the contract): own trace and own outward conormal flux at the interface points
        # (config.json "interface_points", else every node of its interface cells), each from an own element containing the
        # point -- not the flux exported or received. couple / couple_levels put openpaso_interface on the path.
        from openpaso_interface import OwnElements, write_cells, write_side_interface
        _ids = {n.Id: _i for _i, n in enumerate(mp.Nodes)}
        # THE LEVEL'S CELLS (cells_level<k>.json): each element's nodes as rows of the field file. Kratos's order
        # (Triangle2D3; Quadrilateral2D9: the corners counter-clockwise, the midpoints of the edges 0-1, 1-2, 2-3,
        # 3-0, the centre) is VTK's.
        _cells = [[_ids[q.Id] for q in e.GetNodes()] for e in mp.Elements]
        write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
        if COUPLED:                               # the n = 1 case has no interface file
            _legs = [((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))]
            write_side_interface(f"interface_level{LEVEL}.csv",
                                 OwnElements([(n.X, n.Y) for n in mp.Nodes], _cells, DEGREE),
                                 [float(n.GetSolutionStepValue(KM.TEMPERATURE)) for n in mp.Nodes], _legs, _cfg,
                                 k=K)
    except Exception as _dump_exc:
        # ALL OR NONE: a part-way dump can leave a truncated, a lone or an older file that would
        # read as this level's result, so all go.
        for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
            try:
                Path(_partial).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[kratos_neumann per-level dump] level {LEVEL} dump failed: {_dump_exc!r}. The coupling "
              f"continues (exports.json is written) but this level has no field file: fix the names the dump "
              f"reads and run this level again.")

    # exports.json LAST: the driver takes its existence as proof of success (the n = 1 case writes none).
    if not COUPLED:
        return mp, nid
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": int(len(T)),
        # the coordinates of the SAME node objects the values were read from
        "coordinates": [[float(n.X), float(n.Y)] for n in _if_nodes],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 1,
        "values": [float(t) for t in T],
        "normal_fluxes": [float(q) for q in Q],
        "degree": DEGREE,
    }), indent=2))
    return mp, nid


if __name__ == "__main__":
    main()
