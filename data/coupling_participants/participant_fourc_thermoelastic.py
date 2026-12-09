"""4C as the DIRICHLET side of a THERMO-ELASTIC coupling (steady thermoelasticity, plane strain).
    imports  values        = [T, ux, uy]   per interface point
    exports  normal_fluxes = [q, qx, qy]  q = -(k grad T).n_out, (qx, qy) = -(sigma_tot.n_out)
The traction follows the heat flux's sign rule (minus the flux through n_out): the two sides' exports
cancel and the Neumann partner applies them UNCHANGED; the OUTWARD traction is MINUS (qx, qy).
TWO 4C RUNS PER ITERATION (your hole): run T, a 2-D Scalar_Transport deck with CALCFLUX_BOUNDARY
"diffusive"; run U, a Thermo_Structure_Interaction deck on a ONE-ELEMENT-THICK SOLIDSCATRA HEX8 slab
with u_z pinned in EVERY Dirichlet entry (plane strain), tsi_oneway, COUPVARIABLE Temperature,
MAT_Struct_ThermoStVenantK (alpha = beta/(3 lambda + 2 mu), INITTEMP 0), `TAG: monitor_reaction` on the
interface point conditions: the monitored reactions summed over the layers, / t_z, are int t phi_j ds; the
exported traction is that functional's density. DEGREE 2: both decks one-layer HEX27 slabs (4C's scatra
boundary flux takes no QUAD9). SERVED: handshake, the interface role (interface_conditions: the partner's T and
(ux, uy) as 4C conditions on every node layer of the interface face), finish diagnosis, recovery, self-checks,
exports. YOURS: the mesh (the 2-D box and the slab), both decks' problem, both runs.
config.json: {"level","nx","ny","degree","x0","x1","y0","y1","k","lam","mu","beta","iface":"left|right|
bottom|top","source_T","source_ux","source_uy" (as the problem states them; SRC_T, SRC_UX, SRC_UY below are their 4C
expressions),"T_outer","u_outer" (the outer data, read below),"fourc_bin","fourc_ld"}
(the interface: "iface", or "interface" / "interface_legs"; none declared is the n = 1 case, below)
"""
import atexit
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

# THE LOGS HERE WHEN THIS RUN STARTS (served): 4C's consoles are echoed below and read by the finish diagnosis only
# from a log this run wrote (_this_runs), never from an earlier attempt's (measured: one was read as 4C's own stop)
_LOGS_AT_START = {_p.name: (_s.st_mtime_ns, _s.st_size) for _p in [*Path(".").glob("*.log"), *Path(".").glob("*.txt")]
                  for _s in (_p.stat(),)}


def _this_runs(name):
    """True for a file this run wrote: not here when the script started, or written since."""
    try:
        _st = os.stat(name)
    except OSError:
        return False
    return _LOGS_AT_START.get(name) != (_st.st_mtime_ns, _st.st_size)
try:
    CFG = {**json.loads(Path("config.json").read_text()), **json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}")}
except (ValueError, TypeError) as _e:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON could not be read: {_e}")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(CFG):
    raise SystemExit(retired_stop(CFG))
# THE PROBLEM'S DATA COME FROM config.json ALONE (served): openpaso_interface.problem_data checks that config.json
# states each datum this contract reads below (the box, k, lam, mu, beta, source_T, source_ux, source_uy, T_outer,
# u_outer), and a datum it does not state stops it here, naming the key (a domain stated by "regions" stops it too).
# A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
# EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their shape;
# on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that code's
# functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region by the
# point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    print(problem_data(CFG, numbers=("lam", "mu"), need=("box", "k", "lam", "mu", "beta", "source_T", "body_force",
                                                          "T_outer", "u_outer"), kinematics=("small_strain",))["said"])
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
NX, NY = int(CFG["nx"]), int(CFG["ny"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(CFG)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"degree {DEGREE}: served are 1 (HEX8 slab) and 2 (HEX27 slab)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(CFG)
X0, X1, Y0, Y1 = (float(CFG["x0"]), float(CFG["x1"]),
                  float(CFG["y0"]), float(CFG["y1"]))
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(CFG.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares


def _distinct(vals):
    """The distinct values of `vals`, sorted, at the identity TOL."""
    out = []
    for v in sorted(float(x) for x in vals):
        if not out or v - out[-1] > TOL:
            out.append(v)
    return out


def _at_identity(P, Q):
    """For each point of P the rows of Q within TOL of it in every coordinate (Q on the TOL grid, the 3^d cells
    around each point searched: no copy is lost at a cell's edge, as a rounding to decimals loses it)."""
    import itertools
    P, Q = np.asarray(P, float).reshape(len(P), -1), np.asarray(Q, float).reshape(len(Q), -1)
    grid = {}
    for j, k in enumerate(map(tuple, np.floor(Q / TOL).astype(np.int64))):
        grid.setdefault(k, []).append(j)
    offs = [np.array(o) for o in itertools.product((-1, 0, 1), repeat=Q.shape[1])]
    return [[j for o in offs for j in grid.get(tuple(k + o), ()) if np.all(np.abs(Q[j] - p) <= TOL)]
            for p, k in zip(P, np.floor(P / TOL).astype(np.int64))]


def _area(p):
    """The polygon's signed area (shoelace) and its zero: gamma_(n+1) of half its terms' magnitudes (Higham 2002,
    Lemma 3.1; u = 2^-53)."""
    n, u = len(p), 2.0 ** -53
    tt = [(p[q][0] * p[(q + 1) % n][1], p[(q + 1) % n][0] * p[q][1]) for q in range(n)]
    return 0.5 * sum(a - b for a, b in tt), 0.5 * (n + 1) * u / (1 - (n + 1) * u) * sum(abs(a) + abs(b) for a, b in tt)
from openpaso_interface import declared_k        # the one rule for k (one number here; this file has no K of its own)
try:
    KV, _k_note = declared_k(CFG)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
if _k_note:
    print(_k_note)
elif KV is None:
    raise SystemExit("PROBLEM DATA: config.json states no \"k\", and this contract has no constant of its own. Nothing "
                     "was solved")
LAM, MU, BETA = float(CFG["lam"]), float(CFG["mu"]), float(CFG["beta"])
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" or "iface" (a face of the box config.json states) names it,
#    and openPASO's checks judge the same declaration (openpaso_interface.interface_geometry, the one reader). This
#    contract couples on one whole edge of its box (box_edge): IF, its name left|right|bottom|top.
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side. Your decks then hold the outer edges the outer data hold and carry no interface
#    condition.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(CFG)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IF = None                                              # the interface edge's name: a coupled side's
if COUPLED:
    try:
        _ax_if, _at_if = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), CFG.get("print_digits"))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IF = (("left", "right") if _ax_if == 0 else ("bottom", "top"))[_at_if == (X1, Y1)[_ax_if]]
# ── THE OUTER DATA (served) ─ keep this block. config.json "T_outer" and "u_outer" in the problem file's form: a number
#    or an expression in x and y (u: [u_x, u_y]) holds every outer edge of this side, its box's edges less the
#    interface; per edge {"left": .., "bottom": null, ..}, null a natural edge. openpaso_interface.outer_data is the one
#    reader: OUTER_T and OUTER_U map each outer edge (left, right, bottom, top) to a function of (x, y) (OUTER_U's
#    returns (u_x, u_y)), or to None where it is natural; no outer data, or an edge the per-edge data do not name,
#    stops this script. Your decks hold exactly the edges each holds, each at its data. The recovery below reads the
#    interface's two ends as outer nodes: the edges the interface ends on are held by both fields' data.
from openpaso_interface import box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, CFG.get("print_digits"))
try:
    OUTER_T = outer_data(CFG.get("T_outer"), OUTER_PIECES, key="T_outer", interface=_ON_GAMMA)
    OUTER_U = outer_data(CFG.get("u_outer"), OUTER_PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: T " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER_T.items())
      + "; u " + "; ".join(f"{_p} " + ("traction free" if _g is None else "held") for _p, _g in OUTER_U.items()))
_ENDS = (("bottom", "top") if IF in ("left", "right") else ("left", "right")) if COUPLED else ()
if any(OUTER_T.get(_p) is None or OUTER_U.get(_p) is None for _p in _ENDS):
    raise SystemExit(f"OUTER DATA: the outer data state an edge the interface ends on ({', '.join(_ENDS)}) natural for T "
                     f"or u; this contract recovers the interface's interior nodes and holds its two ends by the outer "
                     f"data, so it serves held ends only. Nothing was solved")
SIDE = CFG.get("side", "dirichlet")
if COUPLED and SIDE != "dirichlet":
    raise SystemExit("this contract is the DIRICHLET role (T, ux, uy in; q, qx, qy out); 4C on the "
                     "NEUMANN side is not served: give that role to the partner code.")
# 4C takes E, nu, alpha; the config gives Lame parameters and beta (exact conversions)
E_MOD = MU * (3.0 * LAM + 2.0 * MU) / (LAM + MU)
NU = LAM / (2.0 * (LAM + MU))
ALPHA = BETA / (3.0 * LAM + 2.0 * MU)
# SOURCES AS 4C EXPRESSION STRINGS ('^', lowercase pi, x, y; "0.0" = none): they reach the solve only
# through FUNCT blocks in YOUR decks.
SRC_T, SRC_UX, SRC_UY = (str(CFG[_k]).replace("**", "^") for _k in ("source_T", "source_ux", "source_uy"))

# stale reaction files of an earlier run would be SUMMED into this run's tractions (measured)
for _old in glob.glob("*_monitor_dbc.yaml"):
    try:
        os.remove(_old)
    except OSError:
        pass
# ---- the partner's interface samples, mapped onto THIS side (handshake) ----
imp = {}
if COUPLED and Path("imports.json").is_file():          # the n = 1 case reads no imports
    imp = json.loads(Path("imports.json").read_text() or "{}")


def partner_values(x, y):
    """The partner's (T, ux, uy) at THIS side's interface node (x, y), each
    component interpolated on its own along the interface (the driver does not
    interpolate between the two meshes; one np.interp over a flattened (N, 3)
    array interleaves the components -- right length, every number wrong).
    Empty on iteration 1: fall back to (0, 0, 0)."""
    y_or_x = float((x, y)[1 if IF in ("left", "right") else 0])     # the coordinate along the interface
    for _n, d in imp.items():
        co = d.get("coordinates") or []
        va = d.get("values") or []
        if not (co and va and len(va) == len(co)):
            continue
        va = np.asarray(va, float)
        if va.ndim == 1:
            va = va.reshape(-1, 1)
        if va.shape[1] < 3:
            continue
        ax = 1 if IF in ("left", "right") else 0
        s = np.asarray([c[ax] for c in co], float)
        t = float(y_or_x)
        # the partner's own field on its exports.json "cells", at this one point (one beyond them is refused)
        from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
        return tuple(float(v) for v in apply_trace([t], s.tolist(), va.tolist(), DEGREE, d.get("degree"),
                                                   essential=True, cells=None, src_cells=d.get("cells"))[0][:3])
    return (0.0, 0.0, 0.0)


# ── THE INTERFACE ROLE (served): the partner's data on THIS side's interface nodes, as 4C conditions ──
#    interface_conditions(sections, mesh) adds them to `sections`, the dict of 4C sections your hole builds for one
#    deck's build_deck, on `mesh`, the BoxMesh box_mesh makes of that deck's box (X0..X1 x Y0..Y1, NX x NY cells of
#    the declared degree; a slab: z=(0, TZ), counts=(NX, NY, 1)). The deck is the one your sections' PROBLEMTYPE
#    names. Deck T (Scalar_Transport): one DESIGN POINT DIRICH entry per interface node, VAL the partner's T there.
#    Deck U (Thermo_Structure_Interaction): per interface node one DESIGN POINT THERMO DIRICH entry, the partner's T,
#    and one DESIGN POINT DIRICH entry, ONOFF [1, 1, 1], VAL [the partner's ux, uy, 0] (u_z held: plane strain), TAG
#    monitor_reaction (the reactions the recovery below reads). A slab takes them on every node layer of its
#    interface face (two at degree 1, three at degree 2). The interface's two ends lie on outer edges the outer data
#    hold (served above): their nodes keep your outer value and take no entry. Each entry names the per-node point set
#    IF_SIDE#k of the interface side (added to the mesh where box_mesh made none), and build_deck(sections,
#    mesh=mesh) writes their topology. The n = 1 case has no interface: nothing is added. Every served contract serves
#    its interface role this way; the problem itself stays in your sections. Returns sections.
from openpaso_fourc_deck import box_mesh, build_deck   # the deck module: THE DECK ROUTE in the banner below
IF_SIDE = {"left": "xmin", "right": "xmax", "bottom": "ymin", "top": "ymax"}.get(IF)   # the interface's side of the box


def interface_conditions(sections, mesh):
    if not COUPLED:                        # the n = 1 case: no interface
        return sections
    from openpaso_fourc_deck import BoxMesh, interface_entries
    if not isinstance(sections, dict):
        sys.exit(f"interface_conditions(sections, mesh): sections is the dict of 4C sections your hole builds for "
                 f"build_deck (section name -> a mapping of keys or a list of mappings), got {type(sections).__name__}")
    if not isinstance(mesh, BoxMesh):
        sys.exit(f"interface_conditions(sections, mesh): mesh is the BoxMesh box_mesh(...) returns for this deck's "
                 f"box, got {type(mesh).__name__}")
    _pt = sections.get("PROBLEM TYPE")
    _deck = _pt.get("PROBLEMTYPE") if isinstance(_pt, dict) else None
    if _deck not in ("Scalar_Transport", "Thermo_Structure_Interaction"):
        sys.exit(f"interface_conditions(sections, mesh): the deck is the one sections['PROBLEM TYPE']['PROBLEMTYPE'] "
                 f"names, Scalar_Transport (deck T) or Thermo_Structure_Interaction (deck U); got {_deck!r}")
    _b = [float(v) for b in mesh.bounds[:2] for v in b]
    _slab = mesh.dim == 3 and len(mesh.counts) == 3 and mesh.counts[2] == 1
    if (list(mesh.counts[:2]) != [NX, NY] or mesh.degree != DEGREE or (mesh.dim == 3 and not _slab)
            or (_deck == "Thermo_Structure_Interaction" and not _slab)
            or max(abs(a - b) for a, b in zip(_b, (X0, X1, Y0, Y1))) > TOL):
        sys.exit(f"INTERFACE ROLE: the mesh is a {mesh.dim}-D box {mesh.bounds} of {list(mesh.counts)} cells of degree "
                 f"{mesh.degree}, and this side's is [[{X0:g}, {X1:g}], [{Y0:g}, {Y1:g}]] of [{NX}, {NY}] cells of "
                 f"degree {DEGREE} (config.json), deck U a one-layer slab: make it with box_mesh(x=(X0, X1), y=(Y0, "
                 f"Y1), counts=(NX, NY), ...) or, the slab, box_mesh(x=(X0, X1), y=(Y0, Y1), z=(0, TZ), counts=(NX, "
                 f"NY, 1), element=<your element line, its cell of degree {DEGREE}>)")
    _keep = (0, -1)                        # both ends lie on held outer edges (the outer-data check above)
    if _deck == "Scalar_Transport":
        _add = interface_entries(mesh, IF_SIDE, "dirichlet", lambda x, y: partner_values(x, y)[0], _keep)
    else:
        _add = {**interface_entries(mesh, IF_SIDE, "dirichlet", lambda x, y: partner_values(x, y)[0], _keep,
                                    section="DESIGN POINT THERMO DIRICH CONDITIONS"),
                **interface_entries(mesh, IF_SIDE, "dirichlet", lambda x, y: (*partner_values(x, y)[1:], 0.0), _keep,
                                    tag="monitor_reaction")}
    for _sec, _en in _add.items():
        if sections.get(_sec) is not None and not isinstance(sections[_sec], list):
            sys.exit(f"interface_conditions: sections['{_sec}'] is {type(sections[_sec]).__name__}; a condition "
                     f"section is a list of entries, and the interface entries are added to it")
        sections[_sec] = list(sections.get(_sec) or []) + _en
    return sections


# ── DID 4C FINISH? (served: when a run leaves no output, name the cause) ─
def why_4c_did_not_finish(tag=""):
    """When a run leaves no usable output: 4C's own error line, then the measured deck defects."""
    _why = []
    try:
        _mine = globals().get("_this_runs") or (lambda _f: True)   # guarded: a copy without the snapshot reads every log
        for _lg in [_f for _f in sorted(glob.glob("*.log")) + sorted(glob.glob("*.txt")) if _mine(_f)]:
            try:
                _lines = open(_lg, errors="ignore").read().splitlines()
            except OSError:
                continue
            _hit = False
            for _i, _ln in enumerate(_lines):
                # 4C's own stop: PROC 0 ERROR, or the YAML reader's `ERROR:` line, up to the stack frames
                if "PROC 0 ERROR" in _ln or _ln.startswith("ERROR:"):
                    _said = [_ln.strip()] if _ln.startswith("ERROR:") else []
                    for l in _lines[_i + 1:_i + 16]:
                        if not l.strip():
                            continue
                        if re.match(r"\s*\d+#\s", l) or set(l.strip()) <= set("=-"):
                            break
                        if "MPI_ABORT" not in l:
                            _said.append(l.strip())
                    _why.append(f"4C said ({_lg}): " + " | ".join(_said[:8]))
                    _hit = True
                    break
            if not _hit:   # no 4C error line: what 4C printed
                for _i, _ln in enumerate(_lines):
                    if "*** Process received signal ***" in _ln:
                        _sig = next((l.split("Signal:", 1)[1].strip() for l in _lines[_i:_i + 4] if "Signal:" in l), "a signal")
                        _bef = [l.strip() for l in _lines[max(0, _i - 16):_i] if l.strip() and not set(l.strip()) <= set("+-|=")]
                        _w = [k for k, l in enumerate(_bef) if "what():" in l]
                        _why.append(f"4C ended on the signal {_sig}, its exit status, with no 4C error line ({_lg}); the last "
                                    "lines it printed: " + " | ".join(_bef[_w[-1] if _w else -3:][:6]))
                        break
        for _deck in sorted(glob.glob("*.4C.yaml")) or sorted(glob.glob("*.yaml")):
            _txt = open(_deck, errors="ignore").read()
            _secs = re.findall(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", _txt, re.M)
            _dup = sorted({x for x in _secs if _secs.count(x) > 1})
            if _dup:
                _why.append(f"{_deck}: section(s) written twice: " + ", ".join(_dup))
            # section names and materials: check_input(solver='fourc', input_path=<deck>)
            if "Thermo_Structure_Interaction" in _txt:
                if "CLONING MATERIAL MAP" not in _txt:
                    _why.append(f"{_deck}: TSI needs a CLONING MATERIAL MAP (structure material -> MAT_Fourier)")
                if "COUPVARIABLE" not in _txt or "Temperature" not in _txt.split("COUPVARIABLE", 1)[-1][:40]:
                    _why.append(f"{_deck}: TSI DYNAMIC/PARTITIONED needs COUPVARIABLE \"Temperature\" (the default gives zero thermal strain)")
                if re.search(r"\b(WALL|SOLID) QUAD4\b|\bTRI3\b", _txt):
                    _why.append(f"{_deck}: 4C has no 2-D thermo-elastic element; use the one-layer SOLIDSCATRA HEX8 (HEX27) slab")
                if "monitor_reaction" in _txt and "IO/MONITOR STRUCTURE DBC" not in _txt:
                    _why.append(f"{_deck}: TAG: monitor_reaction writes nothing without an IO/MONITOR STRUCTURE DBC section")
                if "DESIGN VOL THERMO DIRICH" in _txt:
                    _why.append(f"{_deck}: DESIGN VOL THERMO DIRICH imposes the temperature volume-wide; use SURF (outer) and POINT (interface) THERMO DIRICH")
                if "IO/RUNTIME VTK OUTPUT/STRUCTURE" not in _txt or not re.search(r"DISPLACEMENT:\s*true", _txt, re.I):
                    _why.append(f"{_deck}: no structure VTU without `IO/RUNTIME VTK OUTPUT` and `IO/RUNTIME VTK OUTPUT/STRUCTURE` (OUTPUT_STRUCTURE, DISPLACEMENT true)")
                if "THERMAL DYNAMIC/RUNTIME VTK OUTPUT" not in _txt or not re.search(r"TEMPERATURE:\s*true", _txt, re.I):
                    _why.append(f"{_deck}: no thermo VTU without `THERMAL DYNAMIC/RUNTIME VTK OUTPUT` (OUTPUT_THERMO, TEMPERATURE true)")
                for _b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", _txt, flags=re.M):   # a T value in the structural family: '1 DOFs given but 3 expected'
                    _hd = _b.split(":", 1)[0].strip()
                    if re.fullmatch(r"DESIGN (POINT|LINE|SURF|VOL) DIRICH CONDITIONS", _hd) and re.search(r"\bNUMDOF:\s*1\b", _b):
                        _why.append(f"{_deck}: {_hd} has an entry with NUMDOF 1 -- it carries 3 displacement dofs; a temperature belongs in DESIGN {_hd.split()[1]} THERMO DIRICH CONDITIONS")
            if "Scalar_Transport" in _txt:
                if "THERMAL DYNAMIC:" in _txt and "SCALAR TRANSPORT DYNAMIC:" not in _txt:
                    _why.append(f"{_deck}: Scalar_Transport needs `SCALAR TRANSPORT DYNAMIC`, not `THERMAL DYNAMIC`")
                if "CALCFLUX_BOUNDARY" not in _txt or "FLUX CALC" not in _txt:
                    _why.append(f"{_deck}: needs CALCFLUX_BOUNDARY \"diffusive\" AND a `SCATRA FLUX CALC LINE` (slab: SURF) entry on the interface")
                if re.search(r"^IO:\s*$", _txt, re.M):
                    _why.append(f"{_deck}: an `IO:` section in a Scalar_Transport deck is rejected; the VTU appears without it")
            _badkw = sorted({w for w in re.findall(r'"NODE\s+\d+\s+(D[A-Z]+)\s+\d+"', _txt) if w not in ("DNODE", "DLINE", "DSURFACE", "DVOL")})
            if _badkw:
                _why.append(f"{_deck}: topology entries use {', '.join(_badkw)} -- the entity words are DNODE, DLINE, DSURFACE, DVOL (anything else is silently dropped); `DSURF-NODE TOPOLOGY` takes `NODE <n> DSURFACE <id>`")
            _topo = set(re.findall(r"\b(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)", _txt))
            for _b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", _txt, flags=re.M):
                _head = _b.split(":", 1)[0].strip()
                _kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", _head) if _head.endswith("CONDITIONS") else None
                if _kw:   # every condition family with a geometry word (SCATRA FLUX CALC LINE CONDITIONS too)
                    _kind = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[_kw.group(1)]
                    _missing = sorted({x for x in re.findall(r"\bE:\s*(\d+)", _b) if (_kind, x) not in _topo}, key=int)
                    if _missing:
                        _why.append(f"{_deck}: {_head} names E id(s) {', '.join(_missing[:6])} that no *-NODE TOPOLOGY section defines -- E is the entity id of `NODE <n> DNODE <E>`, not a node number")
                    for x in re.findall(r"\bE:\s*(\d+)", _b) if "FLUX CALC" in _head else ():   # its area
                        _s = {int(n) for n in re.findall(rf'"NODE\s+(\d+)\s+{_kind}\s+{x}"', _txt)}
                        _c = [len(_s.intersection(map(int, v.split()[:{"T": 3, "Q": 4}.get(t, 8)]))) >= 2 + 2 * (t == "H")
                              for t, v in re.findall(r'"\s*\d+\s+\w+\s+([TQH])\w+\d\s+((?:\d+\s+)+)', _txt)]
                        if _c and not any(_c):
                            _why.append(f"{_deck}: {_head} E {x} holds no element edge (a slab: face): its area is ZERO, "
                                        "and 4C's flux table divides by it (a floating point exception, measured)")
    except Exception as _e:                # noqa: BLE001
        _why.append(f"(diagnosis failed: {_e!r})")
    if not _why:
        _why.append("no 4C error line in any log this run wrote -- run it line-buffered (stdbuf -oL -eL), its console in a log")
    _why.append("check_input(solver='fourc', input_path=<deck>) names in one call what its setup checks see: section "
                "and material names and parameters against the grammar, list lengths 4C takes from another parameter, "
                "condition ids without topology")
    return f"4C DID NOT FINISH{(' (' + tag + ')') if tag else ''} -- " + "; ".join(_why)


_RAN = []   # a process started on a deck file: none means 4C never ran
def _started_on_a_deck(e, a, _s=__import__("re").search):
    """Python's audit events that start a process, read with the command they start: subprocess, os.system and
    os.posix_spawn carry it; os.spawn* and pty.spawn fork first, and their frame above the fork holds it. A fork alone
    starts nothing of 4C's (multiprocessing forks too)."""
    if e in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn"):
        _cmd = a[:3] if e == "os.spawn" else a[:2]
    elif e in ("os.fork", "os.forkpty"):
        _f, _cmd = sys._getframe(1), None
        while _f is not None and _cmd is None:
            if _f.f_code.co_name in ("_spawnvef", "spawn") and _f.f_globals.get("__name__") in ("os", "pty"):
                _cmd = [_f.f_locals.get(_k) for _k in ("file", "args", "argv")]
            _f = _f.f_back
    else:
        return
    if _cmd is not None and _s(r"\.(ya?ml|json|dat)\b", str(_cmd)):
        _RAN.append(e)
sys.addaudithook(_started_on_a_deck)


_DONE = []   # the n = 1 case writes no exports.json: its end is marked here


def _is_4c_console(text):
    """A 4C console: the framed banner a 4C run prints once it has its arguments (a line '4C' framed in '*', with its
    version and git SHA1 lines, then 'Trilinos Version:'), or 4C's own error line, 'PROC <n> ERROR in <one of 4C's
    4C_* source files>, line <n>', which a run stopped on its arguments prints without the banner. A log that only
    mentions 4C is none."""
    return "Trilinos Version:" in text or ("git SHA1" in text and any(
        _ln.strip()[:1] == "*" and _ln.strip().strip("*").strip() == "4C" for _ln in text.splitlines())) or bool(
        __import__("re").search(r"PROC \d+ ERROR in \S*4C_\w+\.[ch]pp, line \d+", text))


def _consoles_of_this_run():
    """[(log, finished)] for each 4C console this run wrote: finished where it says 'finished normally' and carries no
    4C stop line. The consoles are what 4C itself says about its finish (its initial VTU is written before it solves).
    The verdict is per console: a log holding two runs, one of them stopped, is not finished; a run whose console went
    to no log is not seen, so what is said names the consoles it read."""
    _out, _mine = [], globals().get("_this_runs") or (lambda _f: True)
    for _lg in sorted(glob.glob("*.log")):
        if _lg.startswith("participant_output") or not _mine(_lg):     # the coupling tool's own captures
            continue
        try:
            _t = Path(_lg).read_text(errors="ignore")
        except OSError:
            continue
        if _is_4c_console(_t):
            _out.append((_lg, "finished normally" in _t and not any(
                _w in _t for _w in ("PROC 0 ERROR", "MPI_ABORT", "Process received signal"))))
    return _out


def _diagnose_at_exit():
    if Path("exports.json").is_file() or _DONE:
        return
    if _RAN:
        # 4C DID NOT FINISH is said only where a console this run wrote shows no finish
        _cons, _py = _consoles_of_this_run(), getattr(sys, "last_value", None) is not None
        if _cons and all(_f for _, _f in _cons):
            print(f"4C FINISHED (its console{'s' if len(_cons) > 1 else ''} {', '.join(_n for _n, _ in _cons)} "
                  f"say{'' if len(_cons) > 1 else 's'} 'finished normally'): this script stopped after it, "
                  + ("on the Python error above (the traceback names the line)" if _py else "on the message above"),
                  file=sys.stderr, flush=True)
        elif not _cons:
            print("4C WAS STARTED ON A DECK, AND NO LOG THIS RUN WROTE HOLDS ITS CONSOLE, so nothing here says whether "
                  "it finished: run each deck line-buffered with its console in a log (stdbuf -oL -eL <bin> <deck> "
                  "<prefix> > <deck>.log 2>&1)" + ("; this script stopped on the Python error above (the traceback "
                                                   "names the line)" if _py else ""), file=sys.stderr, flush=True)
        else:
            print(why_4c_did_not_finish(), file=sys.stderr, flush=True)
    elif getattr(sys, "last_value", None) is not None:
        print("STOPPED ON A PYTHON ERROR before this script started 4C: the traceback above names the line",
              file=sys.stderr, flush=True)


atexit.register(_diagnose_at_exit)

# ── HOLE 1 OF 1 (yours): the mesh, the two decks and the two runs. openPASO serves the
#    handshake and the interface role above and the recovery below; what 4C solves is YOUR deck. Make this
#    subdomain's box (NX x NY cells on [X0, X1] x [Y0, Y1]) and, for deck U, the one-element-thick slab (node layers
#    up to z = TZ). Write deck T (Scalar_Transport, 2-D (degree 2: a slab); 4C's boundary flux on the interface side,
#    which the recovery reads: CALCFLUX_BOUNDARY "diffusive" and a SCATRA FLUX CALC LINE (slab: SURF) entry; its
#    Dirichlet data go in DESIGN LINE / SURF / POINT DIRICH CONDITIONS -- the scalar field never reads THERMO DIRICH)
#    and deck U (the TSI slab, its IO/MONITOR STRUCTURE DBC writing the monitored reactions: INTERVAL_STEPS 1,
#    FILE_TYPE yaml, WRITE_CONDITION_INFORMATION true -- 4C's default INTERVAL_STEPS -1 writes no monitor file,
#    measured), each for the problem you were given, then hand each deck's sections to
#    interface_conditions(sections, mesh) (above): it adds the partner's T, and on deck U (ux, uy), on every node layer
#    of the interface face, the two ends keeping your outer data (OUTER_T, OUTER_U). Deck U has
#    u_z pinned in EVERY Dirichlet entry -- the role's ONOFF [1, 1, 1] with VAL [ux, uy, 0], yours [*OUTER_U[edge](x,
#    y), 0] on the outer nodes: 4C applies VOL, SURF, LINE, POINT in that order and an entry's ONOFF 0 FREES that dof
#    on its nodes
#    (THE DECKS' SECTIONS AND KEYS ARE IN THE FILES fourc_deck_skeleton_scalar_transport.txt (deck T) AND
#    fourc_deck_skeleton_tsi_slab.txt (deck U) BESIDE THIS SCRIPT, every number in them a placeholder: read them
#    before you write a deck. The grammar in full is `4C -p`; the measured traps are in
#    write_participant_contract's reply for this file; check_input(solver='fourc', input_path=<deck>) names
#    every defect).
#    THE DECK ROUTE: the served deck module, box_mesh and build_deck (imported above, with the interface role).
#      mesh = box_mesh(x=(X0, X1), y=(Y0, Y1), z=(0, TZ), counts=(NX, NY, 1), element={"section": "<NAME> ELEMENTS",
#                      "type": "<ELEMENT TYPE>", "cell": <the cell>, "params": {<the element line's keywords>}},
#                      point_sets=[<the interface side>])
#    makes the slab in the cell your element line names (HEX8 at degree 1, HEX27 at degree 2; a 2-D deck: counts=(NX,
#    NY), QUAD4), in 4C's node order, its z = 0 layer numbered as the 2-D box of the same counts and degree (your
#    nodes: the (x, y) of its first (DEGREE*NX + 1)*(DEGREE*NY + 1) nodes), with its node sets named by the box: xmin,
#    xmax, ymin, ymax, zmin, zmax (its sides; the interface side is xmin, xmax, ymin or ymax as IF is left, right,
#    bottom or top), the edges where two meet (<side>_zmin is the interface side's z = 0 edge, its node ids in order
#    along it: without its two ends, your interior), the corners, domain, and <side>#1, <side>#2, ... one point set per
#    node of the side point_sets names, every layer (mesh.point_sets_of(<side>) lists them with their coordinates).
#    ITS READERS: mesh.nodes [(x, y[, z]), ...] (node id = index + 1), mesh.elements, mesh.ids_of(<set>) (its node ids in
#    order along it), mesh.nodes_of(<set>) [(id, coordinates), ...], mesh.point_sets_of(<side>), mesh.node_id(i, j, k).
#    build_deck(sections, mesh=mesh) takes your sections as a dict, section name -> a mapping of keys or a list of
#    mappings, never lines of deck text ({"<CONDITION SECTION>": [{"E": "<set name>", "NUMDOF": <n>, "ONOFF": [..],
#    "VAL": [..], "FUNCT": [..]}]}), writes NODE COORDS, the element lines and the topology of every set a condition
#    names (it numbers the design entities itself), checks the deck against this binary's grammar, and returns its
#    text for your deck file. The sections it takes are the ones interface_conditions(sections, mesh) returns (the
#    interface role, above). Run each deck line-buffered with its console in a log
#    (stdbuf -oL -eL <bin> <deck> <prefix> > <deck>.log 2>&1; <bin> is config.json "fourc_bin", env FOURC_BIN where
#    it states none); on a non-zero exit FALL THROUGH, the served check reads the log.
# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE, IF (the interface's side), SIDE, KV, LAM, MU, BETA, SRC_T, SRC_UX
#   and SRC_UY, OUTER_T and OUTER_U, interface_conditions and THE DECK ROUTE above.
# Leaves:
#   `nodes`  a list of the (x, y) of every node of the 2-D layout, the node of deck id k at index k minus one, on the
#     slab's z = 0 layer: the recovery reads 4C's outputs at these points.
#   `interior`  a list of the deck ids of the interface nodes without its two ends, in order along it: the recovery
#     exports at them.
#   `TZ`  the slab's thickness, a number (one well-shaped layer: HEX8, or HEX27 at degree 2): the recovery divides the
#     monitored reactions by it.
#   `OUT_T`  the output prefix of run T, a string: the recovery reads its VTU files.
#   `OUT_U`  the output prefix of run U, a string: the recovery reads its VTU files and its monitor file.
#   `DECK_U`  the file name you wrote deck U to, a string: the served check reads that deck.
# The lines after it stop when nodes or interior is not what these Leaves lines say, when a deck puts conditions on
# entity ids that no topology section defines, when a
# Scalar_Transport deck holds its Dirichlet data only in THERMO DIRICH families, when a deck element has zero or
# negative area, when a deck's table row is not a quoted YAML string, when a deck holds every node of a field with
# Dirichlet conditions, when a deck defines a section more than once, when a deck element is not a well-formed one-layer
# HEX8, when a node is held or free otherwise than the data say, when run T or run U left no VTU file, when a VTU field
# has no node at a point of nodes, when run T wrote no flux_boundary field, when a value of the solved field is not
# finite, when the slab's u_z exceeds the floating-point zero of its in-plane displacement at a node, when run U wrote
# no monitor_dbc.yaml file, when an interface node has no reaction file, when deck U's slab cells on the interface line
# are not of the declared degree, when an exported flux is not finite, when the exported fluxes are the partner's array
# negated, bit for bit, when the exported traction is exactly zero while the displacement is not, when the exported heat
# flux is exactly zero at every interface node while T varies, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
nodes = interior = TZ = OUT_T = OUT_U = DECK_U = None     # your mesh, decks and runs define these six
raise SystemExit("the mesh-decks-and-runs hole above the recovery is not filled")
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
# THE Leaves LINES, CHECKED (served)
_a, _in = int(IF in ("bottom", "top")), list(interior if interior is not None else [])
_n2 = (DEGREE * NX + 1) * (DEGREE * NY + 1)
_ix = sorted((k for k in range(1, len(nodes) + 1) if COUPLED and abs(nodes[k - 1][_a] - (X0, Y0, X1, Y1)[_a + 2 * (IF in (
    "right", "top"))]) <= TOL), key=lambda k: nodes[k - 1][1 - _a])[1:-1]
if len(nodes) != _n2 or COUPLED and _in != _ix:
    raise SystemExit(f"LEAVES: nodes holds {len(nodes)} points (the 2-D layout: {_n2}), interior {len(_in)} ids (the "
                     f"interface without its ends: {DEGREE * (NX, NY)[1 - _a] - 1}). The Leaves lines:\n" + "".join(
                         re.findall(r"^#   `(?:nodes|interior)`.*\n(?:#     .*\n)*", Path(__file__).read_text(), re.M)))


# ── RECOVERY FROM 4C's OWN OUTPUTS (served): boundary flux VTU, displacement VTU, reaction yaml ──
import meshio  # noqa: E402

# ── 4C's OWN CONSOLE, ECHOED (served): this script's stdout is the level's run log
_is4c = globals().get("_is_4c_console") or (lambda _t: "Trilinos Version:" in _t)   # 4C's banner (guarded: a copy)
for _lg in sorted(glob.glob("*.log")):
    if _lg.startswith("participant_output"):                         # the coupling tool's own captures
        continue
    if not _this_runs(_lg):                                          # as it was when this run started: not this run's
        continue
    try:
        _txt = Path(_lg).read_text(errors="ignore")
    except OSError:
        continue
    if "── 4C console" in _txt:                                      # an earlier echo, not a deck console
        continue
    if _is4c(_txt):
        print(f"── 4C console {_lg} ──")
        print(_txt if len(_txt) < 60000 else _txt[-60000:])

# ── YOUR DECKS, CHECKED BEFORE ANYTHING IS READ (served): each stop says what 4C does with its defect
for _dk in sorted(glob.glob("*.4C.yaml")) or [p for p in sorted(glob.glob("*.yaml")) if "monitor_dbc" not in p]:
    _txt = Path(_dk).read_text(errors="ignore")
    _topo = set(re.findall(r"\b(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)", _txt))
    _lost = []
    for _b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", _txt, flags=re.M):
        _head = _b.split(":", 1)[0].strip()
        _kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", _head) if _head.endswith("CONDITIONS") else None
        if _kw:
            _kind = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[_kw.group(1)]
            _lost += [f"{_head} E {x}" for x in re.findall(r"\bE:\s*(\d+)", _b) if (_kind, x) not in _topo]
    if _lost:
        raise SystemExit(f"DECK CHECK: {_dk} puts conditions on E ids that no *-NODE TOPOLOGY section defines "
                         f"({'; '.join(_lost[:6])}): 4C dropped them silently and solved a different problem. E is the "
                         f"entity id of `NODE <n> DNODE <E>`, not a node number; add those topology entries.")
    # Dirichlet data in THERMO DIRICH alone in a Scalar_Transport deck (measured)
    if ("SCALAR TRANSPORT DYNAMIC" in _txt
            and re.search(r"^DESIGN (POINT|LINE|SURF|VOL) THERMO DIRICH CONDITIONS:", _txt, re.M)
            and not re.search(r"^DESIGN (POINT|LINE|SURF|VOL) DIRICH CONDITIONS:", _txt, re.M)):
        raise SystemExit(f"DECK CHECK: {_dk} is a Scalar_Transport deck whose Dirichlet data sit only in THERMO DIRICH "
                         f"families, which the scalar field never reads (a singular solve, a uniform ~1e13 field, rc 0). Put "
                         f"deck T's data in DESIGN LINE / POINT DIRICH CONDITIONS (NUMDOF 1); THERMO DIRICH is deck U's.")
    # twisted or clockwise 2-D elements (zero/negative area from the deck's own coordinates) solve nothing
    _cxy = {int(n): (float(x), float(y)) for n, x, y in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+\S+"', _txt)}
    _twist = []
    for _e, _k, _ids in re.findall(r'"\s*(\d+)\s+\w+\s+(QUAD4|TRI3)\s+((?:\d+\s+)+)', _txt):
        _nn = [int(i) for i in _ids.split()][:4 if _k == "QUAD4" else 3]
        if len(_nn) >= 3 and all(i in _cxy for i in _nn):
            _p = [_cxy[i] for i in _nn]
            if _area(_p)[0] <= _area(_p)[1]:
                _twist.append((_e, _nn))
    if _twist:
        raise SystemExit(f"DECK CHECK: {_dk} has {len(_twist)} element(s) with zero or negative area (first: element {_twist[0][0]} "
                         f"nodes {' '.join(map(str, _twist[0][1]))}): corner nodes run counter-clockwise.")
    # table rows that are not quoted strings, the form the checks below read (4C reads either, measured)
    _unq = [(_b.split(":", 1)[0].strip(), _r.strip()) for _b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", _txt, flags=re.M)
            if (_b.split(":", 1)[0].strip().endswith((" ELEMENTS", "-NODE TOPOLOGY")) or _b.split(":", 1)[0].strip() == "NODE COORDS")
            for _r in re.findall(r"^\s*-\s+([^\"'\n][^\n]*)$", _b, re.M) if re.match(r"(\d+\s+\w|NODE\s+\d+)", _r)]
    if _unq:
        raise SystemExit(f"DECK CHECK: {_dk} has {len(_unq)} table row(s) that are not quoted YAML strings (first, in {_unq[0][0]}: "
                         f"`- {_unq[0][1][:60]}`): every table row is ONE quoted string, `- \"...\"`, the form this contract's checks "
                         f"of the deck read.")
    # Dirichlet on EVERY node of a field (measured)
    _nodes = {int(a) for a in re.findall(r'"NODE\s+(\d+)\s+COORD\b', _txt)}
    _tp = {}
    for _n, _k, _e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', _txt):
        _tp.setdefault((_k, int(_e)), set()).add(int(_n))
    _cov = {}
    for _b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", _txt, flags=re.M):
        _head = _b.split(":", 1)[0].strip()
        _kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", _head) if ("DIRICH" in _head and _head.endswith("CONDITIONS")) else None
        if not _kw:
            continue
        _fam = "temperature" if ("THERMO" in _head or "TRANSPORT" in _head or "Scalar_Transport" in _txt) else "displacement"
        for _en in re.split(r"^\s*-\s", _b, flags=re.M)[1:]:
            _e = re.search(r"\bE:\s*(\d+)", _en); _on = re.search(r"ONOFF:\s*\[([^\]]*)\]", _en)
            _fl = [x.strip() for x in _on.group(1).split(",")] if _on else ["1"]
            _inpl = any(f == "1" for f in _fl[:2]) if _fam == "displacement" else _fl[0] == "1"
            if _e and _inpl:
                _cov.setdefault(_fam, set()).update(_tp.get(({"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[_kw.group(1)], int(_e.group(1))), set()))
    for _fam, _s in _cov.items():
        if len(_nodes) >= 4 and _s >= _nodes:
            raise SystemExit(f"DECK CHECK: {_dk} pins EVERY node of the {_fam} field with Dirichlet conditions ({len(_nodes)} of {len(_nodes)}): "
                             f"nothing is left to solve (4C converges at iteration 0 on the prescribed data). Outer: the boundary nodes of the "
                             f"non-interface sides, every layer; interface points: the interface nodes; interior nodes: none.")
    # a section written twice (measured)
    _heads = re.findall(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", _txt, re.M)
    _dup = sorted({h for h in _heads if _heads.count(h) > 1})
    if _dup:
        raise SystemExit(f"DECK CHECK: {_dk} defines section(s) {', '.join(_dup)} more than once; 4C stops with "
                         f"'Section ... is defined more than once'. Merge each into ONE section with all its entries.")
    # a HEX8 that is not one well-formed layer (measured)
    _cxyz = {int(n): (float(x), float(y), float(z)) for n, x, y, z in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+(\S+)"', _txt)}
    if len(_distinct(c[2] for c in _cxyz.values())) == 2:
        for _e, _ids in re.findall(r'"\s*(\d+)\s+\w+\s+HEX8\s+((?:\d+\s+){8})', _txt):
            _nn = [int(i) for i in _ids.split()]
            if not all(i in _cxyz for i in _nn):
                continue
            _p = [_cxyz[i] for i in _nn]
            _bz, _tz = _distinct(q[2] for q in _p[:4]), _distinct(q[2] for q in _p[4:])
            _xy = all(abs(_p[i][0] - _p[i + 4][0]) <= TOL and abs(_p[i][1] - _p[i + 4][1]) <= TOL for i in range(4))
            _ar, _az = _area(_p[:4])
            if not (len(_bz) == 1 and len(_tz) == 1 and abs(_tz[0] - _bz[0]) > TOL and _xy
                    and (_ar > _az if _tz[0] > _bz[0] else _ar < -_az)):
                raise SystemExit(f"DECK CHECK: {_dk} element {_e} (nodes {' '.join(map(str, _nn))}) is not a well-formed one-layer HEX8: "
                                 f"the bottom quad counter-clockwise seen from +z, then the SAME four nodes on the top layer "
                                 f"(id, id + 1, id + NX + 2, id + NX + 1, then each + N2). 4C would stop later with 'ZERO OR "
                                 f"NEGATIVE JACOBIAN DETERMINANT', naming no node.")

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, after 4C ran and before anything is read
#   back, exported or written, from each deck: a node a DIRICH condition reaches (through the topology of its kind;
#   openpaso_interface.fourc_held_nodes reads the deck's own text) is held in each dof its ONOFF marks, and every other
#   is free, at every node of the deck, every layer. The temperature is judged on deck T (its DIRICH conditions) and on
#   deck U (its THERMO DIRICH conditions) against OUTER_T, the displacement on deck U (its DIRICH conditions, the dofs x
#   and y: u_z is the slab's plane constraint) against OUTER_U. (The values the decks hold are their VAL and are not
#   compared here: the audit's boundary check judges each field on the held pieces after the level.)
from openpaso_interface import fourc_held_nodes
from openpaso_interface import held_boundary_reason
for _dk in sorted(glob.glob("*.4C.yaml")) or [p for p in sorted(glob.glob("*.yaml")) if "monitor_dbc" not in p]:
    _txt = Path(_dk).read_text(errors="ignore")
    for _fld, _fam, _out, _nc in ((("temperature", ("", "TRANSPORT"), OUTER_T, 1),) if "SCALAR TRANSPORT DYNAMIC" in _txt
                                  else (("displacement", ("",), OUTER_U, 2), ("temperature", ("THERMO",), OUTER_T, 1))):
        _dxyz, _dheld = fourc_held_nodes(_txt, _fam)
        _ids = sorted(_dxyz)
        _hd = [(list(_dheld.get(_i) or []) + [False] * _nc)[:_nc] for _i in _ids]
        _why = held_boundary_reason([_dxyz[_i][:2] for _i in _ids], _hd if _nc > 1 else [_h[0] for _h in _hd], _out,
                                    ((X0, X1), (Y0, Y1)), TOL, _GAMMA, COUPLED, cfg=CFG, unknowns=("ux", "uy"))
        if _why:
            raise SystemExit(f"OUTER BOUNDARY: {_dk}, the {_fld}: {_why}. A held node is one a DIRICH condition of "
                             f"the deck reaches: each deck must hold exactly the nodes of the edges the field's outer "
                             f"data hold, every layer" + (", and the interface's" if COUPLED else "")
                             + ". Nothing was exported.")


def _latest(pattern):
    vs = sorted(glob.glob(pattern))
    if not vs:
        return None
    # <field>-<step>-<rank>.vtu: the TRAILING number is the MPI rank; the step
    # is the middle one, and step 0 is the all-zero initial state
    def _step(p):
        m = re.match(r".*-(\d+)-\d+\.vtu$", p)
        return int(m.group(1)) if m else -1
    return max(vs, key=_step)


def _nodal(m, field, comps, zlayer=None):
    """Field values on the 2-D node layout. A 4C VTU repeats every node once
    per element (and the slab has two layers): its copies of a node are the rows
    at that node (the coordinate identity TOL), averaged."""
    pts = np.asarray(m.points)
    val = np.asarray(m.point_data[field])
    if val.ndim == 1:
        val = val.reshape(-1, 1)
    rows = np.arange(len(pts)) if zlayer is None else np.where(np.abs(pts[:, 2] - zlayer) <= TOL)[0]
    hits = _at_identity(np.asarray(nodes, float)[:, :2], pts[rows, :2])
    out = np.zeros((len(nodes), comps))
    for i, (x, y) in enumerate(nodes):
        rr = rows[hits[i]]
        if not rr.size:
            raise SystemExit(f"4C VTU field {field!r} has no node at {(x, y)}: the deck's nodes and "
                             f"`nodes` disagree")
        out[i] = val[rr, :comps].mean(axis=0)
    return out


vtu_T = _latest(f"{OUT_T}-vtk-files/scatra-*.vtu")
if vtu_T is None:
    raise SystemExit(why_4c_did_not_finish("run T"))
mT = meshio.read(vtu_T)
T2d = _nodal(mT, "phi_1", 1)[:, 0]
fbname = next((da for da in mT.point_data if "flux_boundary" in da), None)
if COUPLED and fbname is None:
    raise SystemExit("run T wrote no flux_boundary field -- set CALCFLUX_BOUNDARY \"diffusive\" and a "
                     "SCATRA FLUX CALC LINE (slab: SURF) CONDITIONS entry on the interface")
if COUPLED:                                            # the n = 1 case recovers no interface flux
    FB = _nodal(mT, fbname, 2)
    nrm = {"left": (-1.0, 0.0), "right": (1.0, 0.0), "bottom": (0.0, -1.0), "top": (0.0, 1.0)}[IF]
    q_n = [float(FB[n - 1, 0] * nrm[0] + FB[n - 1, 1] * nrm[1]) for n in interior]
    _ax = 1 if IF in ("left", "right") else 0
    _coord = [float(nodes[n - 1][_ax]) for n in interior]


vtu_U = _latest(f"{OUT_U}-vtk-files/structure-*.vtu")
vtu_UT = _latest(f"{OUT_U}-vtk-files/thermo-*.vtu")
if vtu_U is None or vtu_UT is None:
    raise SystemExit(why_4c_did_not_finish("run U"))
_mU = meshio.read(vtu_U)
U2d = _nodal(_mU, "displacement", 2, zlayer=0.0)
from openpaso_interface import refuse_non_finite
# served: a solved field that is not finite stops every side here, with one code too
refuse_non_finite([T2d, U2d])
# PLANE STRAIN IS u_z = 0 ON EVERY NODE; 4C'S OWN VTU SAYS WHETHER IT HELD (measured: first-order tractions)
_uall = np.asarray(_mU.point_data["displacement"], float)
if _uall.ndim == 2 and _uall.shape[1] >= 3:
    # a held value is exact: its zero is REL_FLOOR of the in-plane displacement (the held rule)
    from openpaso_interface import REL_FLOOR
    _uin = float(np.max(np.abs(_uall[:, :2])))
    _off = np.abs(_uall[:, 2]) > REL_FLOOR * _uin
    if _off.any():
        _where = sorted({(round(float(p[0]), 4), round(float(p[1]), 4)) for p in np.asarray(_mU.points)[_off]})
        raise SystemExit(f"EXPORT SELF-CHECK: the slab LEFT PLANE STRAIN: |u_z| reaches {float(np.max(np.abs(_uall[:, 2]))):.3e} "
                         f"against an in-plane {_uin:.3e} at {len(_where)} node position(s) (first: {_where[:3]}): an entry's "
                         f"ONOFF 0 released u_z (4C applies VOL, SURF, LINE, POINT in that order). Pin z in EVERY DIRICH entry: "
                         f"ONOFF [1, 1, 1], VAL [.., .., 0]. Nothing was exported from this run.")

Ttsi = _nodal(meshio.read(vtu_UT), "temperature", 1, zlayer=0.0)[:, 0]
# PRINTED, NOT JUDGED (no number here is derived to judge them): the scatra deck's temperature range and the gap
# between the two decks' temperatures, which solve the same heat problem up to the load rule (an O(h^2) difference)
_Tmax = float(np.max(np.abs(T2d)))
print(f"DECK T temperature range [{float(np.min(T2d)):.6g}, {float(np.max(T2d)):.6g}] (printed, not judged)")
_dT = float(np.max(np.abs(Ttsi - T2d))) / _Tmax if _Tmax > 0.0 else float("nan")
print(f"DECK U against DECK T temperature: largest gap {_dT:.3e} of the largest |T| (printed, not judged: the two "
      f"decks differ by their load rules; deck T's data go in DESIGN LINE / POINT DIRICH CONDITIONS, never THERMO "
      f"DIRICH)")

_Pall = np.asarray(_mU.points, float)                 # the VTU's points; on z = 0 at the identity TOL
_z0 = np.abs(_Pall[:, 2]) <= TOL
if COUPLED:                                            # the n = 1 case recovers no interface traction
    # REACTIONS -> TRACTION: one yaml per monitored condition (node gid ZERO-based, force f)
    _gid_xy = {}
    # DECK_U: the deck's file name or its text, else a TSI deck here
    _deck_u_txt = ""
    try:
        if isinstance(DECK_U, str) and len(DECK_U) < 400 and Path(DECK_U).is_file():
            _deck_u_txt = Path(DECK_U).read_text(errors="ignore")
        elif isinstance(DECK_U, str) and "NODE COORDS" in DECK_U:
            _deck_u_txt = DECK_U
    except OSError:
        _deck_u_txt = ""
    if not _deck_u_txt:
        for _cand in sorted(glob.glob("*.yaml")):
            _t = Path(_cand).read_text(errors="ignore")
            if "Thermo_Structure_Interaction" in _t and "NODE COORDS" in _t:
                _deck_u_txt = _t
                break
    for _ln in _deck_u_txt.splitlines():
        _m = re.match(r'\s*-\s*"?NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+(\S+)"?', _ln)
        if _m:
            _gid_xy[int(_m.group(1))] = (float(_m.group(2)), float(_m.group(3)))
    # each deck node's row of `nodes` (its (x, y), at the coordinate identity TOL): the layers' reactions are summed there
    _gid_at = (dict(zip(_gid_xy, (h[0] if h else None for h in
                                  _at_identity(list(_gid_xy.values()), np.asarray(nodes, float)[:, :2]))))
               if _gid_xy else {})
    _F = {}
    for _yf in glob.glob(f"{OUT_U}-*_monitor_dbc.yaml"):
        _txt = Path(_yf).read_text(errors="ignore")
        _gids = [int(g) for g in re.findall(r"^\s*-\s*(\d+)\s*$", _txt.split("dbc monitor condition data", 1)[0], re.M)]
        _fs = re.findall(r"^\s*f:\s*\n\s*-\s*(\S+)\s*\n\s*-\s*(\S+)", _txt, re.M)
        if not (_gids and _fs):
            continue
        fx, fy = float(_fs[-1][0]), float(_fs[-1][1])          # the last step
        # the yaml's node gids are ZERO-based; the deck's NODE ids are one-based
        _xy = _gid_at.get(_gids[0] + 1)
        if _xy is None:
            continue
        _acc = _F.setdefault(_xy, [0.0, 0.0])
        _acc[0] += fx
        _acc[1] += fy
    if not _F:
        raise SystemExit("run U wrote no <OUT_U>-*_monitor_dbc.yaml: interface POINT DIRICH entries need `TAG: "
                         "monitor_reaction`, the deck IO/MONITOR STRUCTURE DBC (INTERVAL_STEPS 1, FILE_TYPE yaml, "
                         "WRITE_CONDITION_INFORMATION true; 4C's default INTERVAL_STEPS -1 writes no monitor file)")
    f_t = []
    for n in interior:
        if n - 1 not in _F:
            raise SystemExit(f"no reaction file for the interface node at {tuple(nodes[n - 1])}: TAG: monitor_reaction on "
                             f"every layer (the interface's two ends take no entry and have none: interior holds neither end)")
        f_t.append([_F[n - 1][0] / TZ, _F[n - 1][1] / TZ])   # summed z-levels / TZ: int -(sigma.n_out) phi_j ds (MEASURED sign)
    # THE EXPORTED DENSITIES (ends included): f_j = int q phi_j ds at each interior node (4C's boundary flux times
    # int phi_j ds, and f_t above), q with int q phi_j ds = f_j, the trace's mass solved (openpaso_density). The two
    # ends are outer nodes: their rows are dropped, each end value the degree-k polynomial through the next k + 1 nodes.
    from openpaso_density import trace_density
    _fix = float(nodes[interior[0] - 1][1 - _ax])
    _s = np.array([(X0, Y0)[_ax]] + _coord + [(X1, Y1)[_ax]])
    co = [[_fix, float(v)] if _ax == 1 else [float(v), _fix] for v in _s]
    # the interface cells: each slab cell's z = 0 nodes on the interface, where they form an edge of it, as rows of co,
    # in the cell's own VTK order (its corners before its edge midpoints: [end, end, mid] at degree 2)
    _co_at = [h[0] if h else -1 for h in _at_identity(_Pall[:, :2], co)]   # each one's row of co, -1: none
    iface_cells = [[_co_at[c] for c in cell if _z0[c] and _co_at[c] >= 0] for _b in _mU.cells for cell in _b.data]
    _edges = [c for c in iface_cells if len(c) >= 2]          # the slab cells with an edge on the interface line
    iface_cells = sorted((c for c in _edges if len(c) == DEGREE + 1), key=min)
    if _edges and not iface_cells:                            # none of the declared degree: name the cell, not the symptom
        _got = sorted({len(c) for c in _edges})
        _was = {2: "a HEX8 slab", 3: "a HEX27 slab"}.get(_got[0]) if len(_got) == 1 else None
        raise SystemExit(
            f"INTERFACE CELLS: deck U's slab cells have {' or '.join(map(str, _got))} nodes on each edge of the "
            f"interface line, and a cell of the declared degree {DEGREE} ({'HEX8' if DEGREE == 1 else 'HEX27'}) has "
            f"{DEGREE + 1}" + (f": the slab is {_was} under the declared degree {DEGREE}" if _was else "")
            + ". Build the slab in the cell of the degree config.json declares. Nothing was exported.")
    _w = np.zeros(len(_s))                                   # int phi_j ds over the cells
    for _c in iface_cells:
        _c = sorted(_c, key=lambda i: _s[i])
        _w[_c] += (_s[_c[-1]] - _s[_c[0]]) * np.array({1: (.5, .5), 2: (1 / 6, 2 / 3, 1 / 6)}[DEGREE])
    _held = [True] + [False] * len(interior) + [True]
    q_n = trace_density(_s, iface_cells, [0.0] + [q * w for q, w in zip(q_n, _w[1:-1])] + [0.0], _held)
    q_t = trace_density(_s, iface_cells, [[0.0, 0.0]] + f_t + [[0.0, 0.0]], _held)
    Q = [[qn, qt[0], qt[1]] for qn, qt in zip(q_n, q_t)]

# ── EXPORT SELF-CHECK ─ keep this block ───────────────────────────────────
if not COUPLED:
    print(NO_INTERFACE)                                # the n = 1 case: nothing is exported
_chk = np.asarray(Q, float) if COUPLED else np.zeros((0, 3))
if COUPLED and not np.isfinite(_chk).all():
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface fluxes; nothing was exported")
_chk_imp = imp if imp else {}
_chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                            for _d in _chk_imp.values()]) if _chk_imp else np.zeros(0))
if _chk_qin.size == _chk.size and _chk.size and np.array_equal(_chk.ravel(), -_chk_qin):
    raise SystemExit("EXPORT SELF-CHECK: the exported fluxes are the partner's array negated, bit for "
                     "bit: a copy, not a recovery from this side's own runs")
if COUPLED and np.abs(_chk[:, 1:]).max() == 0.0 and np.abs(U2d).max() > 0:
    raise SystemExit("EXPORT SELF-CHECK: zero traction against a nonzero displacement: the reaction files carried "
                     "nothing (TAG: monitor_reaction on the interface POINT DIRICH entries of every layer)")
# a dead heat-flux channel is one dead exchange (measured: q = 0 everywhere, the coupled T 13 % off)
if COUPLED and np.abs(_chk[:, 0]).max() == 0.0 and float(np.ptp(T2d)) > 0:
    raise SystemExit("EXPORT SELF-CHECK: q is 0 at EVERY interface node while T varies. 4C's flux file (ID step time area "
                     "integral mean): " + ("; ".join(open(_p).read().split("\n")[-2] for _p in sorted(glob.glob(OUT_T +
                     ".boundaryflux_*"))) or "none") + f"; the interface: {(X1 - X0, Y1 - Y0)[_ax]:g} long (a slab: "
                     "times TZ). Nothing was exported")
# exports.json LAST (its existence is the driver's proof of success); the Dirichlet side owns no trace -> values = []
if COUPLED:                                            # the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    json.dump(refuse_empty_interface({"field_name": "thermoelastic", "coordinates": co, "cells": iface_cells, "cell_dim": 1, "values": [],
               "degree": DEGREE, "normal_fluxes": Q, "n_points": len(co)}), open("exports.json", "w"))
# PER-LEVEL PERSISTENCE: this level's field, named by the config level and never overwritten by the
# next level; interpolate THESE onto the probe points your task names. A dump defect must not cost
# the run: exports.json is already written above.
_LVL = CFG.get("level", "X")
try:
    with open(f"field_level{_LVL}.csv", "w") as _f:
        _f.write("x,y,T,ux,uy\n")
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(CFG.get("print_digits"))
        for (_px, _py), _t, (_ux, _uy) in zip(nodes, T2d, U2d):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(_t)},{_num(_ux)},{_num(_uy)}\n")
    # THE LEVEL'S CELLS (cells_level<k>.json, rows of the field file): the own z = 0 faces, each slab cell's nodes on
    # z = 0 put in VTK quadrilateral order by their VTK reference coordinates in the face (the VTU's cells are VTK's).
    # THE INTERFACE FILE: own T, u, -(k grad T).n, sigma_tot.n at "interface_points", from the own z = 0 faces.
    from openpaso_interface import (OwnElements, _REF, conormal_flux, outward_normal, points_from_config, traction,
                                    vtk_permutation, write_cells)
    _nd_at = [h[0] if h else -1 for h in _at_identity(_Pall[:, :2], np.asarray(nodes, float)[:, :2])]
    _cells = []
    for _b in _mU.cells:
        for _c in _b.data:
            _on = [a for a, c in enumerate(_c) if _z0[c]]
            _r = [_REF[(3, len(_c))][a] for a in _on]
            _fr = [e for e in range(3) if len({r[e] for r in _r}) > 1]          # the face's two free coordinates
            _cells.append([_nd_at[_c[_on[p]]] for p in vtk_permutation([[r[e] for e in _fr] for r in _r])])
    if any(i < 0 for _c in _cells for i in _c):
        raise ValueError("a z = 0 node of the VTU is no node of `nodes` (the coordinate identity TOL)")
    write_cells(f"cells_level{_LVL}.json", _cells, DEGREE)
    _own = OwnElements(nodes, _cells, DEGREE)
    if COUPLED:                                        # the n = 1 case has no interface file
        # sigma_tot.n: the traction of the small-strain model, the one problem_data admits above
        _p0 = (X1 if IF == "right" else X0, Y1 if IF == "top" else Y0)
        _p1 = (X1 if IF in ("right", "bottom") else X0, Y1 if IF in ("left", "right", "top") else Y0)
        _ends = [_p0] + [nodes[n - 1] for n in interior] + [_p1]
        _nv = outward_normal(_own, _p0, _p1)
        with open(f"interface_level{_LVL}.csv", "w") as _f:
            _f.write("x,y,T,ux,uy,q,tx,ty\n")
            for _p in points_from_config(CFG, _p0, _p1, _ends):          # else every node of the interface cells
                _tv, _tg = _own.value_and_gradient(list(T2d), _p)
                _uv, _ug = _own.value_and_gradient([tuple(r) for r in U2d], _p)
                _tr = traction(_ug, _nv, LAM, MU, BETA, _own.value_and_gradient(list(Ttsi), _p)[0][0])
                _f.write(",".join(_num(_v) for _v in (_p[0], _p[1], _tv[0], _uv[0], _uv[1],
                                                       conormal_flux(_tg, _nv, KV), _tr[0], _tr[1])) + "\n")
except Exception as _dump_exc:
    print(f"[4C thermo-elastic per-level dump] level {_LVL} dump failed: "
          f"{_dump_exc!r}. exports.json was already written, so the coupling\n"
          f"continues, but this level has no field file to hand in.")
    for _partial in (f"field_level{_LVL}.csv", f"cells_level{_LVL}.json", f"interface_level{_LVL}.csv"):   # all or none
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its own (T, ux, uy per node), then the descriptive line.
print(f"\nNDOF = {3 * len(nodes)}")
_DONE.append(True)
print(f"4C thermo-elastic {'Dirichlet participant' if COUPLED else 'side, no interface (the n = 1 case)'}: "
      f"NDOF = {3 * len(nodes)}  "
      f"T=[{T2d.min():.6g},{T2d.max():.6g}] u=[{U2d.min():.6g},{U2d.max():.6g}]  "
      f"scatra-vs-tsi T mismatch {_dT:.2e}")
