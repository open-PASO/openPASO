"""SPARTA (DSMC) participant for the openPASO `couple` driver.

SPARTA is a rarefied-gas DSMC particle code, not a FEM code, and has no
scripting API: it reads a text input deck and writes text dump/log files.
This module is therefore a WRAPPER that, each coupling iteration:
  1. reads imports.json  -> per-surface-element WALL TEMPERATURE (a coupled side),
  2. writes TSURF_IN in SPARTA's `custom surf ... file` format,
  3. writes the deck -- write_deck(seed), the one part that is yours -- which
     must read SURF_FILE FIRST (its lines then carry ids 1..N, the ids TSURF_IN
     and the dump reader use) and does
         custom      surf create tsurf float 0 file tsurf.in 1 tsurf
         surf_collide 1 diffuse s_tsurf 1.0      <- per-element Dirichlet T
         compute     1 surf <group> all etot     <- per-element heat flux
         fix         1 ave/surf <group> 1 N N c_1[1] ave one
         dump        1 surf <group> N flux.out id v1x v1y v2x v2y f_1 s_tsurf
     with <group> the group of SURF_FILE's lines (read_surf ... group <name>).
     NOTE the dump must reference `f_1`, NOT `f_1[1]`: a fix ave/surf with a
     single input column is a per-surf VECTOR, and the [1] form aborts with
     "Dump surf fix does not compute per-surf array" (dump_surf.cpp:609).
  4. runs the SPARTA binary with its console passed through,
  5. checks SPARTA's own setup report (the PARTICLE SELF-CHECK),
  6. parses the ASCII surf dump and writes exports.json.

THE FILE FORMATS (SPARTA's own rules, measured on this install; the readers
and the writer below follow them).
  SURF_FILE (read_surf, 2-D): the FIRST LINE IS ALWAYS SKIPPED.  Header lines
    "<N> points" and "<M> lines" follow (blank lines and # comments allowed
    there).  Then the line "Points", ONE SKIPPED LINE, and N rows "id x y";
    then the line "Lines", ONE SKIPPED LINE, and M rows "id p1 p2" (p1, p2 count
    the Points from 1 in the order they are listed).  The rows of a section
    follow each other with no blank line.  Without a Points section a Lines row
    is "id x1 y1 x2 y2".
  TSURF_IN (custom surf ... file <file> M <names>): comment or blank lines,
    then the count line "N M" (N value lines follow; M values on each, M the
    number of names after the file name), then N lines "id value".
  FLUX_OUT (dump surf): each snapshot is "ITEM: TIMESTEP", "ITEM: NUMBER OF
    SURFS", "ITEM: BOX BOUNDS ..." and "ITEM: SURFS <columns>", one row per
    element.  The reader takes the LAST snapshot and finds its columns by name.

ROLE.  SPARTA is a DIRICHLET-type participant for conjugate heat transfer:
it IMPORTS a field value (wall temperature) and EXPORTS a flux (the net
energy flux the gas deposits on the wall, `etot`, positive = wall gains
energy = energy leaving the gas subdomain through the interface, i.e.
exactly SPEC.md's outward-normal q_out for the gas side).
THE INTERFACE IS DECLARED IN config.json ("interface", "interface_legs" or
"iface", read as openPASO's checks read it), and SURF_FILE's points must lie
on it. A side whose config.json declares none is the n = 1 case: a DSMC run
with no partner, its walls (SURF_FILE's lines) at config.json's "T_outer". It reads no
imports.json, writes no exports.json, and its export self-check prints
NO_INTERFACE in its place; every other self-check runs as on a coupled side.
SPARTA HAS NO NATIVE FLUX BC, so this script is the Dirichlet side: none of the
nine `surf_collide` styles takes a prescribed heat flux, and the four thermal
ones (`diffuse`, `cll`, `td`, `impulsive`) all take a temperature.  The one
indirect route (`fix surf/temp`, a radiative-equilibrium wall temperature) is
NOT implemented below and was NOT run; the facts in
write_participant_contract's reply for this file describe it.

SURFACE LINES HAVE A FLOW SIDE.  SPARTA puts the gas on the side a line's
normal points to, N = (0,0,1) x (p2 - p1): walking from p1 to p2, the gas is on
your left.  read_surf reports "<a> <b> <c> = cells outside/inside/overlapping
surfs"; a = 0 means every grid cell is inside a body, create_particles makes 0
particles, and the run still exits 0 with every tally zero.  The PARTICLE
SELF-CHECK below stops on that and on any run that ends with 0 particles.

SURF_FILE IS THE INTERFACE AND NOTHING ELSE.  Every line in it takes the
partner's temperature (TSURF_IN) and sends its flux to the partner.  A wall
with its own temperature is a box face (boundary s, bound_modify <face> collide
<id>) or a second read_surf after SURF_FILE's, with its own group, surf_collide
and surf_modify.  The INTERFACE SELF-CHECK below stops on a line the partner's
interface points do not lie along.

THE GAS IN THE DECK.  `global nrho` is the gas's NUMBER density, molecules per
m^3 (not a mass density, not a count per cell), and `global fnum` the number
of molecules one simulated particle stands for.  `create_particles <mix> n 0`
makes nrho x V / fnum particles, V the flow volume (in 2-D the area: SPARTA
gives a 2-D cell unit depth); `create_particles <mix> n N` makes N particles in
all, not per cell, and the gas is then N x fnum / V whatever nrho says.  DSMC
collides the particles of one grid cell with each other, so each cell needs
several.  The DECK SELF-CHECK and the PARTICLE SELF-CHECK below measure this.

STOCHASTICITY.  DSMC output is a Monte-Carlo estimate.  With a fixed RNG seed
and identical input the run is bit-reproducible (so a fixed-point iteration
can appear to "converge" even when the physics has not); with a varying seed
the exported flux carries sampling noise that does NOT shrink with coupling
iterations, so the driver's relative-residual tolerance cannot be driven below
that noise floor.  SEED_MODE below selects which regime you are in: with it set to
"vary", couple(..., noise_replicates=5) measures that floor and
judges convergence against it.
"""
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No number of the problem is here: the walls'
#    temperature of the n = 1 case comes from config.json alone ("T_outer", the block after the interface's), and a
#    coupled side's walls take the partner's values. The three files SURF_FILE, SPECIES and VSS are SPARTA's own
#    inputs, the walls' geometry and the gas: name your problem's files (as shipped, an example of the SPARTA
#    distribution: a 2-D cylinder in argon).
PARTNER    = "solid"      # SETTING: partner participant name in couple(...)
SPARTA     = "spa_serial"    # SETTING: the SPARTA binary: the path `discover(query='list')` prints
                             # after "SPARTA at"; a bare name runs only when it is on PATH
DATA_DIR   = ""              # SETTING: dir holding the surf/species/vss files; a file not here is
                             # copied from it, then from the SPARTA distribution's data dir
SURF_FILE  = "circle.surf"     # SPARTA FILE (your problem's walls): 50 line elements (2D cylinder) as shipped
SPECIES    = "ar.species"      # SPARTA FILE (your problem's gas): argon as shipped
VSS        = "ar.vss"          # SPARTA FILE (your problem's gas model): argon's VSS parameters as shipped
T_INIT     = 500.0        # SETTING: iteration-1 fallback wall temperature [K] (a coupled side)
NRUN       = 4000         # SETTING: DSMC timesteps
NAVE       = 2000         # SETTING: sample the flux over the last NAVE steps
SEED_MODE  = "fixed"      # SETTING: "fixed" -> same seed every iteration (deterministic)
                          # "vary"  -> new seed every iteration (honest noise)
SEED       = 12345        # SETTING: the DSMC seed
# ─────────────────────────────────────────────────────────────────────────

DECK = "cpl.sparta"
TSURF_IN = "tsurf.in"
FLUX_OUT = "flux.out"

# ── THE CONFIG (served) ─ keep this block. ./config.json and OPENPASO_CONFIG_JSON (a multi-level couple call's
#    keys; they win), read once, here: their print_digits is the coordinate identity of the interface check
#    (on_surface). One that cannot be read stops the run before anything is written.
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y] with arcs {"center", "ccw"}: the format of "boundary"), "interface_legs" or "iface" names it, and
#    openPASO's checks judge the same declaration (openpaso_interface.interface_geometry, the one reader). SURF_FILE's
#    lines are this side's interface lines: each of their points must lie on the declared interface (checked below).
#    NO DECLARATION IS THE n = 1 CASE: a DSMC run with no partner, its walls (SURF_FILE's lines) at T_outer. It reads
#    no imports.json and writes no exports.json; its export self-check does not apply and prints NO_INTERFACE in its
#    place; every other self-check runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg, dim=2)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
if _GAMMA is not None and _GAMMA["dim"] != 2:
    raise SystemExit("INTERFACE: config.json declares a 3-D interface, and this side's interface is SURF_FILE's 2-D "
                     "lines. Nothing was solved")
COUPLED = _GAMMA is not None
# ── THE WALLS' TEMPERATURE IN THE n = 1 CASE (served) ─ keep this block. It is the problem's: config.json "T_outer",
#    one number for every line of SURF_FILE, read by openpaso_interface.problem_data; a side with no partner whose
#    config.json states none stops here, naming the key (a coupled side's walls take the partner's values, and
#    T_INIT, your setting, is their iteration-1 fallback).
T_WALL = None
if not COUPLED:
    from openpaso_interface import problem_data
    try:
        _D = problem_data(_cfg, numbers=("T_outer",), need=("T_outer",))
    except ValueError as _e:
        raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
    T_WALL = _D["T_outer"]
    print(_D["said"])
# NO FIELD OF THIS SIDE IS HELD ON A PIECE OF ITS BOUNDARY: the gas has no finite element unknowns, its walls are the
#   lines of SURF_FILE, and the served lines themselves write the walls' temperature into the file the deck reads (the
#   partner's values, or config.json's T_outer with one code), so the rule the other contracts judge their solve's
#   hold by has nothing to judge here.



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


def off_interface(P, pieces):
    """The distance of each point of P (k, 2) from the declared interface (interface_geometry's pieces): from a
    segment, to its closest point; from an arc, | |p - c| - R | where p's angle lies within the arc's turn, else to the
    nearer end."""
    d = np.full(len(P), np.inf)
    for pc in pieces:
        a, b = np.asarray(pc["p0"], float), np.asarray(pc["p1"], float)
        if pc["kind"] == "arc":
            c, t0, dl = np.asarray(pc["c"], float), float(pc["t0"]), float(pc["dl"])
            s = np.mod((np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]) - t0) * np.sign(dl), 2 * np.pi)
            g = np.minimum(np.linalg.norm(P - a, axis=1), np.linalg.norm(P - b, axis=1))
            g = np.where(s <= abs(dl), np.abs(np.linalg.norm(P - c, axis=1) - float(pc["R"])), g)
        else:
            ab = b - a
            t = np.clip((P - a) @ ab / (ab @ ab), 0.0, 1.0)
            g = np.linalg.norm(a + t[:, None] * ab - P, axis=1)
        d = np.minimum(d, g)
    return d


def read_imports():
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text() or "{}")
    except json.JSONDecodeError:
        return None
    return _partner_block(d)


def read_surf_elements():
    """SURF_FILE -> (number of lines, their centroids (n, 2) in id order), read by
    read_surf's own rules (the docstring's FILE FORMATS). Stops naming the rule a
    file breaks, where SPARTA would stop or misread it. Sets SURF_LEN (each line's
    length), SURF_VERTS (the lines' distinct end points, (m, 2)) and SURF_CELLS
    (each line's [p1, p2] as rows of SURF_VERTS, in id order): the cells this side
    declares."""
    rows = Path(SURF_FILE).read_text().splitlines()
    npts = nlin = 0
    i = 1                                          # the first line is always skipped
    while i < len(rows):
        s = rows[i].split("#")[0].strip()
        if not s:
            i += 1
            continue
        if "points" in s or "lines" in s:          # header: "<N> points" / "<M> lines"
            try:
                cnt = int(s.split()[0])
            except ValueError:
                raise SystemExit(f"{SURF_FILE} line {i + 1}: {rows[i]!r} is not '<N> points' "
                                 f"or '<M> lines'")
            if "points" in s:
                npts = cnt
            else:
                nlin = cnt
            i += 1
            continue
        break                                      # the first section keyword
    if nlin == 0:
        raise SystemExit(f"{SURF_FILE}: no '<M> lines' header line before the first section "
                         f"(its first line is always skipped, so a count written there is lost)")

    def section(i):
        """(keyword, its line index, index of its first row): blank lines, the keyword
        line, then ONE skipped line before the rows."""
        while i < len(rows) and not rows[i].split("#")[0].strip():
            i += 1
        return (rows[i].split("#")[0].strip() if i < len(rows) else ""), i, i + 2

    def row(k):
        return rows[k] if k < len(rows) else ""

    pts = []
    key, at, i = section(i)
    if key not in ("Points", "Lines"):
        raise SystemExit(f"{SURF_FILE} line {at + 1}: {row(at)!r} is neither a header line ('<N> "
                         f"points', '<M> lines') nor a section keyword ('Points', 'Lines')")
    if npts and key != "Points":
        raise SystemExit(f"{SURF_FILE}: the header says {npts} points and the file has no "
                         f"'Points' section before 'Lines'")
    if key == "Points":
        if npts == 0:
            raise SystemExit(f"{SURF_FILE}: a 'Points' section and no '<N> points' header line "
                             f"(the first line is always skipped, so a count written there is lost)")
        for k in range(i, i + npts):
            f = row(k).split()
            try:
                pts.append((float(f[1]), float(f[2])))
            except (ValueError, IndexError):
                raise SystemExit(f"{SURF_FILE} line {k + 1}: {row(k)!r} is not a Points row 'id x y' "
                                 f"(the line after 'Points' is skipped, and the {npts} rows follow "
                                 f"it with no blank line)")
        key, at, i = section(i + npts)
        if key != "Lines":
            raise SystemExit(f"{SURF_FILE} line {at + 1}: {row(at)!r} where the 'Lines' section "
                             f"should begin, after the {npts} Points rows")
    lines = []
    for k in range(i, i + nlin):
        f = row(k).split()
        try:
            if pts and len(f) in (3, 4):                     # id [type] p1 p2
                a, b = pts[int(f[-2]) - 1], pts[int(f[-1]) - 1]
            elif not pts and len(f) in (5, 6):               # id [type] x1 y1 x2 y2
                a, b = (float(f[-4]), float(f[-3])), (float(f[-2]), float(f[-1]))
            else:
                raise ValueError
            lines.append((int(f[0]), a, b))
        except (ValueError, IndexError):
            raise SystemExit(f"{SURF_FILE} line {k + 1}: {row(k)!r} is not a Lines row "
                             + ("'id p1 p2'" if pts else "'id x1 y1 x2 y2'")
                             + f" (the line after 'Lines' is skipped, and the {nlin} rows follow "
                             f"it with no blank line)")
    lines.sort()
    cen = np.array([[0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])] for _, a, b in lines])
    global SURF_LEN, SURF_VERTS, SURF_CELLS
    SURF_LEN = np.array([np.hypot(b[0] - a[0], b[1] - a[1]) for _, a, b in lines])
    verts, at = [], {}
    for _, a, b in lines:                          # a line's ends: one vertex per point it names
        for p in (a, b):
            if p not in at:
                at[p] = len(verts)
                verts.append(p)
    SURF_VERTS = np.array(verts, float).reshape(-1, 2)
    SURF_CELLS = [[at[a], at[b]] for _, a, b in lines]
    return len(lines), cen


def surface_chain():
    """SURF_FILE's lines as one chain along the interface: (the lines in their order along it, each line's end p2
    the next one's start p1; the arc length at the chain's vertices, 0 .. the interface's length; whether the chain
    closes). Stops when the lines are not one chain (two lines leave or reach one vertex, or they form several
    pieces): a position along the interface is then not defined."""
    leaves, reaches = {}, set()
    for li, (a, b) in enumerate(SURF_CELLS):
        if a in leaves or b in reaches:
            raise SystemExit(f"{SURF_FILE}: two of its lines leave or reach the point {SURF_VERTS[a if a in leaves else b]}"
                             f": its lines are not one chain along the interface, so a position along it is not "
                             f"defined")
        leaves[a] = li
        reaches.add(b)
    first = [li for li, (a, _b) in enumerate(SURF_CELLS) if a not in reaches]
    li = first[0] if first else 0
    order = []
    while li is not None and li not in order:
        order.append(li)
        li = leaves.get(SURF_CELLS[li][1])
    if len(first) > 1 or len(order) != len(SURF_CELLS):
        raise SystemExit(f"{SURF_FILE}: its {len(SURF_CELLS)} lines form several pieces, not one chain along the "
                         f"interface ({len(order)} of them follow each other from line {order[0] + 1})")
    return order, np.concatenate([[0.0], np.cumsum(SURF_LEN[order])]), li is not None


def on_surface(P, order, s):
    """The arc length along the chain (surface_chain) of each point of P (k, 2): the position of the point on the
    line of the chain it LIES on (at the coordinate identity of the print digits config.json declares, coord_tol of
    the chain's extent and its vertices; at a vertex shared by two lines both give the same arc length). A point on
    none of this side's declared lines is refused: its position along this interface is not defined by the two
    sides' cells, and no nearest line is read for it."""
    A = SURF_VERTS[[SURF_CELLS[li][0] for li in order]]
    E = SURF_VERTS[[SURF_CELLS[li][1] for li in order]] - A
    L2 = (E * E).sum(axis=1)
    t = np.clip(((P[:, None, :] - A[None]) * E[None]).sum(axis=2) / L2[None], 0.0, 1.0)
    d = np.linalg.norm(P[:, None, :] - (A[None] + t[..., None] * E[None]), axis=2)
    from openpaso_interface import coord_tol
    ident = coord_tol(_cfg.get("print_digits"), float(np.ptp(SURF_VERTS, axis=0).max()), SURF_VERTS)
    j = d.argmin(axis=1)
    off = d[np.arange(len(P)), j] > ident
    if off.any():
        k = int(np.flatnonzero(off)[0])
        raise SystemExit(f"{SURF_FILE}: the partner's interface node {P[k].tolist()} lies on none of this side's "
                         f"surface lines ({d[k, j[k]]:.3e} from the closest, beyond the coordinate identity "
                         f"{ident:.3e}); {int(off.sum())} of its {len(P)} nodes do. The partner's data are carried "
                         f"along the interface by both sides' declared cells, so its interface nodes must lie on "
                         f"this side's lines (one geometry for both sides)")
    return s[j] + t[np.arange(len(P)), j] * np.sqrt(L2[j])


def wall_averages(imp, key, fallback):
    """The partner's data on each of SURF_FILE's lines, in id order. SPARTA's surface data are constant on each
    line, so each line takes the average of the partner's own field over it, its L2 projection onto P0
    (openpaso_interface.apply_trace on both sides' declared cells): positions are the arc length along this
    side's chain of lines (surface_chain), the partner's nodes at their closest points on it (on_surface), its
    field its "degree" on its exports.json "cells"; on a closed chain each partner cell is taken the short way
    round, with copies one period to either side. Nothing is interpolated linearly, extrapolated or read from the
    nearest point: a line beyond the partner's cells is refused."""
    n = len(SURF_CELLS)
    if not imp or not imp.get("coordinates"):
        return np.full(n, float(fallback))
    pc = np.asarray(imp["coordinates"], float)[:, :2]
    vs = np.asarray(imp.get(key) or [], float).ravel()
    k = imp.get("degree")
    if vs.size != (len(imp.get("cells") or []) if k == 0 else len(pc)):    # one row per point (per cell at degree 0)
        return np.full(n, float(fallback))
    order, s, closed = surface_chain()
    sp, L = on_surface(pc, order, s), float(s[-1])
    X, V, C = [], [], []                           # each partner cell with its own copy of its nodes
    for ci, c in enumerate(imp["cells"]):
        pos = [float(sp[int(i)]) for i in c]
        if closed:
            pos = [pos[0]] + [p + L * round((pos[0] - p) / L) for p in pos[1:]]
        for shift in ((-L, 0.0, L) if closed else (0.0,)):
            C.append(list(range(len(X), len(X) + len(c))))
            X += [p + shift for p in pos]
            V += [float(vs[ci])] if k == 0 else [float(vs[int(i)]) for i in c]
    from openpaso_interface import apply_trace     # served: the partner's field carried onto this side's cells
    out = np.empty(n)
    out[order] = apply_trace(s.tolist(), X, V, 0, k, key == "values", [[j, j + 1] for j in range(n)], C)
    return out


def write_tsurf(t):
    """TSURF_IN in the `custom surf ... file` format: comment, blank, 'N 1', 'id value'."""
    L = ["# per-surf wall temperature written by the openPASO coupling driver", ""]
    L.append(f"{len(t)} 1")
    for i, v in enumerate(t, 1):
        L.append(f"{i} {float(v):.10g}")
    Path(TSURF_IN).write_text("\n".join(L) + "\n")


# Uses: DECK, SURF_FILE, TSURF_IN, FLUX_OUT, SPECIES, VSS, NAVE and NRUN.
# Leaves:
#   `write_deck`  a function of one argument, the random seed, that writes SPARTA's input deck for the problem you were
#     given to DECK: it reads SURF_FILE first, loads TSURF_IN as the surface temperature and dumps SURF_FILE's elements
#     to FLUX_OUT, as the docstring's step 3 shows. The served lines call it before each run.
# The lines after it stop when the SPARTA binary is no file, no command on PATH and named by no SPARTA_BINARY, when a
# data file the deck reads is in none of this directory, DATA_DIR and the SPARTA distribution, when SURF_FILE does not
# hold its header, Points and Lines sections in their row forms, when imports.json holds several blocks and none is
# PARTNER's, when a line of SURF_FILE lies off the interface the partner sent, when a point of SURF_FILE lies off the
# interface config.json declares, when the lines of SURF_FILE are not one chain along the interface, when a node of the
# partner's interface lies on none of SURF_FILE's lines, when create_particles with n 0 makes less than one particle,
# when create_particles states a count whose density differs from the nrho in effect beyond the rounding of the printed
# numbers, when SPARTA exits non-zero or writes no FLUX_OUT, when read_surf reports no grid cell outside the surfaces,
# when SPARTA ends its run with no particle, when a deck with a collide command makes no collision attempt, when
# FLUX_OUT holds no surf block, other columns than the reader takes, or other elements than SURF_FILE's lines, when an
# exported etot is not finite, when every exported etot is exactly zero, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def write_deck(seed):
    Path(DECK).write_text(f"""\
seed                {seed}
dimension           2
global              nrho 4.247e19 fnum 7e14 gridcut 0.01 comm/style all comm/sort yes
timestep            3.5e-7
boundary            o ro p
create_box          -0.2 0.65 0.0 0.4 -0.5 0.5
create_grid         30 15 1 block * * *
species             {SPECIES} Ar
mixture             all vstream 2634.1 0 0 temp 200.0
collide             vss all {VSS}
collide_modify      vremax 1000 yes
read_surf           {SURF_FILE} group 1

custom              surf create tsurf float 0 file {TSURF_IN} 1 tsurf
surf_collide        1 diffuse s_tsurf 1.0
surf_modify         1 collide 1

fix                 in emit/face all xlo twopass
create_particles    all n 0 twopass

compute             1 surf all all etot
fix                 1 ave/surf all 1 {NAVE} {NAVE} c_1[1] ave one
dump                1 surf all {NRUN} {FLUX_OUT} id v1x v1y v2x v2y f_1 s_tsurf
dump_modify         1 pad 0

stats               {NRUN}
stats_style         step cpu np nscoll
run                 {NRUN}
""")
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def parse_dump(path, n):
    """The LAST snapshot of the surf dump `path` as rows [id, v1x, v1y, v2x, v2y,
    etot, T], sorted by id; its columns are found by the names on its "ITEM: SURFS"
    line (id v1x v1y v2x v2y, one f_ or c_ column, one s_ column)."""
    txt = Path(path).read_text().splitlines()
    starts = [i for i, l in enumerate(txt) if l.startswith("ITEM: SURFS")]
    if not starts:
        raise SystemExit(f"no 'ITEM: SURFS' block in {path}")
    names = txt[starts[-1]].split()[2:]
    flux = [c for c in names if c.startswith(("f_", "c_"))]
    temp = [c for c in names if c.startswith("s_")]
    if not {"id", "v1x", "v1y", "v2x", "v2y"} <= set(names) or len(flux) != 1 or len(temp) != 1:
        raise SystemExit(f"{path} has the columns {names}; this reader takes id v1x v1y v2x v2y, "
                         f"ONE f_ (or c_) column holding the etot tally and ONE s_ column holding "
                         f"the wall temperature, as in: dump <ID> surf <group> <N> {path} id v1x "
                         f"v1y v2x v2y f_<fix> s_tsurf")
    cols = [names.index(c) for c in ("id", "v1x", "v1y", "v2x", "v2y")] + \
           [names.index(flux[0]), names.index(temp[0])]
    rows = []
    for l in txt[starts[-1] + 1:]:
        if l.startswith("ITEM:"):
            break
        f = l.split()
        if len(f) >= len(names):
            rows.append([float(f[k]) for k in cols])
    a = np.asarray(rows, float).reshape(-1, 7)
    a = a[np.argsort(a[:, 0])]
    ids = a[:, 0].astype(int).tolist()
    if ids != list(range(1, n + 1)):
        raise SystemExit(f"{path} holds {len(ids)} elements"
                         + (f" with ids {ids[0]}..{ids[-1]}" if ids else "")
                         + f"; it must hold the {n} lines of {SURF_FILE}, ids 1..{n}: read "
                         f"{SURF_FILE} FIRST (a second read_surf numbers its lines after them) "
                         f"and dump only its group")
    return a


def deck_gas(text):
    """What the deck's create_particles line makes, read the way SPARTA reads the deck: the nrho
    and fnum in effect at that line (SPARTA's defaults are 1 and 1, and a mixture's own nrho wins
    over the global one), the box's volume (in 2-D its area) and the line's own count; nrho and fnum
    as the deck prints them (None: SPARTA's default), the line's index in the deck ("at") and whether
    a surface is read before it ("after_surf": SPARTA then places the count in the flow volume). None
    when the deck uses what this reading does not follow (a variable, a region, a density per cell,
    cell weights, axisymmetry, more than one create_particles)."""
    g, mix, box, dim, made, collide = {"nrho": 1.0, "fnum": 1.0}, {}, None, 3, [], False
    said, surfs = {"nrho": None, "fnum": None}, False
    for at, raw in enumerate(text.splitlines()):
        t = raw.split("#")[0].split()
        if not t:
            continue
        cmd, a = t[0], t[1:]
        try:
            if cmd == "dimension":
                dim = int(a[0])
            elif cmd == "boundary" and any("a" in x for x in a):
                return None
            elif cmd == "create_box":
                box = [float(x) for x in a[:6]]
            elif cmd == "global":
                if "weight" in a:
                    return None
                for k in ("nrho", "fnum"):
                    if k in a:
                        g[k], said[k] = float(a[a.index(k) + 1]), a[a.index(k) + 1]
            elif cmd == "mixture" and "nrho" in a:
                mix[a[0]] = (float(a[a.index("nrho") + 1]), a[a.index("nrho") + 1])
            elif cmd in ("read_surf", "read_isurf", "create_isurf"):
                surfs = True
            elif cmd == "collide":
                collide = True
            elif cmd == "create_particles":
                if len(a) < 3 or a[1] != "n" or {"region", "density", "custom"} & set(a[3:]):
                    return None
                own = mix.get(a[0], (g["nrho"], said["nrho"]))
                made.append({"mix": a[0], "n": int(a[2]), "nrho": own[0], "nrho_said": own[1],
                             "fnum": g["fnum"], "fnum_said": said["fnum"], "at": at, "after_surf": surfs})
        except (ValueError, IndexError):
            return None
    if len(made) != 1 or box is None or len(box) < 6 or made[0]["fnum"] <= 0:
        return None
    vol = (box[1] - box[0]) * (box[3] - box[2]) * ((box[5] - box[4]) if dim == 3 else 1.0)
    return dict(made[0], dim=dim, volume=vol, collide=collide) if vol > 0 else None


def printed_half_unit(said):
    """Half a unit of the last digit of a number printed as `said`, relative to it: 0.5 x 10^(1 - d), d its significant
    digits (SPEC 9's printing floor; d counted as openPASO counts a file's digits, conormal_flux.printed_digits: from
    the first non-zero digit to the last digit the mantissa writes). 0 for a value the deck does not print."""
    m = re.fullmatch(r"[-+]?(\d*)\.?(\d*)(?:[eE][-+]?\d+)?", str(said).strip()) if said is not None else None
    d = len((m.group(1) + m.group(2)).lstrip("0")) if m else 0
    return 0.5 * 10.0 ** (1 - d) if d else 0.0


def sparta_setup(lines):
    """What SPARTA computes for the deck's lines before its create_particles line, as SPARTA prints it: SPARTA run on
    those lines (its setup only: no particle, no log file). (flow volume, cells): the cell-wise flow volume the last
    surface read prints ("<cell-wise> <global> = cell-wise and global flow volume": the sum create_particles takes,
    cells inside a body and split parents left out, create_particles.cpp), the number as SPARTA prints it, or None
    when it prints none; and the number of grid cells SPARTA made, from the last of its grid lines ("Created <n> child
    grid cells", "adapted to <n> grid cells", "grid cells = <n>", "<n> grid cells"), or None when it prints none."""
    Path("flowvol.sparta").write_text("\n".join(lines) + "\n")
    try:
        r = subprocess.run([SPARTA, "-in", "flowvol.sparta", "-log", "none"], capture_output=True, text=True,
                           timeout=3600)
    finally:
        Path("flowvol.sparta").unlink(missing_ok=True)
    out = r.stdout or ""
    got = re.findall(r"^\s*(\S+)\s+\S+ = cell-wise and global flow volume", out, re.M)
    cells = re.findall(r"^(?:Created (\d+) child grid cells|\s*adapted to (\d+) grid cells|\s*grid cells = (\d+)"
                       r"|\s*(\d+) grid cells)\s*$", out, re.M)
    n = next((int(x) for x in cells[-1] if x), None) if cells else None
    return (got[-1] if got else None), n


# ── THE BINARY (served) ─ keep this block. A bare name runs only from PATH, and a SPARTA
#    built in a checkout is often not on it: measured, the placeholder name died on
#    FileNotFoundError.
_env = os.environ.get("SPARTA_BINARY", "")
_spa = (SPARTA if Path(SPARTA).is_file() else shutil.which(SPARTA)
        or (_env if _env and Path(_env).is_file() else None))
if not _spa:
    raise SystemExit(f"SPARTA BINARY: {SPARTA!r} is not a file, not a command on PATH, and "
                     f"SPARTA_BINARY names none. Set SPARTA to the path discover(query='list') prints "
                     f"for SPARTA, after 'SPARTA at'.")
SPARTA = _spa

# ── THE DATA FILES (served) ─ keep this block. SPARTA opens every file a deck names
#    relative to the directory it runs in, and couple() copies the files listed in a
#    participant's data_files into its work_dir before the first iteration.
_dist = Path(SPARTA).resolve().parent.parent / "data" if Path(SPARTA).is_file() else None
for f in (SURF_FILE, SPECIES, VSS):
    if not Path(f).is_file():
        src = next((d / f for d in ([Path(DATA_DIR)] if DATA_DIR else []) + ([_dist] if _dist else [])
                    if (d / f).is_file()), None)
        if src is None:
            sys.stderr.write(f"missing SPARTA data file {f}: not in this directory, not in "
                             f"DATA_DIR ({DATA_DIR or 'unset'})"
                             + (f" and not in the SPARTA distribution's {_dist}" if _dist else "")
                             + ". couple() copies the files listed in this participant's "
                             "data_files into its work_dir before the first iteration; it does "
                             "not read the deck for file names. Run standalone with the file "
                             "beside this script or in DATA_DIR.\n")
            sys.exit(3)
        Path(f).write_bytes(src.read_bytes())

n_elem, cen = read_surf_elements()
imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# ── INTERFACE SELF-CHECK (served) ─ keep this block. Every line of SURF_FILE takes the partner's
#    temperature and sends its flux to the partner. Measured: a far wall listed in SURF_FILE takes
#    the partner's interface temperature, its own wall model is never bound, and the gas between
#    two walls at one temperature carries almost no flux.
_chk_pts = np.asarray((imp or {}).get("coordinates") or [], float)
if _chk_pts.ndim == 2 and len(_chk_pts) >= 2 and _chk_pts.shape[1] >= 2 and len(cen):
    _chk_pts = _chk_pts[:, :2]
    _chk_h = float(np.median(np.linalg.norm(np.diff(_chk_pts, axis=0), axis=1)))
    _chk_d = np.min(np.linalg.norm(cen[:, None, :] - _chk_pts[None, :, :], axis=2), axis=1)
    for _a, _b in zip(_chk_pts[:-1], _chk_pts[1:]):           # and to the segments between them
        _ab = _b - _a
        if _ab @ _ab > 0:
            _s = np.clip((cen - _a) @ _ab / (_ab @ _ab), 0.0, 1.0)
            _chk_d = np.minimum(_chk_d, np.linalg.norm(_a + _s[:, None] * _ab - cen, axis=1))
    # ON THE INTERFACE means at the coordinate identity of the print digits config.json declares (coord_tol of the
    # two point sets' extent and coordinates), as on_surface requires the partner's nodes on these lines: one geometry
    # for both sides (was half a spacing or a quarter of the line, numbers of their own)
    from openpaso_interface import coord_tol
    _chk_all = np.vstack([_chk_pts, np.asarray(SURF_VERTS, float)[:, :2]])
    _chk_tol = coord_tol(_cfg.get("print_digits"), float(np.ptp(_chk_all, axis=0).max()), _chk_all)
    _chk_off = np.where(_chk_d > _chk_tol)[0]
    if _chk_off.size:
        raise SystemExit(
            f"INTERFACE SELF-CHECK: line(s) {', '.join(str(i + 1) for i in _chk_off[:8])} of "
            f"{SURF_FILE} lie off the interface the partner sent: their midpoints are up to "
            f"{_chk_d[_chk_off].max():.3g} from its {len(_chk_pts)} interface points (spaced "
            f"{_chk_h:.3g}), beyond the coordinate identity {_chk_tol:.3g}. Every line of {SURF_FILE} takes the "
            f"partner's temperature through "
            f"{TSURF_IN} and sends its flux to the partner, so {SURF_FILE} holds the interface lines "
            f"and no other wall. A wall with its own temperature is a box face (boundary s, "
            f"bound_modify <face> collide <id>) or a second read_surf after {SURF_FILE}'s, with its "
            f"own group, surf_collide and surf_modify.")

if COUPLED:                                           # SURF_FILE's points on the declared interface (one declaration)
    from openpaso_interface import coord_tol
    _if_d = off_interface(SURF_VERTS, _GAMMA["pieces"])
    _if_tol = coord_tol(_cfg.get("print_digits"), float(np.ptp(SURF_VERTS, axis=0).max()), SURF_VERTS)
    if (_if_d > _if_tol).any():
        _k = int(np.argmax(_if_d))
        raise SystemExit(f"INTERFACE: {SURF_FILE}'s point {SURF_VERTS[_k].tolist()} lies {_if_d[_k]:.3e} from the "
                         f"interface config.json declares, beyond the coordinate identity {_if_tol:.3e}; "
                         f"{int((_if_d > _if_tol).sum())} of its {len(SURF_VERTS)} points do. {SURF_FILE}'s lines are "
                         f"this side's interface lines and lie on the declared interface (one declaration for this "
                         f"side and openPASO's checks). A wall with its own temperature is a box face (boundary s, "
                         f"bound_modify <face> collide <id>) or a second read_surf after {SURF_FILE}'s, with its own "
                         f"group, surf_collide and surf_modify. Nothing was solved")

t_wall = wall_averages(imp, "values", T_INIT if COUPLED else T_WALL)
write_tsurf(t_wall)

it = 0
ctr = Path(".iter")
if ctr.is_file():
    it = int(ctr.read_text().strip() or 0)
ctr.write_text(str(it + 1))
seed = SEED if SEED_MODE == "fixed" else SEED + 1000 * (it + 1)
write_deck(seed)

# ── DECK SELF-CHECK (served) ─ keep this block. It reads the gas the deck's create_particles
#    line makes before SPARTA runs. Measured: nrho written as a count per cell or as a mass density
#    makes 0 particles; an explicit count written in its place can make a gas hundreds of times
#    thinner than the density, or tens of thousands of times denser (its collisions then keep
#    SPARTA busy without end).
_gas = deck_gas(Path(DECK).read_text())
if _gas:
    _V = f"{_gas['volume']:.4g} (the box's {'area' if _gas['dim'] == 2 else 'volume'})"
    _made = _gas["nrho"] * _gas["volume"] / _gas["fnum"]
    _what = (" nrho is the gas's number density, molecules per m^3 (not a mass density, not a count "
             "per cell); fnum is how many molecules one simulated particle stands for. With n 0 "
             "SPARTA makes nrho x V / fnum particles, V the flow volume (in 2-D the area: a 2-D cell "
             "has unit depth), so fnum = nrho x V / (particles per cell x grid cells) gives that many "
             "in each cell.")
    if _gas["n"] == 0 and _made < 1.0:
        raise SystemExit(
            f"DECK SELF-CHECK: create_particles {_gas['mix']} n 0 makes nrho x V / fnum particles, "
            f"and with the nrho {_gas['nrho']:.4g} and fnum {_gas['fnum']:.4g} in effect at that line "
            f"(SPARTA's defaults are 1 and 1 when no global line sets them before it) and V = {_V} "
            f"that is {_made:.3g}: SPARTA would create no particle and run an empty box." + _what)
    # AN EXPLICIT COUNT N STATES THE GAS nrho STATES when it is the count nrho makes, x = nrho x V / fnum, to what the
    # deck's numbers carry. SPARTA TRUNCATES that count: create_particles.cpp assigns nrho x flowvol / fnum to an
    # integer, so n 0 makes floor(x) particles (x = 25000.7 makes "Created 25000", measured). An integer count states
    # x to within one particle, |x - N| < 1 (floor(x), the count SPARTA itself makes, as well as the nearest integer
    # or the ceiling): 1/N of N, the floor's bound, not 1/(2N), the bound of a rounded count, which refused SPARTA's
    # own count (measured). nrho and fnum are held to half a unit of the last digit the deck prints them with
    # (printed_half_unit), SPARTA's flow volume to its own printing. The box's coordinates are taken as the deck's
    # exact geometry: they are the deck's input, read by SPARTA as written, not a printed approximation of another
    # number, so the box's volume carries no printing term. SPARTA'S OWN SUM: the count SPARTA makes over the box comes
    # from the flow volume it adds up in floating point, its n grid cells' volumes, each the product of the d edge
    # lengths of its cell (2d - 1 roundings; the cells' bounds tile the box exactly, create_grid's shared bounds), summed
    # one after another (n - 1 roundings): the sum of positive terms is within gamma_m = m u / (1 - m u) of the box's
    # volume, m = (n - 1) + (2d - 1), u = 2^-53 the unit roundoff of a double (Higham 2002, eq. 4.4, Lemma 3.1 and
    # 3.3), n the cells SPARTA reports making. A flow volume SPARTA prints already holds its own sum. Derived, no number
    # of its own (was a factor 10). V is the box when no surface is read before create_particles (SPARTA then places
    # the count in the whole box), else the flow volume SPARTA computes (sparta_setup); when it prints none, the box,
    # the most the flow volume can be, and only a count denser than nrho is judged.
    if _gas["n"] > 0:
        _N, _h = _gas["n"], 1.0 / _gas["n"]
        _en, _ef = printed_half_unit(_gas["nrho_said"]), printed_half_unit(_gas["fnum_said"])
        _vol, _ev, _both, _sum, _judged = _gas["volume"], 0.0, True, "", True
        _fv, _ncell = sparta_setup(Path(DECK).read_text().splitlines()[:_gas["at"]])
        if _gas["after_surf"] and _fv is not None:
            _vol, _ev = float(_fv), printed_half_unit(_fv)
            _V = (f"{_fv}, the flow volume SPARTA places them in: the box less the bodies the surfaces read "
                  f"before create_particles enclose, as SPARTA prints it for the deck's lines before that line")
            print(f"DECK SELF-CHECK: SPARTA's flow volume before create_particles: {_fv}")
        else:
            if _gas["after_surf"]:
                _V += ", the most the flow volume can be: SPARTA printed no flow volume before create_particles"
                _both = False
            if _ncell is None:                       # no cell count: the rounding of SPARTA's sum has no bound
                _judged = False
                print("DECK SELF-CHECK: SPARTA printed no grid cell count before create_particles, so the rounding "
                      "of the flow volume it sums over its cells has no bound here: the explicit count is not judged")
            else:
                _m = (_ncell - 1) + (2 * _gas["dim"] - 1)
                _ev = _m * (np.finfo(float).eps / 2) / (1 - _m * (np.finfo(float).eps / 2))
                _sum = f"; V as SPARTA sums it over its {_ncell} cells: gamma_{_m} = {_ev:.2g} (Higham eq. 4.4)"
    if _gas["n"] > 0 and _judged:
        _r = _gas["nrho"] * _vol / _gas["fnum"] / _N
        _lo = (1 - _h) * (1 - _en) * (1 - _ev) / (1 + _ef)
        _hi = (1 + _h) * (1 + _en) * (1 + _ev) / (1 - _ef)
        if _r < _lo or (_both and _r > _hi):
            raise SystemExit(
                f"DECK SELF-CHECK: create_particles {_gas['mix']} n {_N} makes {_N} particles in all, not per "
                f"cell. With fnum {_gas['fnum']:.6g} they are a gas of N x fnum / V = {_N * _gas['fnum'] / _vol:.6g} "
                f"molecules per m^3 (V = {_V}), while the nrho in effect at that line is {_gas['nrho']:.6g}: the "
                f"deck states two densities. The count that nrho makes is nrho x V / fnum = {_r * _N:.6g}. An "
                f"integer count states it to within one particle (SPARTA truncates nrho x V / fnum to an integer: "
                f"1/N = {_h:.2g} of N), and nrho and fnum to half a "
                f"unit of the last digit the deck prints them with ({_gas['nrho_said'] or 'the default 1'}: "
                f"{_en:.2g}; {_gas['fnum_said'] or 'the default 1'}: {_ef:.2g}"
                + (_sum or (f"; V as SPARTA prints it: {_ev:.2g}" if _ev else ""))
                + f"), so (nrho x V / fnum) / N lies within [{_lo:.6g}, {_hi:.6g}] when the two agree"
                + ("" if _both else " (only a count denser than nrho can be judged against the box)")
                + f"; it is {_r:.6g}." + _what)

# ── THE RUN (served) ─ keep this block. SPARTA's console is passed through: the
#    per-level run log your task asks for is that console, and a log carrying only
#    this wrapper's prose cannot establish which code ran on this side.
Path(FLUX_OUT).unlink(missing_ok=True)
r = subprocess.run([SPARTA, "-in", DECK], capture_output=True, text=True, timeout=3600)
if r.stdout:
    print(r.stdout, end="")
if r.stderr:
    sys.stderr.write(r.stderr)
if r.returncode != 0 or not Path(FLUX_OUT).is_file():
    _said = [l.strip() for l in (r.stdout or "").splitlines() if l.startswith("ERROR")]
    sys.stderr.write(f"SPARTA failed rc={r.returncode}"
                     + (f": {_said[-1]}" if _said else "")
                     + ("" if r.returncode else f", and wrote no {FLUX_OUT}: the deck's dump surf "
                        f"must write that file") + "\n")
    sys.exit(1)

# ── PARTICLE SELF-CHECK (served) ─ keep this block. SPARTA gives no error when no
#    grid cell lies on the flow side of a surface line: read_surf prints
#    "<a> <b> <c> = cells outside/inside/overlapping surfs" with a = 0,
#    create_particles makes 0 particles, the run ends "with 0 particles" and exits
#    0, and every tally in the dump is zero. Read from SPARTA's own console (r).
_chk_con = str(getattr(r, "stdout", "") or "")
_chk_cells = re.findall(r"^\s*(\d+) (\d+) (\d+) = cells outside/inside/overlapping surfs",
                        _chk_con, re.M)
_chk_np = re.findall(r"^Loop time of .* with (\d+) particles", _chk_con, re.M)
_chk_made = re.findall(r"^Created (\d+) particles", _chk_con, re.M)
if _chk_cells and int(_chk_cells[-1][0]) == 0:
    raise SystemExit(
        f"PARTICLE SELF-CHECK: read_surf reported 0 cells outside the surfaces "
        f"('{' '.join(_chk_cells[-1])} = cells outside/inside/overlapping surfs'): every grid "
        f"cell is inside a body, so there is no gas"
        + (f" (create_particles made {_chk_made[-1]} particles)" if _chk_made else "")
        + ". SPARTA puts the gas on the side a line's normal points to, N = (0,0,1) x "
        f"(p2 - p1): walking from p1 to p2, the gas is on your left. Swap p1 and p2 of each "
        f"line in {SURF_FILE} whose gas is on its right, and run again.")
if _chk_np and int(_chk_np[-1]) == 0:
    raise SystemExit(
        "PARTICLE SELF-CHECK: SPARTA ran to the end with 0 particles, so every tally it wrote "
        "is zero. "
        + (f"read_surf reported {int(_chk_cells[-1][0])} cells outside the surfaces, so the "
           "gas has room; " if _chk_cells else "")
        + (f"create_particles made {_chk_made[-1]} particles. " if _chk_made else
           "no create_particles line ran. ")
        + ("With 'Created 0 particles': create_particles <mix> n 0 makes nrho x V / fnum "
           "particles, V the flow volume, with the nrho and fnum in effect at that line. SPARTA's "
           "defaults 1 and 1 hold when no 'global nrho <n> fnum <F>' comes before it, and a nrho "
           "written as a mass density or as a count per cell makes the count fall below one "
           "(nrho is molecules per m^3). " if _chk_made and int(_chk_made[-1]) == 0 else
           "None of them was left at the end; the end-of-run lines 'Boundary exits' and "
           "'Particles stuck' count where they went. " if _chk_made else "")
        + "Read the console above before changing anything else.")
# THE GAS THIS RUN SIMULATED, from SPARTA's own console: particles, grid cells and, with the
# deck's fnum, the density N x fnum / V. A deck with a collide command whose run made no
# collision attempt ran a collisionless gas: measured on coupled runs, far fewer particles
# than grid cells (two particles share a cell too rarely), and a hundred particles per cell that
# stood for a gas whose nrho was written as a mass density (a near vacuum); both coupled to a
# wrong flux.
_chk_grid = re.findall(r"^Created (\d+) child grid cells", _chk_con, re.M)
_chk_fv = re.findall(r"^\s*\S+\s+(\S+) = cell-wise and global flow volume", _chk_con, re.M)
_chk_att = re.findall(r"^Collide attempts\s*=\s*(\d+)", _chk_con, re.M)
if _chk_np and int(_chk_np[-1]) > 0:
    _n = int(_chk_np[-1])
    _cells = int(_chk_grid[-1]) if _chk_grid else 0
    _gasline = f"GAS: {_n} particles" + (f" in {_cells} grid cells ({_n / _cells:.3g} per cell)"
                                         if _cells else "")
    if _gas:
        try:
            _vol = float(_chk_fv[-1]) if _chk_fv else _gas["volume"]
        except ValueError:
            _vol = _gas["volume"]
        _gasline += (f", each standing for fnum = {_gas['fnum']:.4g} molecules: a gas of N x fnum / V"
                     f" = {_n * _gas['fnum'] / _vol:.4g} molecules per m^3 (V = {_vol:.4g}, the flow "
                     f"volume)")
    print("\n" + _gasline)
    _collides = any(l.split("#")[0].split()[:1] == ["collide"] for l in Path(DECK).read_text().splitlines())
    if _collides and _chk_att and int(_chk_att[-1]) == 0:
        raise SystemExit(
            f"PARTICLE SELF-CHECK: SPARTA made 0 collision attempts in this run although the deck "
            f"has a collide command, so its gas never collided: it ran as a free-molecular gas. "
            f"{_gasline}. SPARTA tries pairs of particles of one grid cell, so a cell with one "
            f"particle or none makes no pair, and the pairs it tries grow with the gas's density. "
            f"Compare that density with your gas's number density, and the count per cell with "
            f"several, before you couple this side.")
# THE RUN-LOG CONTRACT LINE, in this code's own currency. A DSMC cell refines by
# PARTICLE COUNT on a fixed grid, not by adding cells, so the `NDOF = <integer>`
# line the log contract asks for carries the particle count SPARTA reported at the
# end of the run -- the number that grows between your levels.
if _chk_np:
    print(f"\nNDOF = {int(_chk_np[-1])}")

a = parse_dump(FLUX_OUT, n_elem)
q_out = a[:, 5]          # etot: net energy flux INTO the wall = OUT of the gas
t_used = a[:, 6]

if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    # ── EXPORT SELF-CHECK ─ keep this block. An export that is not finite is
    #    worthless however well the iteration behaved, and a tally that came out
    #    identically zero still couples, still converges and still hands in tidy
    #    levels. The DSMC tally is the load the solid sees.
    _chk_vals = np.asarray(q_out, float).ravel()
    if not np.isfinite(_chk_vals).all():
        raise SystemExit("EXPORT SELF-CHECK: non-finite etot in the surf dump, so "
                         "nothing was exported")
    if _chk_vals.size and np.abs(_chk_vals).max() == 0.0:
        raise SystemExit("EXPORT SELF-CHECK: every exported etot is exactly zero: no "
                         "particle collision was tallied on these surface elements in "
                         "the sampling window. Read the 'Created <N> particles' line "
                         "and the read_surf line '<a> <b> <c> = cells outside/inside/"
                         "overlapping surfs' in SPARTA's console; do not couple on")

    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "wall_temperature",
        "n_points": int(len(SURF_VERTS)),
        "coordinates": [[float(x), float(y)] for x, y in SURF_VERTS],
        "cells": SURF_CELLS,     # SURF_FILE's lines in id order, each [p1, p2] as rows of coordinates (VTK line order)
        "degree": 0,             # SPARTA's surface data are constant on each line: values and fluxes one row per line
        "cell_dim": 1,
        "values": [float(v) for v in t_used],
        "normal_fluxes": [float(v) for v in q_out],
    }), indent=2))
print(f"SPARTA it={it+1} seed={seed} n={n_elem} T_wall=[{t_wall.min():.2f},"
      f"{t_wall.max():.2f}] sum(etot)={q_out.sum():.6e} mean={q_out.mean():.6e}")
