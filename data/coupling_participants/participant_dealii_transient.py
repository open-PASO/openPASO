"""deal.II TRANSIENT participant for the openPASO `couple` driver.

Transient conduction  rhoc dT/dt - div(k grad T) + c T = f(x, y, t)  on one
rectangular subdomain, marched over the whole window T_START -> T_END in
N_STEPS steps of the theta scheme per run (THETA = 0.5 is Crank-Nicolson,
second order). CONTRACT (do not change): runs in its work_dir with no
arguments; a coupled side reads imports.json (written every iteration; it is `{}` on
iteration 1), writes exports.json LAST.

THIS WRAPPER HAS NO HOLE. The solve is the C++ program dealii_side_transient.cc
beside it, whose five marked holes are yours; write_participant_contract(...,
variant='transient') writes it and its CMakeLists.txt next to this file. The
wrapper writes the program's input, builds the program (the build block below),
runs it, and turns its output into exports.json and the per-level dumps.

TIME COUPLING: WAVEFORM. One run exchanges the whole interface trace,

    values[i][n]        = T at interface point i at t^(n+1)
    normal_fluxes[i][n] = the THETA-AVERAGED outward flux density over step n

both (n_points, N_STEPS): the protocol of participant_fenics_transient.py, whose
docstring gives the reasons, and the two interoperate. Both participants must be
given the same time interval (config.json's t0, t_end), N_STEPS and THETA: the
exchange carries no time axis, and a partner trace with another number of time
levels stops this script.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, rhoc, the reaction, the source, the outer data, the initial data and the time interval t0, t_end) come
#    from config.json alone, read by the served block below, and a datum config.json does not state stops this
#    script before it solves, naming the key; the program checks your hole 4 against the outer data it is told.
#    As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
N_STEPS   = 20            # SETTING: steps in the time interval ─┐ BOTH participants must be given the same two
THETA     = 0.5           # SETTING: 0.5 Crank-Nicolson        ─┘ (1.0 backward Euler); config.json's time_scheme wins
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh (config.json's nx, ny set it per level)
Q_INIT    = 0.0           # SETTING: iteration-1 flux on the Neumann role (the Dirichlet role starts from T_INITIAL)
DEAL_II_DIR = ""          # SETTING: the deal.II build or install tree discover(query='list') names;
                          # "" leaves it to the DEAL_II_DIR environment variable
# ─────────────────────────────────────────────────────────────────────────

DEALII_SRC = "dealii_side_transient.cc"       # the served program, holes filled, beside this file
DEALII_EXE = "./build/dealii_side_transient"  # what the build below makes of it


def _partner_block(imp):
    """The partner's block from imports.json, by the name the driver actually used."""
    if not isinstance(imp, dict) or not imp:
        return None
    if PARTNER in imp:
        return imp[PARTNER] or None
    others = [k for k in imp if isinstance(imp.get(k), dict)]
    if len(others) == 1:     # named differently in couple(...) than here: read it, say so
        print(f"NOTE: PARTNER is {PARTNER!r} but imports.json is keyed {others[0]!r} "
              f"-- reading that block; align PARTNER with the name in your "
              f"couple(...) call.", file=sys.stderr)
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
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    return _partner_block(d)


# ── THE PER-LEVEL RULE AND THE PROBLEM'S DATA (served). ./config.json (and the
#    OPENPASO_CONFIG_JSON a multi-level call hands over) may carry "level", "nx",
#    "ny", "degree", "n_steps" -- a space-time study refines dt with h, so each level
#    carries its own n_steps, and the partner must be given the same -- the side's
#    time_scheme (backward_euler or crank_nicolson; theta, where stated, must agree),
#    and the problem's data, from config.json alone: x0, x1, y0, y1; the interface
#    (the block below); k; rhoc; reaction; t0, t_end; outer (the outer-data block
#    below); initial ({"u": a number, or a string in x and y}); source_expr (a string
#    in x, y and t, `^` allowed).
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL, NX, NY = int(_cfg.get("level", LEVEL)), int(_cfg.get("nx", NX)), int(_cfg.get("ny", NY))
        N_STEPS = int(_cfg.get("n_steps", N_STEPS))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (Q1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
# THE PROBLEM'S DATA COME FROM config.json ALONE: openpaso_interface.problem_data is the one reader, and a datum this
# contract needs that config.json does not state stops it here, naming the key. It sets X0, X1, Y0, Y1 (the box x0 ..
# y1; a domain stated by "regions" stops it), K (k: one number or the 2x2 matrix; None where config.json states k as an
# expression: the program's coefficient(p), hole 2, builds it, a single side's only), RHO_C (rhoc), REACTION (0 where
# config.json states no "reaction": the equation's term absent), T_START and T_END (t0, 0 where config.json states none,
# and t_end), T_INITIAL (initial {"u": ...}, a function of x, y), F_SRC (source_expr in x, y and t, one for the whole
# side: the program reads its samples) and T_OUTER (outer, read in its form by the outer-data block below).
# A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
# EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their shape;
# on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that code's
# functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region by the
# point and takes numbers and arrays only.
from openpaso_interface import NO_REGIONS_SAMPLED, problem_data   # the one reader: box, k (number, 2x2), rhoc,
try:                                              # t0, t_end, initial, source_expr
    _D = problem_data(_cfg, transient=True, k_forms=("number", "matrix"),
                      need=("box", "k", "rhoc", "t_end", "initial", "source_expr", "outer"),
                      regions=NO_REGIONS_SAMPLED)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge of its box (box_edge).
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side. The program is told "interface none": no face carries INTERFACE_ID, and every
#    boundary edge is a non-interface edge held at the outer value at every step.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None                        # the interface line (axis "x": x = IFACE_X): a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
if str(_cfg.get("side", "")).strip().lower() in ("dirichlet", "neumann"):
    SIDE = str(_cfg["side"]).strip().lower()
PARTNER = str(_cfg.get("partner") or PARTNER).strip()
K, RHO_C, REACTION, T_START, T_END = _D["k"], _D["rhoc"], _D["reaction"], _D["t0"], _D["t_end"]
K_EXPR = None if K is not None else str(_cfg["k"])
# THE TIME SCHEME config.json declares ("time_scheme", the name openPASO's checks read): backward_euler is theta = 1,
# crank_nicolson theta = 1/2; a stated theta must agree; neither stated: your THETA setting (openpaso_interface.
# declared_theta)
from openpaso_interface import declared_theta
THETA, _why_th = declared_theta(_cfg, THETA)
if THETA is None:
    raise SystemExit(f"TIME SCHEME: {_why_th}. Nothing was solved")
T_OUTER, T_INITIAL, F_SRC = _cfg.get("outer"), _D["initial"], _D["source"]   # outer: read by the block below
_K4 = [] if K is None else [float(K)] if np.ndim(K) == 0 else [float(v) for v in np.asarray(K, float).ravel()]
if K is not None and len(_K4) not in (1, 4):
    sys.exit(f"config.json's k must be a number or a 2x2 matrix, not {K!r}")
# a k that varies is the program's coefficient(p), hole 2: a single side's only (problem_data stopped a coupled side)
if K_EXPR is not None:
    print(f"NOTE: config.json's k is {K_EXPR!r}, a k that varies: write it as coefficient(p) in the program's "
          f"hole 2; the program is told \"k none\", so in.K is not a number")
print(_D["said"])
print(f"TIME: window {T_START:g} to {T_END:g} in {N_STEPS} steps, theta = {THETA:g} "
      f"(time_scheme {_cfg.get('time_scheme') or 'not stated: your THETA setting'})")
AX = 0 if IFACE_AXIS == "x" else 1     # the coordinate the interface FIXES; AL runs ALONG it
AL = 1 - AX

# ── THE OUTER DATA (served) ─ keep this block. T_OUTER (config.json "outer") in the problem file's form: a number or
#    an expression in x, y and t holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y, t), or to None where the
#    edge is natural; no outer data, or an edge the per-edge data do not name, stops this script: it is never guessed.
#    The program is told the held edges ("held") and the data on the grid at every time level ("outer"), and checks
#    hole 4 against both.
from openpaso_interface import FACE_OF, box_pieces, coord_tol, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, names=("x", "y", "t"), key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))
_TOL_BOX = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])


def _on_held(x, y):
    """True where (x, y) lies on an outer edge the outer data hold (the coordinate identity of the print digits)."""
    return any(_g is not None and abs((x, y)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]])
               <= _TOL_BOX for _p, _g in OUTER.items())


def sample(imp, key):
    """The partner's data as (s, [v_1 .. v_N]) rows sorted by s, s the
    coordinate along the interface: one column per step. On iteration 1
    (nothing imported yet) the Dirichlet role holds T_INITIAL along the
    interface at every step, the Neumann role applies Q_INIT. The program
    interpolates each column at its own interface points."""
    if not imp or not imp.get("coordinates"):
        n_along = (NY if AX == 0 else NX) * DEGREE + 1
        ss = np.linspace(Y0, Y1, n_along) if AX == 0 else np.linspace(X0, X1, n_along)
        xy = (0.0 * ss + IFACE_X, ss) if AX == 0 else (ss, 0.0 * ss + IFACE_X)
        first = (np.broadcast_to(np.asarray(T_INITIAL(*xy), float), ss.shape) if SIDE == "dirichlet"
                 else np.full(ss.shape, float(Q_INIT)))
        return [(float(s), [float(v)] * N_STEPS) for s, v in zip(ss, first)]
    ss = [float(c[AL]) for c in imp["coordinates"]]
    vs = np.asarray(imp.get(key) if imp.get(key) is not None else [], float)
    if vs.ndim == 2 and vs.shape == (len(ss), N_STEPS):
        # every step's trace projected onto this side's interface support points (degree DEGREE)
        from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
        _OWN_S = list(np.linspace(*((Y0, Y1) if AX == 0 else (X0, X1)), (NY if AX == 0 else NX) * DEGREE + 1))
        # their cells in VTK order (a line cell [end, end, mid] at degree 2), and the partner's declared ones
        _OWN_C = [[DEGREE * e, DEGREE * e + DEGREE] + list(range(DEGREE * e + 1, DEGREE * e + DEGREE))
                  for e in range(NY if AX == 0 else NX)]
        _pv = np.asarray(apply_trace(_OWN_S, ss, vs.tolist(), DEGREE, imp.get("degree"), key == "values",
                                     _OWN_C, imp.get("cells")), float)
        return [(float(s), _pv[i].reshape(-1).tolist()) for i, s in enumerate(_OWN_S)]
    # A TRACE OF ANOTHER SHAPE STOPS THIS SCRIPT: falling back would turn a
    # mismatched window, or a steady partner, into a run that converges to the
    # iteration-1 guess at the interface with nothing saying the data was dropped.
    got = f"shape {vs.shape}" if vs.size else "nothing"
    sys.exit(f"THE PARTNER'S {key!r} CANNOT BE READ AS ONE ROW OF {N_STEPS} STEPS PER INTERFACE POINT: "
             f"it has {got} for {len(ss)} points, and this side's window has N_STEPS = {N_STEPS}. "
             + ("A partner that exports one value per point is a steady contract; a time-dependent "
                "coupling uses variant='transient' on both sides. " if vs.ndim == 1 and vs.size == len(ss) else
                "The exchange carries no time axis, so a trace of another length is the only sign of a "
                "mismatched window: give both participants the same t0, t_end, N_STEPS and THETA "
                "(and the same n_steps in config.json when a level sets it). " if vs.ndim == 2 else
                f"On the {SIDE} role this side reads the partner's {key!r}, which a "
                f"{'neumann' if SIDE == 'dirichlet' else 'dirichlet'} partner exports: check the two SIDEs. "))


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports
rows = sample(imp, "values" if SIDE == "dirichlet" else "normal_fluxes") if COUPLED else []

# ── THE PROGRAM, BUILT WHEN IT IS MISSING OR OLDER THAN ITS SOURCE (served) ──
#    cmake -S . -B build -DDEAL_II_DIR=<tree> -DCMAKE_BUILD_TYPE=Release, then
#    make -C build, with these six lines as CMakeLists.txt:
#        cmake_minimum_required(VERSION 3.13)
#        find_package(deal.II 9.0 REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
#        deal_ii_initialize_cached_variables()
#        project(dealii_side_transient CXX)
#        add_executable(dealii_side_transient dealii_side_transient.cc)
#        deal_ii_setup_target(dealii_side_transient)
#    <tree> is the deal.II build or install tree discover(query='list') and
#    write_participant_contract name: set DEAL_II_DIR above to it. A compile
#    that reads /usr/include/deal.II builds against a system package (or ran
#    without deal_ii_setup_target), whatever cmake's "Using the deal.II-..."
#    line said; the program's version check stops an older one.
_exe, _src, _cml = Path(DEALII_EXE), Path(DEALII_SRC), Path("CMakeLists.txt")
if _src.is_file() and (not _exe.is_file() or _exe.stat().st_mtime < max(
        _src.stat().st_mtime, _cml.stat().st_mtime if _cml.is_file() else 0.0)):
    _dir = DEAL_II_DIR or os.environ.get("DEAL_II_DIR", "")
    for _cmd in (["cmake", "-S", ".", "-B", "build", "-DCMAKE_BUILD_TYPE=Release"]
                 + ([f"-DDEAL_II_DIR={_dir}"] if _dir else []), ["make", "-C", "build", "-j4"]):
        _b = subprocess.run(_cmd, capture_output=True, text=True)
        _log = (_b.stdout + "\n" + _b.stderr).replace(str(Path.cwd()) + "/", "").splitlines()
        for _ln in (ln for ln in _log if "Using the deal.II" in ln):
            print(_ln)                                    # which deal.II the build found
        if _b.returncode != 0:
            _err = [ln for ln in _log if " error: " in ln or "CMake Error" in ln or "undefined reference" in ln]
            _usr = any("/usr/include/deal.II" in ln for ln in _err)
            sys.exit(f"BUILD FAILED at `{' '.join(_cmd[:2])}`. The first errors:\n"
                     + "\n".join((_err or _log[-15:])[:12]) + "\n"
                     + ("The compile read /usr/include/deal.II: that is a system deal.II, not the tree "
                        "to build against. Set DEAL_II_DIR above to the tree discover(query='list') "
                        "names, and keep deal_ii_setup_target in CMakeLists.txt." if _usr else
                        "The LINK failed: the first 'undefined reference' names a call that compiled "
                        "and that deal.II defines for other arguments." if "undefined reference" in "".join(_err) else
                        f"Fix the FIRST one; it names the line of {DEALII_SRC}."
                        + (" A name a hole leaves, missing where the lines after it use it (the hole left "
                           "empty, or the name declared inside a { } block), fails exactly so."
                           if "was not declared" in "".join(_err) else "")
                        if " error: " in "".join(_err) else
                        "If cmake did not find deal.II, set DEAL_II_DIR above to the build or "
                        "install tree discover(query='list') names."))
if not _exe.is_file():
    sys.exit(f"no program at {DEALII_EXE}, and no {DEALII_SRC} and CMakeLists.txt beside this "
             f"script to build it from: write_participant_contract(solver='dealii', ..., "
             f"variant='transient') writes them.")

# ── THE PROGRAM'S INPUT (served; dealii_side_transient.cc documents the same lines) ──
nfx, nfy = NX * DEGREE + 1, NY * DEGREE + 1      # the grids run through the mesh nodes
gx, gy = np.meshgrid(np.linspace(X0, X1, nfx), np.linspace(Y0, Y1, nfy))
TIMES = T_START + (T_END - T_START) / N_STEPS * np.arange(N_STEPS + 1)    # t^0 .. t^N
_grid = lambda fn, *t: np.broadcast_to(np.asarray(fn(gx, gy, *t), float), gx.shape)   # noqa: E731
fsrc = [_grid(F_SRC, t) for t in TIMES]
_g = lambda v: f"{float(v):.17g}"                # noqa: E731 -- full precision, plain float
_block = lambda a: "\n".join(" ".join(map(repr, row)) for row in np.asarray(a, float).tolist())   # noqa: E731
# THE OUTER DATA ON THE SAME GRID, at every time level: each held edge's data at the grid points on it, the first held
# edge's elsewhere (one function of the point where the data are one number or one expression; the program reads the
# grid only on the held edges)
_held_edges = [_p for _p, _f in OUTER.items() if _f is not None]


def _outer_grid(t):
    out = np.zeros_like(gx)
    for _i, _p in enumerate(_held_edges):
        _ax, _end = FACE_OF[_p]
        _on = (np.abs((gx, gy)[_ax] - ((X0, X1), (Y0, Y1))[_ax][_end]) <= _TOL_BOX) | (_i == 0)
        out = np.where(_on, _grid(OUTER[_p], t), out)
    return out


lines = [f"side {SIDE if COUPLED else 'none'}", "k " + (" ".join(_g(v) for v in _K4) or "none"), f"rhoc {_g(RHO_C)}",
         f"reaction {_g(REACTION)}", f"box {_g(X0)} {_g(X1)} {_g(Y0)} {_g(Y1)}",
         f"interface {IFACE_AXIS} {_g(IFACE_X)}" if COUPLED else "interface none",
         "held " + (" ".join(_held_edges) or "none"), f"mesh {int(NX)} {int(NY)}", f"degree {DEGREE}",
         f"level {LEVEL}", f"time {_g(T_START)} {_g(T_END)} {int(N_STEPS)} {_g(THETA)}",
         f"samples {len(rows)} {N_STEPS}"]
lines += [f"{_g(s)} " + " ".join(map(repr, map(float, vals))) for s, vals in rows]
lines += [f"initial {nfx} {nfy}", _block(_grid(T_INITIAL))]
lines += [f"source {nfx} {nfy} {N_STEPS + 1}"] + [_block(f) for f in fsrc]
lines += [f"outer {nfx} {nfy} {N_STEPS + 1}"] + [_block(_outer_grid(t)) for t in TIMES]
# THE DECLARED SOLVER TOLERANCE, for the program's solve check: a bound on its backward error only for the test
# config.json "solver_test" names, "relative_residual_2norm" (||b - A u||_2 <= solver_tol ||b||_2, unpreconditioned,
# on the system of the dofs no condition holds, with the held values moved to its right-hand side, from a zero
# guess there);
# any other test, or none: no line, and the program reports its backward error without judging it. solver_tol 0
# declares a direct solve, with any test or none: its line is written, and the program holds the held dofs, whose
# values a direct solve imposes, at the floating-point zero and reports the backward error of the other rows
try:
    _direct = not float(_cfg.get("solver_tol")) > 0
except (TypeError, ValueError):
    _direct = False
if (_cfg.get("solver_tol") not in (None, "")
        and (_direct or str(_cfg.get("solver_test") or "").strip().lower() == "relative_residual_2norm")):
    lines.append(f"solver_tol {_g(_cfg['solver_tol'])}")
if _cfg.get("print_digits") not in (None, ""):          # the program's coordinate identity, coord_tol (as below)
    lines.append(f"print_digits {int(_cfg['print_digits'])}")
Path("dealii_input.txt").write_text("\n".join(lines) + "\n")

for _old in ("dealii_interface.txt", "dealii_field.txt", "dealii_steps.txt", "dealii_cells.txt",
             "dealii_interface_cells.txt"):
    Path(_old).unlink(missing_ok=True)
_if_out = Path("dealii_interface.txt").resolve()        # absolute paths: no cwd dependence
import resource as _resource                     # what a killed run held, and how long it ran
import time as _time
_rss_before, _t_run = _resource.getrusage(_resource.RUSAGE_CHILDREN).ru_maxrss, _time.monotonic()
r = subprocess.run([str(_exe.resolve()), str(Path("dealii_input.txt").resolve()), str(_if_out)],
                   capture_output=True, text=True)
_t_run = _time.monotonic() - _t_run
# THE PROGRAM'S OWN CONSOLE, passed through on every run: the per-level run log
# is that console, and its `NDOF = <n>` line comes from the program.
print(r.stdout, end="")
sys.stderr.write(r.stderr)
if r.returncode < 0:          # killed by a signal: a crash inside the program, or a stop from outside
    import signal as _signal
    if -r.returncode in (_signal.SIGKILL, _signal.SIGTERM):
        # A SIGNAL FROM OUTSIDE IS NOT A CRASH (measured: a program whose hole 1 refined its mesh nx + ny
        # times took all of the host's memory, and the kernel killed it after eight minutes; this text
        # called that a crash inside the program and sent the run to a DEBUG build). What the run measured
        # is said instead: how long it ran, the most memory it held, and whether it got past hole 1.
        _rss = _resource.getrusage(_resource.RUSAGE_CHILDREN).ru_maxrss      # kB: the largest child's peak
        sys.exit(f"the deal.II program was KILLED BY {_signal.Signals(-r.returncode).name} (return code "
                 f"{r.returncode}) after {_t_run:.0f} s"
                 + (f", holding {_rss / 2 ** 20:.1f} GB of memory at its peak" if _rss > _rss_before else "")
                 + ": that signal comes from outside the program. The kernel sends SIGKILL to a program that "
                   "takes the host's memory, and a time limit sends it too; a crash inside the program ends "
                   "with SIGSEGV or SIGABRT instead, and a DEBUG build does not name this. "
                 + ("It printed no 'NDOF = ' line: it was stopped before it numbered its dofs, in hole 1 or "
                    "the served lines just after it." if "\nNDOF = " not in "\n" + r.stdout else
                    "It printed its 'NDOF = ' line, so it got past hole 1; its last lines are above."))
    _debug = _cml.is_file() and re.search(r"^\s*target_compile_definitions\s*\([^)#]*\bDEBUG\b",
                                          _cml.read_text(), re.M)
    # DEBUG REACHES DEAL.II'S HEADERS, NOT ITS LIBRARY (measured on this install: a SparseMatrix
    # copy-constructed from a filled one is left empty, and the call that uses it crashes with no
    # message with DEBUG on as with it off).
    _said = "An error occurred in line" in r.stderr
    sys.exit(f"the deal.II program was KILLED BY {_signal.Signals(-r.returncode).name} (return code "
             f"{r.returncode}): a crash inside the program, not an install fault. "
             + ("This build has DEBUG on (the target_compile_definitions line of CMakeLists.txt), which turns "
                "on the checks in deal.II's headers: the one that failed is on the stderr above ('An error "
                "occurred in line' and the violated condition)." if _debug and _said else
                "This build has DEBUG on (the target_compile_definitions line of CMakeLists.txt) and no deal.II "
                "check printed: DEBUG turns on the checks in deal.II's headers, not the ones compiled into its "
                "library. Measured to crash so with DEBUG on: a SparseMatrix copy-constructed from a filled one, "
                "which is left empty (build the copy on sparsity, then copy_from), copy_from into a SparseMatrix "
                "never built on a pattern, and an unsized index vector handed to get_dof_indices." if _debug else
                "This build is a Release build, which asserts nothing: an FEValues accessor whose update "
                "flag was not requested, an unsized index vector, or a SparseMatrix copy-constructed from a "
                "filled one (it is left empty) crashes with no message. Uncomment the "
                "target_compile_definitions(... PRIVATE DEBUG) line in CMakeLists.txt and run again: "
                "deal.II's header checks then name a missing flag; the empty matrix and the unsized "
                "vector crash with no message even then."))
if r.returncode != 0 or (COUPLED and not _if_out.is_file()):
    sys.exit(f"the deal.II program failed (return code {r.returncode}); its own message is above")
# A PROGRAM THAT NEVER SAW THE SOURCE RETURNS THE BOUNDARY-DATA-ONLY ANSWER WITH NO
# ERROR; the served one checks its `source` against the samples and says so.
if max(float(np.abs(f).max()) for f in fsrc) > 0.0 and "\nSOURCE on" not in "\n" + r.stdout:
    sys.exit(f"F_SRC is non-zero and the program at {DEALII_EXE} did not print 'SOURCE on': "
             f"it is not the served program, or older than this input. Rebuild it from {DEALII_SRC}.")

if COUPLED:                                          # the n = 1 case has no interface lines
    _rows = np.loadtxt("dealii_interface.txt", ndmin=2)
    if _rows.size == 0 or _rows.shape[1] != 2 + 3 * N_STEPS:
        sys.exit(f"the deal.II program wrote {_rows.shape[1] if _rows.size else 0} numbers per interface line; "
                 f"x, y, the trace at each of the {N_STEPS} steps, the flux over each and the scale of each "
                 f"step's residual were expected ({2 + 3 * N_STEPS}); a program built before it wrote that "
                 f"scale is rebuilt from its source")
    coords = _rows[:, :2].tolist()
    temps, fluxes = _rows[:, 2:2 + N_STEPS], _rows[:, 2 + N_STEPS:2 + 2 * N_STEPS]


def declared_cells(name, dim):
    """The program's cells file `name` in VTK order (openpaso_interface.vtk_permutation), from the unit support
    points of fe's own dof order that its first line states ("# ...", dim coordinates each): never from the nodes'
    positions."""
    from openpaso_interface import vtk_permutation
    with open(name) as fh:
        ref = [float(v) for v in fh.readline().lstrip("#").split()]
    perm = vtk_permutation([ref[i:i + dim] for i in range(0, len(ref), dim)])
    return [[c[i] for i in perm] for c in np.loadtxt(name, dtype=int, ndmin=2).tolist()]


if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    # the density of the program's flux functional (openpaso_density) on its interface cells (the program's interface
    # faces): an end the outer condition also holds (on an outer edge the outer data hold) drops its row, its value the
    # degree-k polynomial through the next k + 1 nodes
    from openpaso_density import trace_density
    iface_cells = declared_cells("dealii_interface_cells.txt", 1)
    _end_held = [_j in (0, len(_rows) - 1) and _on_held(_rows[_j, 0], _rows[_j, 1]) for _j in range(len(_rows))]
    fluxes = np.asarray(trace_density(_rows[:, AL].tolist(), iface_cells, fluxes.tolist(), _end_held))
    print(f"[dealii-transient {SIDE}] iface n={len(coords)} steps={N_STEPS} dt={(T_END - T_START) / N_STEPS:.6g} "
          f"theta={THETA:g} T(t_end)=[{temps[:, -1].min():.6g},{temps[:, -1].max():.6g}] "
          f"q(last step)=[{fluxes[:, -1].min():.6g},{fluxes[:, -1].max():.6g}]")

    # ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
    #    fine and are worthless: a non-finite field; a Neumann side whose recovered
    #    load is zero in floating point where one was imported (the no-load answer,
    #    a flux of ~0); and a flux that is the partner's
    #    array negated instead of a recovery from THIS side's own system.
    _chk_vals = np.asarray(temps, float).ravel()
    _chk_flux = np.asarray(fluxes, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                         "the solve did not produce a usable field, so nothing was "
                         "exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (|A||u| + |b|)_i, the
    # scale of a computed residual (Higham 2002, the componentwise bound for a computed residual; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (one measured cause: an interface measure covering no facet). An import
    # whose own load is zero by that rule cannot be told from round-off, and nothing is said (measured: a flux of
    # 1e-15).
    def _cell_load(pos, cells, q):
        """int g_h phi_i ds at every interface node: g_h the function of the nodal values q on this side's own interface
        cells (index lists into pos, their degree k from their node count), phi_i the Lagrange basis on each cell's node
        positions pos (along the interface), by the cell's (k + 1)-point Gauss rule (exact: the integrand has degree 2k)."""
        pos, q = np.asarray(pos, float), np.asarray(q, float)
        f = np.zeros_like(q)
        for c in cells:
            c = np.asarray(c, int)
            t, k = pos[c], len(c) - 1
            xg, wg = np.polynomial.legendre.leggauss(k + 1)
            lo_, hi_ = float(t.min()), float(t.max())
            xq = 0.5 * (lo_ + hi_) + 0.5 * (hi_ - lo_) * xg
            phi = np.array([np.prod([(xq - t[m]) / (t[j] - t[m]) for m in range(k + 1) if m != j], axis=0)
                            for j in range(k + 1)])
            gq = phi.T @ q[c]
            f[c] += phi @ (gq * (0.5 * (hi_ - lo_) * wg).reshape(-1, *([1] * (gq.ndim - 1))))
        return f


    if SIDE == "neumann" and _chk_qin.size:
        from openpaso_interface import REL_FLOOR
        from openpaso_interface import coord_tol
        _chk_on = np.where([not _h for _h in _end_held])[0]          # the interface rows no outer value holds
        _chk_zr = REL_FLOOR * _rows[:, 2 + 2 * N_STEPS:][_chk_on]                 # the program's scale of each row's computed residual
        _chk_ri = np.abs(_rows[:, 2 + N_STEPS:2 + 2 * N_STEPS][_chk_on])                      # the program's functional q_i = -r_i
        # the import at each of the program's interface nodes: the sample AT its position (the coordinate identity of
        # the print digits config.json declares, coord_tol); none there: nothing is said
        _cs = np.asarray([_t[0] for _t in rows], float)
        _dd = np.abs(_rows[:, AL][:, None] - _cs[None, :])
        _at = _dd.argmin(axis=1)
        _chk_fi = (np.abs(_cell_load(_rows[:, AL], iface_cells, np.asarray([_t[1] for _t in rows], float)[_at])[_chk_on])
                   if (_dd[np.arange(len(_at)), _at] <= coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0),
                                                                 [(X0, Y0), (X1, Y1)])).all() else np.zeros(0))
        _chk_ri, _chk_zr = (_chk_ri, _chk_zr) if _chk_fi.size else (np.zeros(0), np.zeros(0))
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface flux is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported flux makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied flux can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

# PER-LEVEL PERSISTENCE: this level's whole field at T_END and the contract interface file (own field and
# own-element flux at config.json "interface_points", else its interface nodes, at T_END), named by LEVEL
# (exports.json is overwritten by the next level; these are not). A dump defect must not cost the solve:
# exports.json is written after them.
# THE TIME STEPS ARE HANDED IN: a transient side's weak form is judged at its time levels, so the level hands in the
# field at every one of them, t^0 .. t^N: field_level<k>_step<n>.csv, n = 0..N (the program's dealii_steps.txt, one
# line per time level), with the columns and the rows of field_level<k>.csv and its cells, printed alike. This
# level's earlier step files go first: a step left by another run (another N) is never read as this one's.
try:
    _fld = np.loadtxt("dealii_field.txt", ndmin=2)
    _stp = np.loadtxt("dealii_steps.txt", ndmin=2)
    if _stp.shape != (N_STEPS + 1, len(_fld)):
        raise ValueError(f"dealii_steps.txt holds {_stp.shape[0]} time levels of {_stp.shape[1]} values; "
                         f"{N_STEPS + 1} of {len(_fld)} (t^0 .. t^N at every support point) were expected")
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        _f.write("x,y,u\n" + "".join(",".join(_num(v) for v in _row) + "\n" for _row in _fld[:, :3]))
    for _old in Path(".").glob(f"field_level{LEVEL}_step*.csv"):
        _old.unlink()
    for _n, _un in enumerate(_stp):
        with open(f"field_level{LEVEL}_step{_n}.csv", "w") as _f:
            _f.write("x,y,u\n" + "".join(f"{_num(_px)},{_num(_py)},{_num(_u)}\n"
                                         for (_px, _py), _u in zip(_fld[:, :2], _un)))
    # the level's cells: VTK order, node indices into the field file's rows
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _own_cells = declared_cells("dealii_cells.txt", 2)
    write_cells(f"cells_level{LEVEL}.json", _own_cells, DEGREE)
    if COUPLED:                                      # the n = 1 case has no interface file
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(_fld[:, :2].tolist(), _own_cells, DEGREE),
                             _fld[:, 2].tolist(),
                             [((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))],
                             _cfg, k=_K4[0] if len(_K4) == 1 else [_K4[:2], _K4[2:]])
    print(f"[dealii-transient {SIDE if COUPLED else 'n = 1'}] field_level{LEVEL}.csv: {len(_fld)} points at "
          f"t = {T_END:g}")
except Exception as _dump_exc:
    # all of them or none: part of the set, a truncated file or an earlier run's file could
    # be read as this level's result
    for _partial in [f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"] + [
            _q.name for _q in Path(".").glob(f"field_level{LEVEL}_step*.csv")]:
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[dealii-transient per-level dump] level {LEVEL} dump failed: {_dump_exc!r}. exports.json is "
          f"still written, but this level has no field file to hand in; run it again.")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": len(coords),
        "coordinates": coords,
        "cells": iface_cells,           # the interface cells: node index lists into `coordinates`, VTK order
        "degree": int(DEGREE),          # the trace's Lagrange degree along the interface (the partner's projection)
        "cell_dim": 1,                  # the cells are lines: the interface of this 2-D side
        "values": temps.tolist(),
        "normal_fluxes": fluxes.tolist(),
    }), indent=2))
