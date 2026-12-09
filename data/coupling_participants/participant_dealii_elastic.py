"""deal.II VECTOR participant for the openPASO `couple` driver.

Plane-strain linear elasticity  -div(sigma(u)) = b  on one rectangular
subdomain, the interface a straight line. The exchanged interface state is a
VECTOR on BOTH channels:

    values        = displacement       u = (u_x, u_y)   at the interface nodes
    normal_fluxes = interface traction export, q_out = -(sigma . n_own)

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST.

THIS WRAPPER HAS NO HOLE. The solve is the C++ program dealii_side_elastic.cc
beside it, whose five marked holes are yours; write_participant_contract(...,
variant='elasticity') writes it and its CMakeLists.txt next to this file. The
wrapper writes the program's input, builds the program (the build block below),
runs it, and turns its output into exports.json and the per-level dumps.

SIGN. n_own is this side's outward normal. The two sides' exports cancel
componentwise, and the Neumann side applies the partner's numbers UNCHANGED:
the natural boundary term of the weak form is +(sigma . n_own) . v =
+q_out_partner . v. Exporting sigma . n_own instead flips the load the Neumann
side applies; the iteration still converges, to the wrong answer.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer displacement, the body force) come from config.json alone, read by the served
#    block below, and a datum config.json does not state stops this script before it solves, naming the key; the
#    program checks your hole 4 against the outer data it is told. As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import u, export traction) | "neumann"
PARTNER   = "right"       # SETTING: name of the partner participant in couple(...)
NX, NY    = 46, 26        # SETTING: this subdomain's own mesh (config.json's nx, ny set it per level)
UI_X, UI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface displacement
TI_X, TI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface traction
DEAL_II_DIR = ""          # SETTING: the deal.II build or install tree discover(query='list') names;
                          # "" leaves it to the DEAL_II_DIR environment variable
# ─────────────────────────────────────────────────────────────────────────

DEALII_SRC = "dealii_side_elastic.cc"       # the served program, holes filled, beside this file
DEALII_EXE = "./build/dealii_side_elastic"  # what the build below makes of it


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


def _expr_fn(expr):
    """A NumPy function of (x, y) from an expression string as a task writes it (`^` allowed)."""
    code = compile(str(expr).replace("^", "**"), "<config expression>", "eval")
    names = {n: getattr(np, n) for n in ("sin", "cos", "exp", "sqrt", "abs", "log", "tanh", "cosh", "sinh", "pi")}
    return lambda x, y: eval(code, {"__builtins__": {}}, dict(names, x=x, y=y)) + 0.0 * x


# ── THE PER-LEVEL RULE AND THE PROBLEM'S DATA (served). ./config.json (and the
#    OPENPASO_CONFIG_JSON a multi-level call hands over) carries "level", "nx",
#    "ny", "degree" -- the dumps at the foot carry the level in their NAME -- and the
#    problem's data, from config.json alone: x0, x1, y0, y1; the interface (the block
#    below); E and nu, or lam and mu; u_outer (the outer-data block below); source_ux,
#    source_uy (strings in x and y, `^` allowed). The audit's equation check reads the
#    same keys.
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL, NX, NY = int(_cfg.get("level", LEVEL)), int(_cfg.get("nx", NX)), int(_cfg.get("ny", NY))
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
# THE PROBLEM'S DATA COME FROM config.json ALONE: openpaso_interface.problem_data reads their presence and the box,
# and a datum this contract needs that config.json does not state stops it here, naming the key. It sets X0, X1, Y0,
# Y1 (the box x0 .. y1), E_MOD, NU (E and nu, or lam and mu converted), U_OUTER (u_outer, read in its form by the
# outer-data block below) and B_SRC (source_ux, source_uy: the program reads its samples).
# A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
# EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their shape;
# on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that code's
# functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region by the
# point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, need=("box", "material", "body_force", "u_outer"),
                      kinematics=("small_strain", "finite_strain"))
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
#    boundary edge is a non-interface edge held at the outer displacement.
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
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _lam, _mu = _D["lam"], _D["mu"]
    E_MOD, NU = _mu * (3.0 * _lam + 2.0 * _mu) / (_lam + _mu), _lam / (2.0 * (_lam + _mu))
U_OUTER = _cfg.get("u_outer")                        # in its form: the outer-data block below reads it
_bx_cfg, _by_cfg = _expr_fn(_cfg["source_ux"]), _expr_fn(_cfg["source_uy"])
B_SRC = lambda x, y: (_bx_cfg(x, y), _by_cfg(x, y))  # noqa: E731 -- the body force config.json states
LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))   # plane strain
MU = E_MOD / (2.0 * (1.0 + NU))
print(_D["said"] + f"; lam = {LAM:g}, mu = {MU:g} (E = {E_MOD:g}, nu = {NU:g})")
AX = 0 if IFACE_AXIS == "x" else 1     # the coordinate the interface FIXES; AL runs ALONG it
AL = 1 - AX

# ── THE OUTER DATA (served) ─ keep this block. U_OUTER (config.json "u_outer") in the problem file's form: a list of
#    two numbers or expressions in x and y (u_x, u_y) holds every outer edge of this side, its box's edges less the
#    interface; per edge {"left": [.., ..], "bottom": null, ..}, null a traction-free edge. openpaso_interface.
#    outer_data is the one reader: OUTER maps each outer edge (left, right, bottom, top) to a function of (x, y)
#    giving (u_x, u_y), or to None where the edge is traction free; no outer data, or an edge the per-edge data do not
#    name, stops this script: it is never guessed. The program is told the held edges ("held") and the data on the
#    grid ("outer"), and checks hole 4 against both.
from openpaso_interface import FACE_OF, box_pieces, coord_tol, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(U_OUTER, OUTER_PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("traction free" if _g is None else "held")
                                        for _p, _g in OUTER.items()))
_TOL_BOX = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])


def _on_held(x, y):
    """True where (x, y) lies on an outer edge the outer data hold (the coordinate identity of the print digits)."""
    return any(_g is not None and abs((x, y)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]])
               <= _TOL_BOX for _p, _g in OUTER.items())


def sample(imp, key, fallback):
    """The partner's VECTOR samples as sorted (s, v_x, v_y) triples, s the
    coordinate along the interface; a constant on iteration 1. The program
    interpolates each component at its own interface points (the driver does
    not interpolate between meshes). A TRACE OF ANOTHER SHAPE STOPS THIS
    SCRIPT rather than falling back to the iteration-1 constant."""
    if not imp or not imp.get("coordinates"):
        return [(float(a), float(fallback[0]), float(fallback[1])) for a in ((Y0, Y1) if AX == 0 else (X0, X1))]
    ss = [float(c[AL]) for c in imp["coordinates"]]
    vs = np.asarray(imp.get(key) if imp.get(key) is not None else [], float)
    if vs.ndim == 2 and vs.shape == (len(ss), 2):
        # projected onto this side's interface support points (degree DEGREE), as in the scalar contract
        from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
        _OWN_S = list(np.linspace(*((Y0, Y1) if AX == 0 else (X0, X1)), (NY if AX == 0 else NX) * DEGREE + 1))
        # their cells in VTK order (a line cell [end, end, mid] at degree 2), and the partner's declared ones
        _OWN_C = [[DEGREE * e, DEGREE * e + DEGREE] + list(range(DEGREE * e + 1, DEGREE * e + DEGREE))
                  for e in range(NY if AX == 0 else NX)]
        _pv = np.asarray(apply_trace(_OWN_S, ss, vs.tolist(), DEGREE, imp.get("degree"), key == "values",
                                     _OWN_C, imp.get("cells")), float).reshape(-1, 2)
        return [(float(s), float(v[0]), float(v[1])) for s, v in zip(_OWN_S, _pv)]
    got = f"shape {vs.shape}" if vs.size else "nothing"
    sys.exit(f"THE PARTNER'S {key!r} CANNOT BE READ AS TWO COMPONENTS PER INTERFACE POINT: it has {got} for "
             f"{len(ss)} points. "
             + (f"On the {SIDE} role this side reads the partner's {key!r}, which a "
                f"{'neumann' if SIDE == 'dirichlet' else 'dirichlet'} partner exports: check the two SIDEs."
                if not vs.size else "A scalar partner (one value per point) is a heat contract: both sides of an "
                "elastic coupling use their elasticity contracts."))


imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports
triples = (sample(imp, "values" if SIDE == "dirichlet" else "normal_fluxes",
                  (UI_X, UI_Y) if SIDE == "dirichlet" else (TI_X, TI_Y)) if COUPLED else [])

# ── THE PROGRAM, BUILT WHEN IT IS MISSING OR OLDER THAN ITS SOURCE (served) ──
#    cmake -S . -B build -DDEAL_II_DIR=<tree> -DCMAKE_BUILD_TYPE=Release, then
#    make -C build, with these six lines as CMakeLists.txt:
#        cmake_minimum_required(VERSION 3.13)
#        find_package(deal.II 9.0 REQUIRED HINTS ${DEAL_II_DIR} $ENV{DEAL_II_DIR})
#        deal_ii_initialize_cached_variables()
#        project(dealii_side_elastic CXX)
#        add_executable(dealii_side_elastic dealii_side_elastic.cc)
#        deal_ii_setup_target(dealii_side_elastic)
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
    sys.exit(f"no program at {DEALII_EXE}, and no {DEALII_SRC} and CMakeLists.txt beside this script to "
             f"build it from: write_participant_contract(solver='dealii', ..., variant='elasticity') writes them.")

# ── THE PROGRAM'S INPUT (served; dealii_side_elastic.cc documents the same lines) ──
nfx, nfy = NX * DEGREE + 1, NY * DEGREE + 1      # the grids pass through the mesh nodes
gx, gy = np.meshgrid(np.linspace(X0, X1, nfx), np.linspace(Y0, Y1, nfy))
bx, by = (np.broadcast_to(np.asarray(v, float), gx.shape) for v in B_SRC(gx, gy))
# THE OUTER DATA ON THE SAME GRID: each held edge's displacement at the grid points on it, the first held edge's
# elsewhere (one function of the point where the data are one value; the program reads the grid only on the held edges)
_held_edges = [_p for _p, _f in OUTER.items() if _f is not None]
ox, oy = np.zeros_like(gx), np.zeros_like(gx)
for _i, _p in enumerate(_held_edges):
    _vx, _vy = (np.broadcast_to(np.asarray(v, float), gx.shape) for v in OUTER[_p](gx, gy))
    _ax, _end = FACE_OF[_p]
    _on = (np.abs((gx, gy)[_ax] - ((X0, X1), (Y0, Y1))[_ax][_end]) <= _TOL_BOX) | (_i == 0)
    ox, oy = np.where(_on, _vx, ox), np.where(_on, _vy, oy)
_g = lambda v: f"{float(v):.17g}"                # noqa: E731 -- full precision, plain float
lines = [f"side {SIDE if COUPLED else 'none'}", f"lame {_g(LAM)} {_g(MU)}", f"box {_g(X0)} {_g(X1)} {_g(Y0)} {_g(Y1)}",
         f"interface {IFACE_AXIS} {_g(IFACE_X)}" if COUPLED else "interface none",
         "held " + (" ".join(_held_edges) or "none"),
         f"mesh {int(NX)} {int(NY)}", f"degree {DEGREE}", f"level {LEVEL}", f"samples {len(triples)}"]
lines += [f"{_g(s)} {_g(vx)} {_g(vy)}" for s, vx, vy in triples]
for _key, (_a, _b) in (("source", (bx, by)), ("outer", (ox, oy))):
    lines += [f"{_key} {nfx} {nfy}"] + [" ".join(f"{_g(p)} {_g(q)}" for p, q in zip(ra, rb)) for ra, rb in zip(_a, _b)]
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

for _old in ("dealii_interface.txt", "dealii_field.txt", "dealii_cells.txt", "dealii_interface_cells.txt"):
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
    import re as _re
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
    # THE MESSAGE SAYS WHICH BUILD CRASHED: a DEBUG build was told to turn DEBUG on (measured).
    _debug = _cml.is_file() and _re.search(r"^\s*target_compile_definitions\s*\([^)#]*\bDEBUG\b",
                                           _cml.read_text(), _re.M)
    _heap = _re.search(r"free\(\)|malloc\(\)|double free|corrupted|fastbin|munmap_chunk", r.stderr)
    sys.exit(f"the deal.II program was KILLED BY {_signal.Signals(-r.returncode).name} (return code "
             f"{r.returncode}): a crash inside the program, not an install fault. "
             + (f"The C library's words on the stderr above (`{_heap.group(0)}` ...) say the heap was damaged: "
                "a write past the end of an array the program owns (a FullMatrix, a Vector or a std::vector), "
                "found at a later allocation. " if _heap else "")
             + ("This build has DEBUG on (the target_compile_definitions line of CMakeLists.txt): deal.II "
                "checked its own assertions, and a failed one prints 'An error occurred in line' and the "
                "violated condition on the stderr above, naming the call. An unsized index vector handed "
                "to get_dof_indices crashes with or without DEBUG." if _debug else
                "This build is a Release build, which asserts nothing: an index past the end of a deal.II "
                "matrix or vector, an FEValues accessor whose update flag was not requested, or an unsized "
                "index vector crashes with no message. Uncomment the "
                "target_compile_definitions(dealii_side_elastic PRIVATE DEBUG) line in CMakeLists.txt and run "
                "again: deal.II then names a bad index or a missing flag itself."))
if r.returncode != 0 or (COUPLED and not _if_out.is_file()):
    sys.exit(f"the deal.II program failed (return code {r.returncode}); its own message is above")
# A PROGRAM THAT DROPPED THE BODY FORCE RETURNS THE BOUNDARY-DATA-ONLY ANSWER WITH
# NO ERROR; the served one announces what it assembled, so its absence is fatal.
if max(float(np.abs(bx).max()), float(np.abs(by).max())) > 0.0 and "\nBODY_FORCE on" not in "\n" + r.stdout:
    sys.exit(f"B_SRC is non-zero and the program at {DEALII_EXE} did not print 'BODY_FORCE on': "
             f"it is not the served scaffold, or older than this input. Rebuild it from {DEALII_SRC}.")

if COUPLED:                                          # the n = 1 case has no interface lines
    _rows = np.loadtxt("dealii_interface.txt", ndmin=2)
    if _rows.size == 0 or _rows.shape[1] != 8:
        sys.exit("the deal.II program wrote no 'x y u_x u_y q_x q_y s_x s_y' interface lines (s: the scale of each row's "
                 "computed residual; a program built before it wrote s is rebuilt from its source)")
    coords, disp, trac = _rows[:, :2].tolist(), _rows[:, 2:4].tolist(), _rows[:, 4:6].tolist()


def declared_cells(name, dim):
    """The program's cells file `name` in VTK order (openpaso_interface.vtk_permutation), from the unit support
    points of the FE_Q dof order that its first line states ("# ...", dim coordinates each): never from the nodes'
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
    trac = trace_density(_rows[:, AL].tolist(), iface_cells, trac, _end_held)

    # ── EXPORT SELF-CHECK ─ keep this block. It stops the four exports that look
    #    fine and are worthless: a non-finite field; a Neumann side whose recovered
    #    load is zero in floating point where one was imported (the no-load answer,
    #    a traction of ~0); a traction that is the
    #    partner's array negated instead of a recovery from THIS side's own system;
    #    and a Dirichlet side that exports exactly 0.0 where its own data make a
    #    reaction.
    _chk_vals = np.asarray(disp, float).ravel()
    _chk_flux = np.asarray(trac, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or "
                         "tractions; the solve did not produce a usable field, so "
                         "nothing was exported")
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
        _chk_zr = REL_FLOOR * _rows[:, 6:8][_chk_on]                 # the program's scale of each row's computed residual
        _chk_ri = np.abs(_rows[:, 4:6][_chk_on])                      # the program's functional q_i = -r_i
        # the import at each of the program's interface nodes: the sample AT its position (the coordinate identity of
        # the print digits config.json declares, coord_tol); none there: nothing is said
        _cs = np.asarray([_t[0] for _t in triples], float)
        _dd = np.abs(_rows[:, AL][:, None] - _cs[None, :])
        _at = _dd.argmin(axis=1)
        _chk_fi = (np.abs(_cell_load(_rows[:, AL], iface_cells, np.asarray([_t[1:] for _t in triples], float)[_at])[_chk_on])
                   if (_dd[np.arange(len(_at)), _at] <= coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0),
                                                                 [(X0, Y0), (X1, Y1)])).all() else np.zeros(0))
        _chk_ri, _chk_zr = (_chk_ri, _chk_zr) if _chk_fi.size else (np.zeros(0), np.zeros(0))
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface traction is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported traction makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied traction can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.any(_chk_flux) and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")
    # (Dirichlet role: a traction of exactly 0.0 at every interface point is what a
    #  side free of stress exports -- no body force, and a displacement handed in
    #  that is one rigid motion. With either, the reaction is not zero.)
    _chk_rigid = 0.0              # how far the displacement handed in is from one rigid motion
    for _d in _chk_imp.values():
        _u, _p = np.asarray(_d.get("values") or [], float), np.asarray(_d.get("coordinates") or [], float)
        if _u.ndim == 2 and _u.shape[1] == 2 and _p.shape == _u.shape and len(_u) > 2 and np.any(_u):
            _m = np.zeros((2 * len(_u), 3))
            _p = _p - _p.mean(axis=0)     # centred: the rotation column apart from the translations (conditioning)
            _m[0::2, 0], _m[1::2, 1], _m[0::2, 2], _m[1::2, 2] = 1.0, 1.0, -_p[:, 1], _p[:, 0]
            _fit = _m @ np.linalg.lstsq(_m, _u.ravel(), rcond=None)[0] - _u.ravel()
            _chk_rigid = max(_chk_rigid, float(np.abs(_fit).max() / np.abs(_u).max()))
    _chk_body = max(float(np.abs(bx).max()), float(np.abs(by).max())) > 0.0
    from openpaso_interface import REL_FLOOR   # one rigid motion: its misfit is zero in floating point
    if SIDE == "dirichlet" and _chk_flux.size and not np.any(_chk_flux) and (_chk_body or _chk_rigid > REL_FLOOR):
        raise SystemExit("EXPORT SELF-CHECK: the exported traction is exactly 0.0 at every interface "
                         "point, while " + ("this side carries a body force" if _chk_body else
                                            f"the displacement it was handed is not one rigid motion (it "
                                            f"differs from the nearest one by {_chk_rigid:.1e} of its size)")
                         + ": a reaction recovered from this side's assembled system is not zero there")

# PER-LEVEL PERSISTENCE: this level's interface displacement and traction and its
# whole field, named by LEVEL (exports.json is overwritten by the next level;
# these are not). Interpolate THESE onto the probe points your task names. A
# dump defect must not cost the solve: exports.json is written after them.
try:
    _fld = np.loadtxt("dealii_field.txt", ndmin=2)
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        _f.write("x,y,ux,uy\n" + "".join(",".join(_num(v) for v in _row) + "\n" for _row in _fld[:, :4]))
    # the level's cells (VTK order, node indices into the field file's rows) and the contract file: own field and
    # own-element sigma(u_h) n (P N at a declared finite strain) at config.json "interface_points" (else its
    # interface nodes)
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _own_cells = declared_cells("dealii_cells.txt", 2)
    write_cells(f"cells_level{LEVEL}.json", _own_cells, DEGREE)
    if COUPLED:                                      # the n = 1 case has no interface file
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(_fld[:, :2].tolist(), _own_cells, DEGREE),
                             _fld[:, 2:4].tolist(),
                             [((IFACE_X, Y0), (IFACE_X, Y1))] if AX == 0 else [((X0, IFACE_X), (X1, IFACE_X))],
                             _cfg, lam=LAM, mu=MU)
    print(f"[dealii-elastic {SIDE if COUPLED else 'n = 1'}] field_level{LEVEL}.csv: {len(_fld)} points")
except Exception as _dump_exc:
    # all three files or none: part of the set, a truncated file or an earlier run's file could
    # be read as this level's result
    for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[dealii-elastic per-level dump] level {LEVEL} dump failed: {_dump_exc!r}. exports.json is "
          f"still written, but this level has no field file to hand in; run it again.")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "displacement",
        "n_points": len(coords),
        "coordinates": coords,
        "cells": iface_cells,           # the interface cells: node index lists into `coordinates`, VTK order
        "degree": int(DEGREE),          # the trace's Lagrange degree along the interface (the partner's projection)
        "cell_dim": 1,                  # the cells are lines: the interface of this 2-D side
        "values": disp,
        "normal_fluxes": trac,
    }), indent=2))
