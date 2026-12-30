"""The checks of a result, read from its own files: one reader for couple_levels and the audit.

A coupled result is the solves of n >= 2 sides on mesh levels l = 1..L. Each side keeps, in its own folder,
  config.json            the problem it states it solves: its box x0..x1, y0..y1[, z0..z1] (or "center" and
                         "radius" of a disk, or "regions", a union of boxes each with its own k, or "boundary", any
                         polygon or polyhedron, tools.boundary_omega), its equation
                         ("equation": scalar, nonlinear_diffusion, elasticity, thermoelastic, near_incompressible,
                         stokes, navier_stokes, biharmonic, viscoelastic; else read from its keys) with its data (k a
                         number, a matrix or an expression; reaction; b; source_expr / source_T; a_u; D; lam and mu
                         or E and nu, beta, source_ux, source_uy[, source_uz]; viscosity; g0, g1, t1), its declared
                         discretisation ("element", e.g. Q2_quad; for a transient problem, one whose problem states
                         "t_end", "time_scheme" and "dt_over_h", with field_level<k>_step<n>.csv the time steps), its
                         outer boundary data and its interface edge, each datum under its one name
                         (PROBLEM_KEYS, DECLARATION_KEYS); config.json states every key of the side's problem as
                         supplied at the session's start (problem_<s>.json of the working directory, recorded:
                         core.problem_record) unchanged and no other key of the problem's format, and so does every
                         problem file of the side on disk; without a record, the side's problem files on its folder
                         chain up to the working directory (declared_problem_why);
  field_level<k>.csv     its field at its own mesh nodes at level k (x, y and the field's columns);
  interface_level<k>.csv its interface points at level k with the trace and the flux it reports there.
This module turns those files, and the coupling result of each level, into the checks of core.consistency, and
nothing else: every decision is made by the catalogue's functions. The same reader serves couple_levels (which
labels the result) and the result audit (which reports the same checks on the files it finds), so the two can never
judge one property differently.

Which levels count: the levels whose dumps every side holds, newer than the side's cutoff (the newest of its
participant script and config.json, see result_audit._cutoff_for), so a dump an earlier run left is never read as
this result's.
"""
from __future__ import annotations

import os
import functools
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tools.interface_stats import REL_FLOOR as _REL_FLOOR, coord_tol as _coord_tol   # one identity, one zero

from core import consistency as C
from core import conormal_flux as CF

# FULL PRECISION: THE SIGNIFICANT DIGITS THAT IDENTIFY A DOUBLE, ceil(1 + p log10 2) with p = sys.float_info.mant_dig =
# 53 the bits of its significand, = 17 (IEEE 754-2008, 5.12.2: the decimal digits a double needs to be read back as
# itself; C's DBL_DECIMAL_DIG). A side that declares no print_digits states its files print full precision (the served
# contracts: "no print_digits: full precision"), and its printing floors use 17 digits (_eps_of; batch 10M, 12 Nov 2026,
# the main session's follow-up 1: until then 16, ceil(p log10 2), the digits a double carries, which do not identify
# it). Derived, not chosen.
FULL_PRECISION_DIGITS = math.ceil(1 + sys.float_info.mant_dig * math.log10(sys.float_info.radix))


def _digits_number(v):
    """v as a positive whole number of digits ("12", 12 and 12.0 alike), else None (a bool is no number)."""
    try:
        if v in (None, "") or isinstance(v, bool) or float(v) != int(v) or int(v) <= 0:
            return None
        return int(v)
    except (TypeError, ValueError, OverflowError):
        return None


def declared_print_digits(cfg) -> int:
    """THE PRINT DIGITS OF A SIDE, THE ONE READER OF THE DATUM (main session, 12 Nov 2026: one reader per datum, for
    every check of the catalogue and for the audit): the print_digits its config.json declares, a positive whole number,
    else FULL_PRECISION_DIGITS, the full precision a side that declares none states. Never the digits a file prints:
    files that print otherwise contradict the declaration, and declaration_contradictions says so."""
    nd = _digits_number(cfg.get("print_digits") if isinstance(cfg, dict) else None)
    return nd if nd is not None else FULL_PRECISION_DIGITS

@dataclass
class Side:
    """One code's part of a result (n = 1: the whole result): its problem file, its field per level and the element
    its own files declare. Every check reads a side the same way, whichever n it belongs to."""
    name: str
    dir: Path
    op: dict | None = None                                   # result_audit.operator_of: the problem it states
    cfg: dict = field(default_factory=dict)
    dumps: dict = field(default_factory=dict)                # level -> (header, rows)
    h: dict = field(default_factory=dict)                    # level -> mesh size
    notes: list = field(default_factory=list)
    elem: dict = field(default_factory=dict)                 # result_audit.declared_element_degree of its files
    cells: dict = field(default_factory=dict)                # level -> (cells in VTK order, degree) it declares
    vertices: dict = field(default_factory=dict)             # level -> the vertices a degree-0 level's cells index
    cells_why: dict = field(default_factory=dict)            # level -> why it declares none (core.declared_cells)
    alone: bool = False                                      # the result's only code (n = 1): no interface
    h_why: dict = field(default_factory=dict)                # level -> why its mesh size is not defined
    problem_why: str = ""                                    # why its problem is not determined (declared_problem_why)
    claim: str = ""                                          # the problem it claims: <s> of problem_<s>.json (side_claim)
    said: list = field(default_factory=list)                 # what its config.json states that no check reads
    slab: dict = field(default_factory=dict)                 # level -> a one-layer slab read at its bottom face (A1)
    current: dict = field(default_factory=dict)              # level -> its dump at current coordinates (current_reading)
    model: dict = field(default_factory=dict)                # the model its code's own input states (code_model)
    cells_read: dict = field(default_factory=dict)           # level -> how its cells were read in VTK order
    unread: dict = field(default_factory=dict)               # level -> why its dump on disk is not read (unread_why)
    read_as: tuple = ()                                      # (work, the side folders read together, since) of read_sides
    reading: int | None = None                               # its print digits as ONE READING of a contradicted
    #                                                          declaration (digits_readings): no file is held to them


_NO_ELEMENT_SAYS =("its config.json declares no element: \"element\" (an id, e.g. Q2_quad, TH_tri, MORLEY_tri) or "
                    "\"degree\" (a Lagrange degree)")


def _declared_element(folder: Path, cfg: dict) -> dict:
    """THE ELEMENT A SIDE DECLARES, from its config.json alone (declared, never inferred; until 7 Nov 2026 the element
    its own scripts build was read first, result_audit.declared_element_degree): "element", an id whose formal orders
    vv_standards.element_orders gives ("degree" then the Lagrange degree of the same orders: its field's order less
    one), else "degree", a Lagrange degree. {"degree": None, "why": naming the keys} when neither is declared or the
    declared element has no formal order. `folder` is not read (kept for callers)."""
    from tools.vv_standards import element_orders
    el = cfg.get("element")
    if isinstance(el, str) and el.strip():
        orders = element_orders(el)
        if orders is None or orders.get("field") is None:
            return {"degree": None, "why": f"its config.json \"element\" {el!r} has no formal order in the table "
                                           f"(vv_standards.element_orders)"}
        return {"degree": int(orders["field"]) - 1, "how": f"config.json element {el}"}
    deg = cfg.get("degree")
    if isinstance(deg, int) and not isinstance(deg, bool) and deg > 0:
        return {"degree": int(deg), "how": "config.json degree"}
    return {"degree": None, "why": _NO_ELEMENT_SAYS}


# ── THE DECLARED PROBLEM AND THE SIDE'S OWN DECLARATIONS (batch 10M, 12 Nov 2026) ─────────────────────────────────────
#
# A side's config.json states its PROBLEM, each datum under its one name in the problem file's format (PROBLEM_KEYS:
# PROBLEM_FILE_v1.md, the same keys as section 3c of the served coupling knowledge), and the side's OWN DECLARATIONS,
# how its code discretises and solves that problem (DECLARATION_KEYS). A check reads those two and nothing else: no
# datum under a name of its own (item 6; OTHER_NAMES says which name each such key has) and no key a served contract
# reads for itself. A property of the problem is read from the declared problem, never from a declaration of the
# result itself (the math referee's third pass, D1; measured M18: a lower-order march declared Crank-Nicolson, NOT
# VERIFIED as stored, became VERIFIED with "regularity": 1.5 added to its config.json).
#
# THE PROBLEM IS THE ONE SUPPLIED AT THE SESSION'S START (batch 10Q item 1): the working directory's problem_<s>.json,
# recorded when the session starts (core.problem_record; the same file a user's statement of the problem is); every key
# it states appears in config.json unchanged, config.json states no other key of the problem's format
# (problem_differences), and every problem file of the side on disk states it unchanged (declared_problem_why; without a
# record, the side's problem files on its folder chain up to the working directory, folder_chain). WHERE A DECLARATION IS CONTRADICTED -- by the problem file, by the files (the
# element against the cells its levels declare, print_digits against the digits the files print) or by another
# declaration (element against degree, theta against time_scheme) -- the side's
# result is not determined: no check judges its field against either statement (openPASO never prefers one of two
# statements, silently or otherwise), and the reason names both (side_checks, result). Where the print digits alone
# are contradicted, a check that fails under both of their readings is said as failing, the contradiction beside it
# (failing_under_every_reading, 3 Dec 2026): neither statement is preferred, and neither decides it. Without a problem
# file, config.json states the problem.
PROBLEM_KEYS = frozenset({
    # the domain: a box, a disk, a union of boxes, or a boundary of segments and arcs (planar faces in 3-D)
    "x0", "x1", "y0", "y1", "z0", "z1", "center", "radius", "regions", "boundary",
    # the interface (n >= 2): in the boundary's format, or one of its two shorthands, which must describe the same one
    "interface", "iface", "iface_axis", "interface_legs",
    # the equation, its coefficients (lam and mu or E and nu; a_u or alpha: the format offers both) and its sources
    "equation", "k", "reaction", "b", "rhoc", "a_u", "alpha", "D", "lam", "mu", "E", "nu", "beta", "viscosity",
    "g0", "g1", "t1", "source_expr", "source_T", "source_ux", "source_uy", "source_uz", "other_terms",
    # the boundary data: outer, <field>_outer (T_outer, u_outer: is_problem_key), dn_outer
    "outer", "dn_outer",
    # time: the interval and the initial data
    "t0", "t_end", "initial",
    # the pressure's gauge, and the regularity of the solution (a property of the problem: batch 10M item 1)
    "pressure_gauge", "regularity",
    # the data of the served fluid-structure, thermo-structural and SPARTA contracts that no other key states (batch 10R
    # items 8 and 10, 13 Nov 2026): a fluid's or a structure's mass "density", the fluid's mean inflow speed "u_mean"
    # (its parabolic profile on the inflow edge), the thermo-structural reference temperature "T_ref"; their other data
    # are the format's own keys ("initial" with the fields "T" and "e_vol", "T_outer" and "outer" per piece, "u_outer")
    "density", "u_mean", "T_ref",
})

DECLARATION_KEYS = frozenset({
    # the element, or a Lagrange degree (each checked against the cells the files declare, and against each other)
    "element", "degree",
    # the time integrator (theta: a theta scheme's own, checked against time_scheme) and the law of its step,
    # dt_over_h (refined with the mesh); a level's own step is its step files' (CONTRACT_KEYS); whether the problem is
    # transient is its time interval's (_transient), never the integrator's
    "time_scheme", "theta", "dt_over_h",
    # how the code imposes the Dirichlet data: "weak" (Nitsche, interior penalty); the data are the problem's
    "dirichlet",
    # the linear solve's tolerance with the test it bounds; the coupling tolerance of the run
    "solver_tol", "solver_test", "coupling_tol",
    # the digits the files print (checked against the digits they print); the weights files: is_declaration
    "print_digits",
    # the export arrays the side receives
    "receives",
    # THE MODEL THE CODE SOLVES (decision D6, 7 Nov 2026): a code that solves at finite strain (FEBio's solid elements)
    # declares "kinematics": "finite_strain", and the checks judge that model with the declared data: St. Venant-
    # Kirchhoff's forms and its first Piola traction, no weaker than the small-strain ones (a nonlinear form's bound is
    # offered only for k >= 2, pde_consistency.Form.bound_established). It stays the side's declaration: it names the
    # model its code solved, not a property of the problem that could relax a check.
    "kinematics",
})

# THE KEYS A SERVED CONTRACT READS FOR ITSELF, per level or per run (batch 10M, the main session's follow-up 2): its
# level and cell counts, its role and partner, the points its interface file is written at, its binary, and a level's
# own time step (n_steps or dt: one number in config.json cannot describe a ladder whose step refines, and the step
# files are the record). Neither the problem nor a declaration: no check reads or compares them.
CONTRACT_KEYS = frozenset({"side", "partner", "level", "nx", "ny", "nz", "n_steps", "dt", "interface_points",
                           "fourc_bin", "fourc_ld"})

# THE OTHER NAMES A DATUM WAS ONCE READ UNDER (batch 10M item 6, 12 Nov 2026: one name per datum, declared, never
# inferred). No check reads them; a datum stated only under one of these is not stated, and the check that needs it is
# NOT_CHECKABLE with the reason naming the format's key. Each is named in the side's notes with that key.
OTHER_NAMES = {
    "lambda": "lam", "lmbda": "lam", "velocity": "b", "source": "source_expr",
    "kxx": "k", "kxy": "k", "kyx": "k", "kyy": "k",
    "udx": "u_outer", "udy": "u_outer", "UX_outer": "u_outer", "UY_outer": "u_outer", "ux_outer": "u_outer",
    "uy_outer": "u_outer",
    "full_outer_dirichlet": "outer (T_outer, u_outer: the field's one key), per piece: null states a piece natural",
    "outer_expr": "outer", "source_const": "source_expr", "rho_c": "rhoc", "t_start": "t0",
    # a level's step count under its old name (the library retires it too, openpaso_interface.RETIRED_KEYS)
    "nt": "n_steps",
}


def is_problem_key(key: str) -> bool:
    """`key` is a key of the problem file's format (PROBLEM_KEYS, or <field>_outer: a named field's Dirichlet data)."""
    k = str(key)
    return k in PROBLEM_KEYS or (k.endswith("_outer") and len(k) > len("_outer") and k not in OTHER_NAMES)


def is_declaration(key: str) -> bool:
    """`key` names one of the side's own declarations (DECLARATION_KEYS, or a weights file "<kind>_weights": the
    weights of the points of its <kind>_level<k> files), not a property of the problem."""
    k = str(key)
    return k in DECLARATION_KEYS or (k.endswith("_weights") and len(k) > len("_weights"))


def _json_same(a, b) -> bool:
    """Two JSON values are one value: numbers by their value (JSON does not tell 1 from 1.0), strings, booleans and null
    as themselves, arrays element by element, objects key by key."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) or isinstance(b, str):
        return isinstance(a, str) and isinstance(b, str) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_json_same(a[k], b[k]) for k in a)
    return False


def _json_said(v) -> str:
    """A stated value in words (its JSON, shortened)."""
    try:
        t = json.dumps(v)
    except (TypeError, ValueError):
        t = repr(v)
    return t if len(t) <= 60 else t[:57] + "..."


def _side_named(folder: Path, side: str) -> bool:
    """A folder named <s> or side_<s> is side <s>'s (the convention result_audit._scope_of reads; letters' case aside)."""
    n, s_ = Path(folder).name.lower(), str(side).lower()
    return n in (s_, f"side_{s_}")


def _named_after(folder: Path, problem: Path) -> bool:
    """The problem file problem_<s>.json is the one of the side whose folder is named <s> or side_<s>."""
    return _side_named(folder, Path(problem).name[len("problem_"):-len(".json")])


def _problem_files_in(where: Path) -> list:
    """The problem files problem_<s>.json in one folder (core.problem_record.PROBLEM_NAME), sorted."""
    from core.problem_record import PROBLEM_NAME
    try:
        return sorted(p for p in Path(where).glob("problem_*.json") if p.is_file() and PROBLEM_NAME.match(p.name))
    except OSError:
        return []


def _lies_in(folder, top) -> bool:
    """`folder` lies in `top` (or is it), their real paths compared."""
    try:
        Path(folder).resolve().relative_to(Path(top).resolve())
        return True
    except (ValueError, OSError):
        return False


def folder_chain(folder, work=None) -> list:
    """THE FOLDERS WHOSE PROBLEM FILES STATE A SIDE'S PROBLEM (batch 10Q item 1, 12 Nov 2026): the side's own folder and
    each folder above it, up to the session's working directory (OPENPASO_CELL_WORKDIR, where the task supplies the problem
    files) where the side's folder lies inside it, else up to the result's root folder its caller names (`work`) where
    it lies inside that, else the folder above it (the convention until then, for any side). A side folder may lie any
    depth below the working directory (measured by the referee: a side folder two levels below the task's problem file
    was judged on its config.json alone)."""
    import os as _os
    f = Path(folder).resolve()
    top = None
    for cand in (_os.environ.get("OPENPASO_CELL_WORKDIR"), work):
        if cand and _lies_in(f, cand):
            top = Path(cand).resolve()
            break
    chain = [f]
    if top is None:
        return chain + ([f.parent] if f.parent != f else [])
    while f != top and f.parent != f:
        f = f.parent
        chain.append(f)
    return chain


def _first_difference(a: str, b: str) -> tuple:
    """(i, span of a, span of b) WHERE TWO STRINGS FIRST DIFFER (G3, development round 3, 18 Nov 2026): i the first
    character in which they differ (the shorter one's length where one begins the other), each span the part of its
    value around i bounded by the value's own separators (whitespace: the terms of an expression, the words of a text),
    each cut to 80 characters around i where a part runs longer (a display width, deciding nothing)."""
    i = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    ws = " \t\n"

    def span(s, other):
        lo = max([s.rfind(c, 0, i) for c in ws] + [-1]) + 1          # the start of the part that holds i (or ends there)
        hi = i
        if hi < len(s) and s[hi] in ws and i >= len(other):        # the other ends here: the difference is the next part
            while hi < len(s):
                while hi < len(s) and s[hi] in ws:
                    hi += 1
                e = min([x for x in (s.find(c, hi) for c in ws) if x >= 0] or [len(s)])
                part, hi = s[hi:e], e
                if not (len(part) == 1 and not part.isalnum()):    # a lone sign or operator is no part of its own
                    break
        elif hi < len(s) and s[hi] not in ws:                      # the part that holds i, to its end
            hi = min([x for x in (s.find(c, hi) for c in ws) if x >= 0] or [len(s)])
            if hi - lo == 1 and not s[lo].isalnum():               # a lone sign or operator: with the part it signs
                while hi < len(s) and s[hi] in ws:
                    hi += 1
                hi = min([x for x in (s.find(c, hi) for c in ws) if x >= 0] or [len(s)])
        lo, hi = max(lo, i - 40), min(hi, i + 40)
        return s[lo:hi].strip()

    def unstripped(s):
        # A DIFFERENCE IN WHITE SPACE IS SHOWN WITH IT (the mathematical review of batch 13B, 19 Nov 2026): the part
        # before i to the part at or after it, the white space between them kept, so json.dumps writes a tab as \t
        # and a doubled space stays inside the quotes (stripped, a tab against a space read "+" and "+", a doubled
        # space "b" and "")
        lo = i
        while lo > 0 and s[lo - 1] in ws:
            lo -= 1
        lo = max([s.rfind(c, 0, lo) for c in ws] + [-1]) + 1
        hi = i
        while hi < len(s) and s[hi] in ws:
            hi += 1
        hi = min([x for x in (s.find(c, hi) for c in ws) if x >= 0] or [len(s)])
        return s[max(lo, i - 40):min(hi, i + 40)]
    sa, sb = span(a, b), span(b, a)
    # the first difference is white space where white space stands at i and the two go on alike past it; and two
    # spans that read alike or empty show no difference at all
    in_ws = (i < len(a) and a[i] in ws) or (i < len(b) and b[i] in ws)
    if (in_ws and a[i:].lstrip(ws)[:1] == b[i:].lstrip(ws)[:1]) or sa == sb or not sa or not sb:
        return i, unstripped(a), unstripped(b)
    return i, sa, sb


def _differences(a: dict, b: dict, a_says: str, b_says: str, keys_of_a=None) -> list:
    """Each key in which two statements of one problem differ, in words ("<key>: <a_says> states <value>, <b_says>
    states <value>", "none" where one states nothing): every key `b` states, and every key of `a` that `keys_of_a`
    admits (every key where None), compared as JSON values (_json_same); in b's order, then a's. TWO STRINGS WHOSE
    SHORTENED FORMS DO NOT SHOW WHERE THEY DIFFER (G3, development round 3, 18 Nov 2026: their first difference lies
    beyond the shown width) are said by the span where they first differ in each, bounded by the value's own separators
    (_first_difference): until then both were printed as their same first 57 characters, and a run told that its
    config.json and its problem file differed could not find where (one digit of a 1000-character source)."""
    out = []
    for k in list(b) + [k for k in a if k not in b and (keys_of_a is None or keys_of_a(k))]:
        if k in a and k in b and _json_same(a[k], b[k]):
            continue
        if k in a and k in b and isinstance(a[k], str) and isinstance(b[k], str):
            i, sa, sb = _first_difference(a[k], b[k])
            if _json_said(a[k]) == _json_said(b[k]) or i >= 56:
                out.append(f"{k}: the two first differ at its character {i + 1}, where {a_says} states "
                           f"{json.dumps(sa)} and {b_says} states {json.dumps(sb)}")
                continue
        out.append(f"{k}: {a_says} states {_json_said(a[k]) if k in a else 'none'}, {b_says} states "
                   f"{_json_said(b[k]) if k in b else 'none'}")
    return out


def problem_differences(cfg: dict, problem: dict) -> list:
    """Each key in which config.json and the problem file differ, in words ("<key>: config.json states <value>, the
    problem file states <value>", "none" where one states nothing): every key the problem file states, which config.json
    states unchanged, and every key of the problem's format config.json states (is_problem_key), which the problem file
    states; compared as JSON values (_json_same); in the problem file's order, then config.json's."""
    return _differences(cfg, problem, "config.json", "the problem file", is_problem_key)


_STATES_THE_PROBLEM = ("; config.json states every key of the problem file unchanged and no other key of the "
                       "problem's format, and adds only the side's own declarations (the element or degree, the time "
                       "scheme and its step, solver_tol with solver_test, coupling_tol, print_digits, the weights files, "
                       "receives, kinematics, dirichlet), and no check judges the field against either statement")


_STATES_THE_SUPPLIED = ("; config.json, and every problem file of the side, state the problem supplied at the session's "
                        "start unchanged, and config.json adds only the side's own declarations (the element or degree, "
                        "the time scheme and its step, solver_tol with solver_test, coupling_tol, print_digits, the "
                        "weights files, receives, kinematics, dirichlet), and no check judges the field against either "
                        "statement")


_CLAIM_RULE = ("the problem file beside its config.json names the side, problem_<s>.json for side <s>; with none "
               "there, its folder's name, <s> or side_<s>; else, where after these claims exactly one supplied "
               "problem is unclaimed and exactly one judged side is unmatched, the two are paired")


def side_claim(folder) -> tuple:
    """(names, how) THE PROBLEM A SIDE FOLDER CLAIMS, ONE RULE WITH OR WITHOUT A RECORD (batch 10Q item 19, 13 Nov 2026;
    the math referee's confirmation, M27): the one problem file beside its config.json names the side (problem_<s>.json:
    side <s>; prepare_coupling writes it there, whatever the folder is called); where several lie there, the one named
    after the folder; where none lies there, the folder's own name (<s>, or side_<s>). `names`: the side's name in lower
    case, or the folder's two readings (side_a: "side_a" and "a"); ([], why) where several problem files lie beside
    config.json and none is named after the folder. Until then a recorded problem was found by the folder's name alone,
    and a correct coupled result in folders named "dirichlet" and "neumann", each with its own problem file beside
    config.json, was NOT VERIFIED in a session."""
    folder = Path(folder)
    beside = _problem_files_in(folder)
    if len(beside) == 1:
        return [beside[0].name[len("problem_"):-len(".json")].lower()], f"{beside[0].name} beside its config.json"
    if beside:
        own = [p for p in beside if _named_after(folder, p)]
        if len(own) == 1:
            return ([own[0].name[len("problem_"):-len(".json")].lower()],
                    f"{own[0].name}, of the problem files beside its config.json the one named after its folder")
        return [], (f"{len(beside)} problem files ({', '.join(p.name for p in beside)}) lie beside its config.json and "
                    f"none is named after its folder {folder.name}, so which one is its problem is not declared")
    n = folder.name.lower()
    return [n] + ([n[len("side_"):]] if n.startswith("side_") and len(n) > len("side_") else []), \
        f"its folder's name, {folder.name}"


def paired_by_elimination(folder, peers, rec: dict | None) -> str:
    """THE PAIRING BY ELIMINATION, the last reading of which problem is a side's, one procedure for any n (batch 10Q
    item 32, 13 Nov 2026; Christian Cyron's standard: item 30's reading for one side was its n = 1 case alone): after
    the claims (side_claim: the problem file beside config.json, else the folder's name), where exactly one supplied
    problem is still unclaimed and exactly one judged side is still unmatched, the two are paired, provided that side
    has no problem file beside its config.json (its folder and files say nothing). For one side, a session supplied
    one problem; for two, the side whose folder says nothing gets the problem its partner did not claim. `peers`: the
    folders of every judged side (`folder` among them); `rec`: the session's record. The paired problem's record key,
    else ''. Until item 30 none (item 19 had removed the one-side reading, and a correct result in a folder named
    "results" whose session was supplied problem_A.json alone was NOT VERIFIED)."""
    if not rec:
        return ""
    folder = Path(folder)
    peers = [Path(q) for q in (peers or [folder])]
    if not any(q.resolve() == folder.resolve() for q in peers):
        peers.append(folder)
    matched = {str(q.resolve()): [n for n in side_claim(q)[0] if n in rec] for q in peers}
    claimed = {n for got in matched.values() for n in got}
    unclaimed = [k for k in rec if k not in claimed]
    unmatched = [q for q in peers if not matched[str(q.resolve())]]
    if (len(unclaimed) == 1 and len(unmatched) == 1 and unmatched[0].resolve() == folder.resolve()
            and not _problem_files_in(folder)):
        return unclaimed[0]
    return ""


def _supplied_of(rec: dict, folder: Path, peers=None) -> tuple:
    """(Supplied, '') THE SIDE'S RECORDED PROBLEM: the record of the side its folder claims (side_claim), else the one
    it is paired with by elimination among the judged sides `peers` (paired_by_elimination); (None, why) otherwise,
    the claim and the recorded files named."""
    names, how = side_claim(folder)
    supplied = ", ".join(sup.name for _k, sup in sorted(rec.items()))
    if not names:
        return None, f"{how}; the session was supplied {supplied} at its start"
    got = [rec[n] for n in names if n in rec]
    if len(got) == 1:
        return got[0], ""
    paired = paired_by_elimination(folder, peers, rec) if not got else ""
    if paired:
        return rec[paired], ""
    return None, (f"the session was supplied {supplied} at its start, and none is this side's: it claims {how} "
                  f"({_CLAIM_RULE}; this folder is {Path(folder).name})")


def _file_against_supplied(path: Path, sup) -> str:
    """'' where the problem file at `path` states the supplied problem (its recorded bytes, or the same JSON object
    written otherwise), else in words: the file, its sha256 against the recorded one, and each key that differs."""
    import hashlib
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        return f"{path} cannot be read ({type(exc).__name__})"
    if data == sup.data:
        return ""
    try:
        got = json.loads(data.decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError):
        got = None
    if isinstance(got, dict) and isinstance(sup.content, dict):
        diffs = _differences(got, sup.content, "it", f"{sup.name} as supplied")
        if not diffs:
            return ""                     # the same problem, written otherwise (spacing, the keys' order)
    else:
        diffs = ["it cannot be read as one JSON object"]
    return (f"{path} is not {sup.name} as supplied at the session's start (sha256 {hashlib.sha256(data).hexdigest()[:12]}"
            f", supplied {sup.sha256[:12]}): " + "; ".join(diffs))


def _supplied_files_on_disk(chain: list, wd, sup) -> list:
    """THE PROBLEM FILES ON DISK THAT A SIDE'S CHECKS COMPARE WITH ITS SUPPLIED PROBLEM `sup` (declared_problem_why):
    each file of its name on the side's folder chain, then the working directory's own (the original, which can be
    written after the start); each file once."""
    out, seen = [], set()
    on_disk = [p for where in chain for p in _problem_files_in(where) if p.name.lower() == sup.name.lower()]
    if wd is not None and (Path(wd) / sup.name).is_file():
        on_disk.append(Path(wd) / sup.name)
    for p in on_disk:
        if str(p.resolve()) not in seen:
            seen.add(str(p.resolve()))
            out.append(p)
    return out


# ── A PROBLEM FILE THAT IS NOT THE ONE SUPPLIED ANY MORE: ONE READER OF THE FACT, ONE SENTENCE FOR EVERY CHECK'S REPLY ──
# A side's problem is the one supplied at the session's start, and every check compares config.json and each
# problem_<s>.json of the side on disk with it (declared_problem_why): a problem file written since withholds every
# check of the side's field against its problem, and the label. The fact was said where it happens (the write check)
# and inside each check that could not run ("its problem is not determined: ..."), under whatever finding led the
# reply. Measured: sessions that wrote the supplied file anew among their first tool calls were told once, kept it, and
# every later reply led with another finding (a run log, the summary, the next step) while no check of the field ran;
# one of them handed in a field of the wrong sign. The reply of every check now LEADS with the fact and with what
# mends it (changed_supplied_files, supplied_changed_says): the audit's first finding, and the head of the verdict of
# a level, a ladder and a coupling. Mending needs the file as it was, and the session that wrote over it has no copy:
# the sentence carries the supplied text (the record's own bytes, the problem as its session was given it).
def changed_supplied_files(folders, work=None) -> list:
    """[(path, Supplied)] THE PROBLEM FILES ON DISK THAT ARE NOT THE ONES SUPPLIED AT THE SESSION'S START: of the files
    the checks of the sides kept in `folders` compare with the record (_supplied_files_on_disk), and of the working
    directory's own files of the session that applies to `work`; each file once, in that order. [] where no problem
    was recorded, or every file states the supplied problem."""
    from core import problem_record as PR
    out, seen = [], set()

    def take(p, sup):
        key = str(Path(p).resolve())
        if key not in seen and _file_against_supplied(p, sup):
            seen.add(key)
            out.append((Path(p), sup))

    folders = [Path(f) for f in folders]
    for folder in folders:
        wd, rec = PR.session_of(folder)
        if not rec:
            continue
        sup, _why = _supplied_of(rec, folder, folders)
        if sup is None:
            continue
        for p in _supplied_files_on_disk(folder_chain(folder, work), wd, sup):
            take(p, sup)
    wd, rec = PR.session_of(Path(work)) if work is not None else (None, None)
    for _side, sup in sorted((rec or {}).items()):
        if wd is not None and (Path(wd) / sup.name).is_file():
            take(Path(wd) / sup.name, sup)
    return out


def supplied_changed_how(data, sup) -> str:
    """'' where `data` (a problem file's content, bytes) states the supplied problem `sup`; else how it does not, in
    the words of the write that changes it: it is no JSON any more, or the keys in which it differs from it (the
    first four, then "...")."""
    if data == sup.data:
        return ""
    try:
        now = json.loads(bytes(data).decode("utf-8") or "{}")
    except (UnicodeDecodeError, ValueError) as exc:
        return f"it is no JSON any more ({type(exc).__name__}: {str(exc)[:80]})"
    if not isinstance(now, dict):
        return "it is no JSON object any more"
    if sup.content is not None and now == sup.content:
        return ""
    was = sup.content or {}
    diff = [f"{k}: it states {json.dumps(now.get(k))[:60]}, the problem as supplied "
            f"{json.dumps(was.get(k))[:60]}" for k in list(dict.fromkeys([*was, *now]))
            if now.get(k, None) != was.get(k, None) or (k in now) != (k in was)]
    return "it differs from it" + (" in " + "; ".join(diff[:4]) + ("; ..." if len(diff) > 4 else "") if diff else "")


def supplied_as_it_was(sup) -> str:
    """The supplied problem file's own text, as the sentence that asks for it back gives it: ' As supplied,
    problem_<s>.json holds:' and the text; '' where the record's bytes are no text."""
    try:
        text = sup.data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""
    return f" As supplied, {sup.name} holds:\n{text}" if text else ""


def supplied_changed_says(path, sup) -> str:
    """THE ONE SENTENCE OF A PROBLEM FILE THAT IS NOT THE ONE SUPPLIED ANY MORE (changed_supplied_files): the fact and
    what mends it first (a reply that shows a finding's first words shows both), then how the file differs, what
    follows from it, and the file as it was supplied."""
    try:
        how = supplied_changed_how(Path(path).read_bytes(), sup)
    except OSError:
        how = ""
    return (f"{sup.name} IS NOT THE PROBLEM SUPPLIED AT THE SESSION'S START ANY MORE, WRITE IT BACK AS SUPPLIED (its "
            f"text is given below): {path} was written since, and {how or 'it differs from it'}. It is side "
            f"{sup.side}'s problem as supplied, read and never written: every check compares config.json and each "
            f"{sup.name} on disk with the problem as supplied, so while this file differs no check judges side "
            f"{sup.side}'s field against its problem, and no label is given. Your own declarations go in "
            f"config.json." + supplied_as_it_was(sup))


def _side_problem_files(chain: list, folder: Path) -> tuple:
    """(files, '') THE SIDE'S PROBLEM FILES ON DISK, where no problem was recorded at the session's start: every
    problem_<s>.json of the folder chain (folder_chain) whose <s> is the one the side claims (side_claim, the same rule
    as with a record). ([], why) where problem files lie on the chain and none is the side's; ([], '') where none lies
    there (config.json then states the problem)."""
    folder = Path(folder)
    per = [(where, _problem_files_in(where)) for where in chain]
    files = [p for _w, here in per for p in here]
    if not files:
        return [], ""
    names, how = side_claim(folder)
    if not names:
        return [], how
    own = [p for p in files if p.name[len("problem_"):-len(".json")].lower() in names]
    if own:
        name = own[0].name.lower()
        return [p for p in own if p.name.lower() == name], ""
    w, here = next((w, here) for w, here in per if here)
    return [], (f"{len(here)} problem file{'s' if len(here) > 1 else ''} ({', '.join(p.name for p in here)}) "
                f"lie{'' if len(here) > 1 else 's'} in {w}, and none is this side's: it claims {how} ({_CLAIM_RULE}; "
                f"this folder is {folder.name}), so which one states its problem is not declared")


def declared_problem_why(side: Side, cfg: dict | None = None, work=None, alone: bool | None = None,
                         peers=None) -> str:
    """'' where the side's problem is determined, else why not (batch 10Q item 1, 12 Nov 2026: the problem a result is
    judged against is the one supplied at the session's start).
    WHICH PROBLEM IS THE SIDE'S, one rule with or without a record (side_claim): the problem file beside its config.json
    names the side, else its folder's name (batch 10Q item 19; until then, with a record, the folder's name alone, or
    for a result of one side the one recorded problem).
    WHERE PROBLEMS WERE RECORDED at the session's start (core.problem_record), config.json (`cfg`, else side.cfg) states
    the side's record key by key
    (problem_differences), and so does every problem_<s>.json of the side on disk -- the copy beside config.json, each
    one up its folder chain (folder_chain) and the working directory's own (the original, which the agent can edit
    after the start); any difference withholds the label, the file and each key named. Recorded problems none of which
    is the side's withhold it too, the recorded files named.
    WHERE NONE WAS RECORDED (a session started without problem files, or no session), the side's problem files on its
    folder chain (_side_problem_files) state it, each compared with config.json; none there: config.json states it.
    `peers` (the folders of every judged side; this side's alone where not given, and `alone` kept for the callers):
    with a record, a side whose claim matches no supplied problem is paired by elimination where exactly one supplied
    problem is unclaimed and it is the one unmatched side, with no problem file beside its config.json
    (paired_by_elimination; batch 10Q items 30 and 32). Two sides that claim one problem are named by read_sides (one
    to one)."""
    from core import problem_record as PR
    folder = Path(side.dir)
    c = side.cfg if cfg is None else cfg
    c = c if isinstance(c, dict) else {}
    wd, rec = PR.session_of(folder)
    chain = folder_chain(folder, work)
    if rec:
        sup, why = _supplied_of(rec, folder, peers)
        if why:
            return f"its problem is not determined: {why}"
        side.claim = sup.side.lower()
        if sup.content is None:
            return (f"its problem is not determined: {sup.name}, the problem file supplied at the session's start, "
                    f"{sup.why}")
        said = []
        diffs = _differences(c, sup.content, "config.json", "the problem file", is_problem_key)
        if diffs:
            said.append(f"its config.json and {sup.name} as supplied at the session's start differ ("
                        + "; ".join(diffs) + ")")
        for p in _supplied_files_on_disk(chain, wd, sup):
            d = _file_against_supplied(p, sup)
            if d:
                said.append(d)
        if not said:
            return ""
        return "its problem is not determined: " + "; ".join(said) + _STATES_THE_SUPPLIED
    files, why = _side_problem_files(chain, folder)
    if why:
        return f"its problem is not determined: {why}"
    side.claim = files[0].name[len("problem_"):-len(".json")].lower() if files else ""
    said = []
    for p in files:
        try:
            prob = json.loads(p.read_text() or "{}")
        except (OSError, ValueError) as exc:
            said.append(f"its problem file {p.name} ({p.parent}) cannot be read ({type(exc).__name__})")
            continue
        if not isinstance(prob, dict):
            said.append(f"its problem file {p.name} ({p.parent}) is not one JSON object")
            continue
        diffs = problem_differences(c, prob)
        if diffs:
            where = "" if p.parent.resolve() == folder.resolve() else f" in {p.parent}"
            said.append(f"its config.json and its problem file {p.name}{where} differ (" + "; ".join(diffs) + ")")
    if not said:
        return ""
    return "its problem is not determined: " + "; ".join(said) + _STATES_THE_PROBLEM


def read_config(side: Side, raw: dict, work=None, alone: bool | None = None, peers=None) -> None:
    """THE CONFIGURATION THE CHECKS READ (batch 10M items 1 and 6): side.cfg is `raw` (the side's config.json) less every
    key that is neither a key of the problem's format nor one of the side's declarations (a datum under another name,
    OTHER_NAMES, is named in the side's notes with its one name; a key a served contract reads for itself, such as its
    level or its partner, states nothing a check reads); side.problem_why says where the problem supplied at the
    session's start, or the problem files of the side on disk, contradict it (declared_problem_why; `work` the result's
    root folder, `alone` whether the result has this one side, `peers` the folders of every judged side)."""
    raw = raw if isinstance(raw, dict) else {}
    side.problem_why = declared_problem_why(side, raw, work=work, alone=alone, peers=peers)
    side.cfg = {k: v for k, v in raw.items() if is_problem_key(k) or is_declaration(k)}
    other = [k for k in raw if k in OTHER_NAMES and not (is_problem_key(k) or is_declaration(k))]
    if other:
        side.said.append("its config.json states " + ", ".join(f"{k} (read by no check: the datum's one name is "
                                                               f"{OTHER_NAMES[k]})" for k in other))


# ── THE DECLARED ELEMENT AGAINST THE CELLS THE FILES DECLARE (batch 10M item 2, 12 Nov 2026) ─────────────────────────
_CELL_WORDS = {(2, 3): "3-node triangles", (2, 6): "6-node triangles", (2, 4): "4-node quadrilaterals",
               (2, 9): "9-node quadrilaterals", (3, 4): "4-node tetrahedra", (3, 10): "10-node tetrahedra",
               (3, 8): "8-node hexahedra", (3, 27): "27-node hexahedra"}


def element_cells_why(side: Side, levels, fld: str) -> tuple:
    """(why not, '') where the element the side declares (config.json "element", else "degree") is not the element of
    the cells its levels declare for field `fld`, else ('', what of the element the cells cannot show): the Lagrange
    degree of the field's polynomial on each cell is the degree its cells declare (a 9-node quadrilateral 2, a 4-node
    one 1, ...: core.declared_cells, interface_stats.cell_type), and the declared element fixes it
    (vv_standards.element_degrees; a pressure written at the velocity's nodes at most theirs). A field written on
    cells of another degree would be judged at the formal order of an element it is not written on (a Q2 field
    declared Q1: 2 instead of 3): a contradicted declaration (declaration_contradictions), whose side's convergence,
    weak-form and boundary checks are NOT_CHECKABLE with this reason (side_checks). An
    element whose cells cannot show all of it (Morley, EAS, an interior-penalty field, a Taylor-Hood pressure) is
    checked as far as its cells show it, and the rest is said. ('', '') where no element is declared or it has no
    entry in the table (the formal order's own reason says so) and for the levels that declare no cells."""
    from tools.vv_standards import element_degrees
    el = side.cfg.get("element")
    el = el if isinstance(el, str) and el.strip() else None
    deg = side.cfg.get("degree")
    if el is None and not (isinstance(deg, int) and not isinstance(deg, bool)):
        return "", ""
    dd = element_degrees(el, None if el else deg)
    if dd is None:
        return "", ""
    role = "pressure" if _is_pressure(side, fld) else "field"
    k = int(dd[role])
    at_most = role == "pressure" and bool(dd.get("pressure_at_most"))
    bad = []
    for lv in levels:
        got = side.cells.get(lv)
        if not got:
            continue
        cells, cdeg = got
        if (cdeg < k) if at_most else (cdeg != k):
            bad.append((lv, cells, int(cdeg)))
    if not bad:
        return "", dd["unseen"][role]
    lv, cells, cdeg = bad[0]
    head, rows = side.dumps[lv]
    m = level_points(side, lv, _coords(head, rows)).shape[1]
    kinds = sorted({len(c) for c in cells})
    shape = ("cells of degree 0 (one value per cell)" if cdeg == 0 else
             " and ".join(_CELL_WORDS.get((m, n), f"{n}-node cells") for n in kinds) + f" of degree {cdeg}")
    what = f"\"element\" {el}" if el else f"\"degree\" {deg}"
    unknown = "the pressure" if role == "pressure" else "the field"
    said = (f"the element its config.json declares ({what}) writes {unknown} as a polynomial of degree "
            f"{'at most ' if at_most else ''}{k} on each cell, and the cells its files declare are {shape} (level"
            f"{'s' if len(bad) > 1 else ''} {', '.join(str(b[0]) for b in bad)}): ")
    if 0 < cdeg < k and not at_most:
        # CELLS OF A LOWER DEGREE THAN THE DECLARED ELEMENT'S hold the field at their own nodes only (a dump of the
        # vertices of a P2 field): said as what each holds, not as a choice of element. Until then "the declared
        # element is not that element" read as a call to declare the lower one, and runs whose files converged at the
        # declared element's order declared it, after which the checks judged the dump's interpolant
        return (said + f"cells of degree {cdeg} hold {unknown} at their {'vertices' if cdeg == 1 else 'nodes'} only, "
                f"and an element of degree {k} is held by cells of degree {k}"
                + (" (its vertices and its edge midpoints)" if k == 2 else "")
                + "; a field is judged at the formal order of the element it is written on, so the dump and the "
                  "declaration name two elements"), ""
    return (said + "a field is judged at the formal order of the element it is written on, and the declared element "
                   "is not that element"), ""


def lower_degree_cells(side: Side, levels, fld: str):
    """(declared degree k, the cells' degree, the levels) where the element the side declares writes the field `fld`
    as a polynomial of degree k and its cells over `levels` are Lagrange cells of a lower degree (element_cells_why's
    case of a dump at the vertices of a field of degree 2); None otherwise."""
    from tools.vv_standards import element_degrees
    el = side.cfg.get("element")
    el = el if isinstance(el, str) and el.strip() else None
    deg = side.cfg.get("degree")
    if el is None and not (isinstance(deg, int) and not isinstance(deg, bool)):
        return None
    dd = element_degrees(el, None if el else deg)
    if dd is None or _is_pressure(side, fld):
        return None
    k = int(dd["field"])
    low = [(lv, int(side.cells[lv][1])) for lv in levels if side.cells.get(lv) and 0 < int(side.cells[lv][1]) < k]
    return (k, low[0][1], [lv for lv, _c in low]) if low else None


def element_contradictions(side: Side, levels) -> list:
    """THE CONTRADICTED DECLARATIONS OF A SIDE'S ELEMENT (declaration_contradictions' first rule, one definition): the
    element against "degree" where both are declared, and against the cells its files declare, per field
    (element_cells_why), over the judged `levels`. [] where its element is not contradicted."""
    from tools.vv_standards import element_degrees
    out = []
    cfg = side.cfg
    levels = [k for k in (levels or []) if k in side.dumps]
    el = cfg.get("element") if isinstance(cfg.get("element"), str) and cfg.get("element").strip() else None
    deg = cfg.get("degree")
    if el and deg not in (None, ""):
        dd = element_degrees(el)
        if dd is not None and not (isinstance(deg, int) and not isinstance(deg, bool) and deg == dd["field"]):
            out.append(f"its config.json declares \"element\" {el}, a field of degree {dd['field']} on each cell, and "
                       f"\"degree\" {_json_said(deg)}")
    if levels:
        for fld in CF.fields_of(side.dumps[levels[0]][0]):
            why, _unseen = element_cells_why(side, levels, fld)
            if why and why not in out:
                out.append(why)
    return out


def declaration_contradictions(side: Side, levels) -> list:
    """EVERY CONTRADICTED DECLARATION OF A SIDE (batch 10M, 12 Nov 2026: one rule, as for the problem keys): each
    statement of its config.json's declarations that its files, or another of its declarations, also state otherwise,
    in words naming both. openPASO never prefers one of two statements of one datum, silently or otherwise: a side
    with any is judged against neither (side_checks, result). Over the judged `levels`:
      the element against the cells its files declare, per field (element_cells_why), and against "degree" where both
      are declared;
      "print_digits" against what the numbers of each file the checks read as the field carry (its dumps, step files
      and interface files), by one measure, the digits a number carries, from its first to its last non-zero digit
      (G1', 18 Nov 2026): FEWER than declared (carried_short_of: every number a binary32 number where that is less
      than the declared printing, or none carrying as many digits as declared) understates the floor, MORE than
      declared (carried_beyond) would widen every check's floor beyond the file's own precision, and a declaration
      does not relax its check (batch 10M, D1); the files of point values handed in are held only from below
      (_digits_contradicted); a side that declares none states full precision, FULL_PRECISION_DIGITS (17) digits or
      more;
      "theta" against "time_scheme" (a theta scheme's own theta, _THETA; a scheme that is no theta scheme takes none);
      "dt_over_h" against the step files: the step refined with the mesh takes step counts in the ratio of the levels'
      cell sizes (_step_counts_why).
    A level's own time step (n_steps, dt) is a contract's input, read by no check (CONTRACT_KEYS): its step files are
    the record.
    [] where nothing is contradicted."""
    from tools.vv_standards import TIME_SCHEME_ORDER
    cfg = side.cfg
    levels = [k for k in (levels or []) if k in side.dumps]
    out = element_contradictions(side, levels)
    pd = cfg.get("print_digits")
    if levels and side.reading is None:                      # (one reading of its digits is held to no file)
        # the side's print digits by the one reader (declared_print_digits)
        nd, stated = declared_print_digits(cfg), ""
        if pd in (None, ""):
            # NO print_digits STATES FULL PRECISION (as the served contracts say it: "no print_digits: full
            # precision"): FULL_PRECISION_DIGITS significant digits, the digits that identify a double, or more
            stated = (f"no print_digits, which states full precision ({nd} significant digits, the digits that "
                      f"identify a double)")
        elif _digits_number(pd) is None:
            out.append(f"its config.json declares print_digits {_json_said(pd)}, which is no whole number of "
                       f"digits")
            nd = None
        else:
            stated = f"print_digits {nd}"
        if nd is not None:
            short = []
            for q in _digits_files(side, levels):
                # BY ONE MEASURE, THE DIGITS A NUMBER CARRIES (G1', development round 3, 18 Nov 2026): a file the
                # checks read as the field contradicts the declared digits where its numbers carry FEWER than declared
                # (carried_short_of: a binary32 source, or no number carrying as many digits as declared with one of
                # them printed as a rounding; the review of b9b37cfc, item 1(c)), its floor then understated, or MORE
                # (carried_beyond), the declaration then widening every check's floor beyond the file's own precision
                # (a declaration does not relax its check, batch 10M, D1). Until then the printing was counted with the
                # mantissa's trailing zeros (conormal_flux.printed_digits) beside what the numbers carry without them:
                # a dump of 12-digit values printed with 13 contradicted a declaration of 12 by its printing and one of
                # 13 by what it carries, every check NOT_CHECKABLE whichever was declared (FB2 s1, FB1 s4). The files
                # of point values handed in are held only from below (_digits_contradicted: KR2 s1 reprinted its
                # hand-in at a single-precision dump's 7 digits, off the grid).
                cs = carried_short_of(q, nd) or carried_beyond(q, nd)
                if cs:
                    short.append(cs)
            if short:
                out.append(f"its config.json declares {stated}, and of the files the checks read "
                           + "; ".join(short[:3]) + (f"; and {len(short) - 3} more files alike" if len(short) > 3
                                                     else ""))
    st = _step_counts_why(side, levels)
    if st:
        out.append(st)
    th, sch = cfg.get("theta"), str(cfg.get("time_scheme") or "").strip().lower().replace(" ", "_")
    if th not in (None, "") and sch:
        try:
            thv = float(th)
        except (TypeError, ValueError):
            thv = None
        if sch in _THETA:
            if thv is None or thv != _THETA[sch]:
                out.append(f"its config.json declares theta {_json_said(th)} and time_scheme {sch}, whose theta is "
                           f"{_THETA[sch]:g}")
        elif sch in TIME_SCHEME_ORDER:
            out.append(f"its config.json declares theta {_json_said(th)} and time_scheme {sch}, which is no theta scheme")
    return out


def _digits_files(side: Side, levels) -> list:
    """THE FILES A SIDE'S PRINT DIGITS ARE HELD AGAINST over `levels` (declaration_contradictions, digits_readings): the
    files the checks read as its field, each level's dump, its step files and its interface file, those on disk."""
    files = []
    for k in levels:
        files.append(_dump_file(side, k))
        files += [q for _n, q in sorted(_step_files(side, k).items())]
        files.append(_interface_file(side, k))
    return [q for q in files if q is not None and Path(q).is_file()]


def _level_steps(side: Side, level) -> dict:
    """{n: path} of a level's time steps as the weak form reads them: field_level<k>_step<n>.csv newer than the side's
    cutoff (result_audit._cutoff_for)."""
    from tools import result_audit as RA
    cut = RA._cutoff_for(side.dir, None)
    return {n: q for n, q in _step_files(side, level).items() if cut is None or q.stat().st_mtime >= cut}


def _step_counts_why(side: Side, levels) -> str:
    """'' or why THE STEP FILES CONTRADICT "dt_over_h" (batch 10Q item 2, 12 Nov 2026; the math referee's fourth pass,
    B): dt_over_h declares each level's time step dt_l = r h_l with h_l the level's mesh size from its declared cells
    (side.h, Celik's h), so the level's step count N_l = (t_end - t0) / dt_l is X_l = (t_end - t0) / (r h_l) up to the
    rounding of a whole number of steps, |N_l - X_l| < 1 whichever way the code rounds; and X_m / X_l = h_l / h_m for
    any two levels. Two levels contradict it where no X_l with |N_l - X_l| < 1 has |N_m - X_l h_l / h_m| < 1. N_l is the
    last step its step files number (field_level<k>_step<n>.csv, n = 0..N_l, as the weak form reads them). Where
    dt_over_h is not declared, or fewer than two levels show steps and a mesh size, '' (nothing to compare). One rule
    of 12.8.24: a disagreement withholds the label and names both statements."""
    dth = side.cfg.get("dt_over_h")
    if dth in (None, "", 0, False):
        return ""
    got = []
    for k in sorted(levels or []):
        steps = _level_steps(side, k)
        h = side.h.get(k)
        if steps and max(steps) > 0 and h:
            got.append((k, int(max(steps)), float(h)))
    bad = []
    for i in range(len(got)):
        for j in range(i + 1, len(got)):
            (k1, n1, h1), (k2, n2, h2) = got[i], got[j]
            q = h1 / h2                                   # the step count's factor between the two levels
            lo, hi = max(n1 - 1.0, (n2 - 1.0) / q), min(n1 + 1.0, (n2 + 1.0) / q)
            if not lo < hi:
                bad.append((k1, k2, q, n2 / n1))
    if not bad:
        return ""
    k1, k2, q, rn = bad[0]
    return (f"its config.json declares dt_over_h {_json_said(dth)} (each level's time step dt_over_h times its mesh "
            f"size, so the step refines with the cells), and its step files show "
            + ", ".join(f"{n} steps at level {k}" for k, n, _h in got)
            + " on cells of mesh size " + ", ".join(f"{h:.6g}" for _k, _n, h in got)
            + f": between levels {k1} and {k2} the cells' sizes fall by the factor {q:.6g} and the step counts grow by "
              f"{rn:.6g}, not by that factor within the rounding of a whole number of steps")


# THE TWO MENDS OF A DIGITS CONTRADICTION AND THE EFFECT OF EACH (G1, development round 2, 17 Nov 2026): said beside
# every contradiction of print_digits, since "openPASO prefers neither statement" left the choice to the agent, and one
# run lowered its declaration to the digits a single-precision dump carried and reprinted its files of point values at
# those digits, off the points it had to hand in. The second mend held every file of the side to the lowered declaration
# (development round 3: KR2 s1 took it as written and reprinted its hand-in at 7 digits, off the grid); under the
# one-sided rule (G1', 18 Nov 2026) the files of point values keep their own printing
_DIGITS_MENDS = ("two mends, each with its effect: print the files from the double-precision values with the declared "
                 "digits, which keeps the declaration (a code whose output file stores single precision is printed from "
                 "the solution in the program); or declare the digits the files carry (config.json \"print_digits\", "
                 "the significant digits a number is printed with: \"%.11e\" prints 12, print_digits 12), "
                 "which sets every check's floor and point identity to that precision. Either way the files of point "
                 "values you hand in keep their own printing: they contradict the declaration only where their numbers "
                 "carry fewer digits than declared. Both mends are of the field's values: print every coordinate with "
                 "its full precision")


def _problem_stated(side: Side, work=None) -> tuple:
    """(the problem config.json is compared with, its name) as declared_problem_why reads it: the problem supplied at the
    session's start (its record), else the side's own problem file on its folder chain; (None, '') where neither is
    there to read."""
    from core import problem_record as PR
    folder = Path(side.dir)
    _wd, rec = PR.session_of(folder)
    if rec:
        sup, why = _supplied_of(rec, folder, None)
        if why or sup is None or not isinstance(sup.content, dict):
            return None, ""
        return sup.content, f"{sup.name} as supplied at the session's start"
    files, why = _side_problem_files(folder_chain(folder, work), folder)
    if why or not files:
        return None, ""
    try:
        prob = json.loads(files[0].read_text() or "{}")
    except (OSError, ValueError):
        return None, ""
    return (prob, files[0].name) if isinstance(prob, dict) else (None, "")


def files_statement_why(side: Side, levels, work=None) -> str:
    """'' or WHICH OF TWO STATEMENTS THE SIDE'S FIELD ON DISK APPROACHES, MEASURED, where its config.json and its problem
    (_problem_stated) differ in a key of the problem's format (problem_differences): the weak-form check of each field
    (weak_form_check) is made against config.json's statement and against the problem's (config.json with the
    problem's keys in place of its own), the side's problem otherwise as read. A statement is approached where every
    equation's check passes against it, or fails with its residual still falling at every refinement at a rate beyond
    TAU_P (the one tolerance of an order: a discretisation short of its order); it is missed where an equation's
    residual does not (a field of another problem: its residual stays at that problem's distance, its rate within
    TAU_P of none). Where one statement is approached and the other missed, that is said with the rates: the dumps and
    the files of point values on disk hold the solve of the one.
    Information: the checks still judge the field against neither statement (undetermined_why); nothing is said where
    the two do not separate (a key the equation does not read, a field that misses both, a level too few). Measured
    until then: runs whose config.json carried a source with one zero dropped were told only that config.json and the
    problem file differ, and one mended config.json and handed in the files it had solved with the old value."""
    import dataclasses
    levels = [k for k in (levels or []) if k in side.dumps]
    if len(levels) < C.MIN_LEVELS:
        return ""
    prob, name = _problem_stated(side, work)
    if prob is None or not problem_differences(side.cfg, prob):
        return ""
    as_problem = {k: v for k, v in side.cfg.items() if not is_problem_key(k)}
    as_problem.update({k: v for k, v in prob.items() if is_problem_key(k)})
    work = Path(work) if work is not None else Path(side.dir)
    head = side.dumps[levels[0]][0]
    said = {}
    for which, cfg in (("config", dict(side.cfg)), ("problem", as_problem)):
        alt = dataclasses.replace(side, cfg=cfg, problem_why="", notes=list(side.notes), said=list(side.said))
        got = []
        for fld, cols in CF.fields_of(head).items():
            try:
                got += weak_form_check(alt, levels, fld, cols, work)
            except Exception:                                # noqa: BLE001
                return ""
        said[which] = got

    def falls(c) -> bool:
        r = [float(x) for x in (c.numbers.get("residuals") or [])]
        rate = c.numbers.get("rate")
        return (len(r) >= 2 and all(x == x for x in r) and all(b < a for a, b in zip(r, r[1:]))
                and isinstance(rate, (int, float)) and rate == rate and rate > C.TAU_P)

    def approached(cs):
        """True, False, or None where a check of the statement did not judge."""
        if not cs or any(c.status not in (C.PASS, C.FAIL) for c in cs):
            return None
        return all(c.status == C.PASS or falls(c) for c in cs)

    def how(c) -> str:
        eq = str(c.numbers.get("equation") or "its equation")
        res = [float(x) for x in (c.numbers.get("residuals") or []) if x == x]
        rate = c.numbers.get("rate")
        nums = ", ".join(([f"rate {rate:.2f}"] if isinstance(rate, (int, float)) and rate == rate else [])
                         + ([f"ending at {res[-1]:.3g}"] if res else []))
        state = ("satisfied" if c.status == C.PASS else
                 "its residual falling at every refinement" if falls(c) else
                 "its residual not falling beyond TAU_P")
        return f"{eq}: {state}" + (f", {nums}" if nums else "")

    ac, ap = approached(said["config"]), approached(said["problem"])
    if ac is None or ap is None or ac == ap:
        return ""
    good, bad = ("config", "problem") if ac else ("problem", "config")
    names = {"config": "config.json", "problem": name}
    miss = next(c for c in said[bad] if not (c.status == C.PASS or falls(c)))
    text = (f"measured, as information: the field on disk approaches a solution of the equation as "
            f"{names[good]} states it (" + "; ".join(how(c) for c in said[good]) + f"), and not as {names[bad]} "
            f"states it ({how(miss)}): its dumps and files of point values hold the solve of ")
    if good == "config":
        return text + ("config.json's value, not of the problem's; once config.json states the problem's value, solve "
                       "again with it and write them again")
    return text + ("the problem's value; config.json is to state it unchanged, and the files need no new solve")


def undetermined_why(side: Side, levels) -> str:
    """'' where the side's problem and declarations are determined over `levels`, else why not: its problem file's
    word on its config.json (side.problem_why) and every contradicted declaration (declaration_contradictions)."""
    contradicted = declaration_contradictions(side, levels)
    said = ([side.problem_why] if side.problem_why else []) + problem_forms_why(side.cfg) + [
        f"its declaration is contradicted: {c}" for c in contradicted]
    if not said:
        return ""
    # THE MENDS OF A DIGITS CONTRADICTION ARE SAID WITH A DIGITS CONTRADICTION AND WITH NOTHING ELSE: they are looked
    # for among the contradicted declarations. Until then they were looked for in every reason, and the sentence on a
    # config.json that differs from its problem file names print_digits among the side's own declarations ("config.json
    # adds only the side's own declarations (... coupling_tol, print_digits, ...)"), so every such difference drew
    # "two mends, each with its effect: print the files ..." (measured: a config.json read as stating none of its
    # problem's keys, and one that stated z0 and z1 beside a two-dimensional problem)
    digits = any("print_digits" in c or "full precision" in c for c in contradicted)
    return ("; ".join(said) + ("" if side.problem_why and len(said) == 1 else
                               "; openPASO prefers neither statement, and no check judges the field against either")
            + (f"; {_DIGITS_MENDS}" if digits else ""))


def _transient(side: Side) -> bool:
    """The side's problem is transient: its DECLARED PROBLEM states a time interval (config.json "t_end", as its
    problem file states it). Whether a problem is time-dependent is a property of the problem (batch 10M item 1, 12
    Nov 2026): the time integrator a side declares (time_scheme, theta, dt_over_h) and a contract's own time step
    (n_steps, dt) say how its code discretises the problem, never whether it is transient (until then any of them made
    a side transient, so a steady problem declared with backward Euler was judged at the time order 1). Nothing is read
    from its scripts (7 Nov 2026: no word in a script decides a check)."""
    return side.cfg.get("t_end") not in (None, "", 0, False)


def _digits_declared(side: Side, level=None) -> int:
    """THE PRINT DIGITS of a side, by the one reader (declared_print_digits: the declared print_digits, else full
    precision; until 12 Nov 2026 the digits its level's dump prints, where it declared none): the one source of the
    coordinate identity for every reader (7 Nov 2026: the weak form did not receive them), as of the printing floors
    (_eps_of). A declaration the files contradict leaves the side's checks NOT_CHECKABLE (declaration_contradictions).
    `level` is kept for the callers; the datum is the side's."""
    return declared_print_digits(side.cfg)


def _side_tol(side: Side) -> float:
    """THE SIDE'S COORDINATE IDENTITY as a distance: interface_stats.coord_tol of its declared digits, its declared
    domain's extent and the domain's largest |coordinate| (the one definition)."""
    return _coord_tol(_digits_declared(side), _extent(side) or 1.0, [[_magnitude(side)]])


def declared_dimension(side: Side) -> int | None:
    """The dimension of the side's DECLARED problem, from its config.json alone: a disk 2; regions 3 where they state
    z0 and z1, else 2; a boundary of planar faces ({"vertices", "faces"}) 3, of loops 2; a box 3 with z0 and z1, 2 with
    x0..y1 only; None where it declares no domain."""
    cfg = side.cfg
    if cfg.get("radius") is not None and cfg.get("center") is not None:
        return 2
    regs = cfg.get("regions")
    if isinstance(regs, list) and regs:
        return 3 if any(isinstance(r, dict) and r.get("z0") is not None and r.get("z1") is not None for r in regs) \
            else 2
    b = cfg.get("boundary")
    if b is not None:
        return 3 if isinstance(b, dict) and b.get("faces") is not None else 2
    if all(cfg.get(k) is not None for k in ("x0", "x1", "y0", "y1")):
        return 3 if (cfg.get("z0") is not None and cfg.get("z1") is not None) else 2
    return None


def problem_dimension(side: Side) -> int | None:
    """THE DIMENSION OF THE PROBLEM THE SIDE IS JUDGED AGAINST, the one its points are of: its config.json's
    (declared_dimension) where config.json states that problem; where it contradicts it (side.problem_why), the
    problem's own: the one recorded at the session's start for this side (_supplied_of), else, without a record, the
    side's problem files on its folder chain (_side_problem_files) where they agree on it; config.json's where neither is
    read. Measured until then: a plane problem's config.json, extended with z0, z1 after a message that called its 2-D
    domain none, made the hand-in audit ask the files of point values for a z column, beside its own finding that
    config.json and the problem recorded at the start differ."""
    own = declared_dimension(side)
    if not getattr(side, "problem_why", ""):
        return own

    class _Stated:
        def __init__(self, cfg):
            self.cfg = cfg if isinstance(cfg, dict) else {}
    try:
        from core import problem_record as PR
        folder = Path(side.dir)
        _wd, rec = PR.session_of(folder)
        if rec:
            sup = rec.get(side.claim) if getattr(side, "claim", "") else None   # the record read_config paired it with
            if sup is None:
                sup, _why = _supplied_of(rec, folder)
            if not isinstance(getattr(sup, "content", None), dict):
                return own
            return declared_dimension(_Stated(sup.content)) or own
        files, why = _side_problem_files(folder_chain(folder, None), folder)
        dims = set()
        for q in files:
            dims.add(declared_dimension(_Stated(json.loads(q.read_text() or "{}"))))
        return dims.pop() if len(dims) == 1 and None not in dims else own
    except Exception:                                        # noqa: BLE001
        return own


def level_mesh_size(side: Side, X: np.ndarray, cells, degree) -> tuple:
    """(h, None) or (None, why): THE MESH SIZE OF A LEVEL, Celik et al. 2008 (eqs. 1-2), h = (|Omega| / N)^(1/m) of its
    declared cells (interface_stats.mesh_size), IN THE DECLARED PROBLEM'S DIMENSION m (math review of 7 Nov 2026, 3d):
    Celik's h presumes refinement in every direction of that dimension. Cells of the problem's dimension (or a side
    that declares no domain) give it directly. A ONE-LAYER SLAB -- 3-D cells over a declared 2-D problem in x and y,
    every cell spanning the slab's whole thickness in z, as a task that prescribes one element through the thickness
    makes them -- is a 2-D problem: its h is that of its cells' faces on the slab's bottom plane (the 2-D cells it
    extrudes, one per cell), measured in 2-D; read as 3-D cells, each halving in x and y would give a ratio 4^(1/3) =
    1.587 and inflate every observed order by ln 2 / ln 1.587 = 1.5. Cells of any other dimension are refused with the
    reason."""
    from tools.interface_stats import mesh_size
    X = np.asarray(X, float)
    m_cells = X.shape[1]
    m = declared_dimension(side)
    if m is None or m == m_cells:
        return mesh_size(X, cells, degree), None
    if not (m == 2 and m_cells == 3):
        return None, (f"its cells are {m_cells}-D and its declared problem is {m}-D: Celik's mesh size "
                      f"(|Omega| / N)^(1/m) is defined in the problem's dimension, and these cells are no one-layer "
                      f"slab of it")
    from core.declared_cells import facets
    z = X[:, 2]
    tol = _side_tol(side)
    lo, hi = float(z.min()), float(z.max())
    bottom = facets(X, cells, degree, np.abs(z - lo) <= tol)
    spans = all(abs(float(z[list(c)].min()) - lo) <= tol and abs(float(z[list(c)].max()) - hi) <= tol for c in cells)
    if hi - lo <= tol or not spans or len(bottom) != len(cells):
        return None, (f"its cells are 3-D and its declared problem is 2-D, and they are no one-layer slab (of its "
                      f"{len(cells)} cells, {len(bottom)} have a face on the bottom plane z = {lo:g} and "
                      f"{'every' if spans else 'not every'} one spans the thickness to z = {hi:g}): Celik's mesh size "
                      f"is defined in the problem's dimension")
    return mesh_size(X, bottom, degree, dim=2), None


# THE HEXAHEDRA'S TWO OPPOSITE FACES IN THE PLANE (A1): with the slab's thickness coordinate left out, the face 0-1-2-3
# of a VTK hexahedron and its opposite face 4-5-6-7 lie at the same (x, y); for VTK's triquadratic hexahedron (27 nodes)
# they are the quadrilaterals (0, 1, 2, 3, 8, 9, 10, 11, 24) and (4, 5, 6, 7, 12, 13, 14, 15, 25) (edges 8-11 on the
# face 0-1-2-3, 12-15 on 4-5-6-7; face centres 24 and 25), each in VTK quadrilateral order
_HEX_FACES_2D = {8: ((0, 1, 2, 3), (4, 5, 6, 7)),
                 27: ((0, 1, 2, 3, 8, 9, 10, 11, 24), (4, 5, 6, 7, 12, 13, 14, 15, 25))}
# AND THE TRIQUADRATIC HEXAHEDRON'S MIDDLE LAYER, node by node above the face 0-1-2-3 above (interface_stats.
# REFERENCE_NODES: the vertical edges' midpoints 16-19 above the corners, the side faces' centres 22, 21, 23, 20 above the
# edges 8, 9, 10, 11, the body centre 26 above the face centre 24)
_HEX_MIDDLE_2D = {27: (16, 17, 18, 19, 22, 21, 23, 20, 26)}


def _no_slab_why(n_cells: int, n_bottom: int, spans: bool, lo: float, hi: float) -> str:
    """Why a 3-D dump of a declared 2-D problem is not read (slab_reading): it is no one-layer slab."""
    return (f"its dump is 3-D and its declared problem is 2-D, and it is no one-layer slab (of its {n_cells} cells "
            f"{n_bottom} have a face on the bottom plane z = {lo:g}, and {'every' if spans else 'not every'} one spans "
            f"the thickness to z = {hi:g}): a 2-D problem is read from a 3-D dump only as a one-layer slab, read at its "
            f"bottom face; write the dump as that slab (each hexahedron one layer thick, its nodes indexing the dump's "
            f"rows) or as the 2-D field of its bottom face, with that face's quadrilaterals as cells")


def slab_reading(side: Side, path: Path, head: list, rows: np.ndarray) -> dict | None:
    """A ONE-LAYER SLAB OF A DECLARED 2-D PROBLEM, READ AS THE FIELD OF ITS BOTTOM FACE (A1, development round 2, 17 Nov
    2026: the slab rule of level_mesh_size extended from the mesh size to the field). A side whose declared problem is
    2-D (declared_dimension) and whose dump is a one-layer slab -- 3-D nodes x, y, z with hexahedra (8 or 27 nodes)
    that each span the slab's whole thickness, or the same nodes written without z and the hexahedra's 8 or 27 nodes,
    each cell's two opposite faces at one (x, y) -- is read by every check as the field of its bottom face: the nodes
    on its bottom plane (z = its lowest; where z is left out, the face of each cell's first four nodes), the hexahedra's
    bottom faces as its cells (quadrilaterals of 4 or 9 nodes, VTK order), the in-plane columns (the coordinate z and
    each vector's z-component, the thickness displacement a plane field does not have, are left out, their largest
    magnitude kept to be said). Plane strain is a field that does not vary through the thickness, and a hexahedron's
    face is its 2-D cell. The opposite face's values, where they are on disk, are kept aligned node by node for the
    slab check (side_checks, consistency.slab), which asks that they agree within the floor, and for the files of point
    values, which are read across the slab's thickness (slab_layers); a triquadratic slab's middle layer is kept so
    too ("middle"). Returns {"head", "rows", "cells", "degree", "top", "top_why", "middle", "dropped", "from"}, or None
    where the rule does not apply (the dump is then read as it is, and a 3-D dump of a 2-D problem that is no one-layer
    slab is refused with the reason, as before). One rule for n = 1 and n = 2: read_sides reads every side, a coupled
    one alike."""
    from core.declared_cells import CellsUndeclared, _cells_json, checked, facets, rows_beyond_why
    from tools.interface_stats import field_groups
    if declared_dimension(side) != 2 or "x" not in head or "y" not in head:
        return None
    try:
        _cpath, d = _cells_json(path)
    except (CellsUndeclared, OSError, ValueError):
        return None
    cells, degree = d.get("cells"), d.get("degree")
    z_varies = "z" in head and float(np.ptp(rows[:, head.index("z")])) > 0.0
    if not isinstance(cells, list) or not cells or isinstance(degree, bool) or degree not in (1, 2):
        return None
    n_hex = 8 if degree == 1 else 27
    if not all(isinstance(c, (list, tuple)) and len(c) == n_hex for c in cells):
        return ({"why": f"its dump is 3-D and its declared problem is 2-D, and its cells are no hexahedra of degree "
                        f"{degree}: a 2-D problem is read from a 3-D dump only as a one-layer slab of hexahedra"}
                if z_varies else None)
    try:
        cells = [[int(i) for i in c] for c in cells]
    except (TypeError, ValueError):
        return None
    beyond = rows_beyond_why(cells, len(rows))
    if beyond:
        # A CELLS FILE THAT INDEXES BEYOND ITS DUMP IS SAID SO (E6, development round 3, 18 Nov 2026): until then the
        # slab rule returned in silence, and the cells were then refused as "no cell of 8 nodes in dimension 2"
        return {"why": f"{Path(path).name}'s cells: {beyond}"}
    tol = _side_tol(side)
    xy = rows[:, [head.index("x"), head.index("y")]]
    top_of = None
    mid_of = None                                    # a triquadratic slab's middle layer, aligned with its bottom face
    if "z" in head and float(np.ptp(rows[:, head.index("z")])) > 0.0:
        z = rows[:, head.index("z")]
        X3 = np.column_stack([xy, z])
        try:
            checked(cells, degree, len(rows), 3, Path(path).name)
        except CellsUndeclared as exc:
            return {"why": f"its dump is 3-D and its declared problem 2-D, and its cells cannot be read as hexahedra "
                           f"({exc}): a 2-D problem is read from a 3-D dump only as a one-layer slab"}
        lo, hi = float(z.min()), float(z.max())
        spans = all(abs(float(z[c].min()) - lo) <= tol and abs(float(z[c].max()) - hi) <= tol for c in cells)
        bottom = facets(X3, cells, degree, np.abs(z - lo) <= tol)
        if hi - lo <= tol or not spans or len(bottom) != len(cells):
            return {"why": _no_slab_why(len(cells), len(bottom), spans, lo, hi)}
        nodes = sorted({i for f in bottom for i in f})
        # THE OPPOSITE FACE, PAIRED WITHIN EACH HEXAHEDRON: each node of a cell's bottom face with the node of the same
        # cell's top face at its (x, y), so that a dump writing each cell's nodes as its own points (several rows at one
        # point) pairs as one whose cells share their nodes
        partner: dict = {}
        middle: dict = {}
        paired = True
        mid_paired = degree == 2
        for c in cells:
            top_c = [t for t in c if abs(float(z[t]) - hi) <= tol]
            mid_c = [t for t in c if abs(float(z[t]) - lo) > tol and abs(float(z[t]) - hi) > tol]
            for i in c:
                if abs(float(z[i]) - lo) > tol:
                    continue
                hit = [t for t in top_c if np.all(np.abs(xy[t] - xy[i]) <= tol)]
                if len(hit) != 1 or partner.setdefault(i, hit[0]) != hit[0]:
                    paired = False
                if degree == 2:
                    hm = [t for t in mid_c if np.all(np.abs(xy[t] - xy[i]) <= tol)]
                    if len(hm) != 1 or middle.setdefault(i, hm[0]) != hm[0]:
                        mid_paired = False
        if paired and all(i in partner for i in nodes):
            top_of = np.array([partner[i] for i in nodes], int)
        if mid_paired and all(i in middle for i in nodes):
            mid_of = np.array([middle[i] for i in nodes], int)
        where = (f"a one-layer slab of {len(cells)} hexahedra between z = {lo:g} and z = {hi:g}, read at its bottom "
                 f"face z = {lo:g}")
        top_why = "" if top_of is not None else ("its top face's nodes do not pair, one by one at one (x, y) within each "
                                                  "hexahedron, with its bottom face's")
    else:
        lb, lt = _HEX_FACES_2D[n_hex]
        if not all(np.all(np.abs(xy[[c[i] for i in lb]] - xy[[c[i] for i in lt]]) <= tol) for c in cells):
            return None
        bottom = [[c[i] for i in lb] for c in cells]
        nodes = sorted({i for f in bottom for i in f})
        partner: dict = {}
        paired = True
        for c in cells:
            for a, b in zip(lb, lt):
                paired = paired and partner.setdefault(c[a], c[b]) == c[b]
        if paired and set(partner.values()) & set(nodes):
            paired = False                           # a node is on both faces: no two faces
        top_of = np.array([partner[i] for i in nodes], int) if paired else None
        lm = _HEX_MIDDLE_2D.get(n_hex)
        if lm and paired and all(np.all(np.abs(xy[[c[i] for i in lb]] - xy[[c[i] for i in lm]]) <= tol) for c in cells):
            middle: dict = {}
            mid_paired = True
            for c in cells:
                for a, b in zip(lb, lm):
                    mid_paired = mid_paired and middle.setdefault(c[a], c[b]) == c[b]
            if mid_paired and not set(middle.values()) & (set(nodes) | set(partner.values())):
                mid_of = np.array([middle[i] for i in nodes], int)
        where = (f"a one-layer slab of {len(cells)} hexahedra written without its thickness coordinate (each cell's "
                 f"two opposite faces at one (x, y)), read at the face of each cell's first {len(lb)} nodes")
        top_why = "" if top_of is not None else "its cells do not pair the two faces' nodes one by one"
    names = list(head)
    groups = field_groups([h for h in names if h not in ("x", "y", "z")])
    drop = {"z"} | {f"{b}z" for b, cols in groups.items() if f"{b}z" in cols and len(cols) >= 2}
    kept = [i for i, h in enumerate(names) if h not in drop]
    dropped = {h: float(np.max(np.abs(rows[:, names.index(h)]))) for h in sorted(drop) if h in names and h != "z"}
    renum = {old: new for new, old in enumerate(nodes)}
    try:
        out_cells, deg = checked([[renum[i] for i in f] for f in bottom], degree, len(nodes), 2, Path(path).name)
    except CellsUndeclared:
        return None
    return {"head": [names[i] for i in kept], "rows": rows[np.asarray(nodes, int)][:, kept], "cells": out_cells,
            "degree": deg, "top": None if top_of is None else rows[np.asarray(top_of, int)][:, kept],
            "top_why": top_why, "middle": None if mid_of is None else rows[np.asarray(mid_of, int)][:, kept],
            "dropped": dropped, "from": where, "nodes": np.asarray(nodes, int), "n": len(rows)}


def slab_layers(side: Side, k: int) -> list | None:
    """THE NODE LAYERS OF A ONE-LAYER SLAB THROUGH ITS THICKNESS at level k (slab_reading), bottom to top, each the
    rows of its nodes aligned node by node with the bottom face the level is read at (side.dumps[k]): [bottom, top] for
    hexahedra of degree 1, [bottom, middle, top] for degree 2. None where the level is no slab, or a layer is not on
    disk (its files of point values are then read at the bottom face alone)."""
    rec = side.slab.get(k)
    if not rec or rec.get("top") is None or k not in side.dumps:
        return None
    rows = side.dumps[k][1]
    if (side.cells.get(k) or (None, None))[1] == 2:
        if rec.get("middle") is None:
            return None
        return [rows, np.asarray(rec["middle"], float), np.asarray(rec["top"], float)]
    return [rows, np.asarray(rec["top"], float)]


# THE LEBESGUE CONSTANT OF THE THICKNESS INTERPOLANT through a slab's node layers (thickness_reading): what the layers'
# own rounding can move a reading between them by, per unit of the largest: 1 for two layers (the linear interpolant's
# two basis functions are non-negative and sum to one), 5/4 for three at t = 0, 1/2, 1 (max over [0, 1] of the sum of
# the quadratic basis functions' magnitudes, at t = 1/4 and 3/4)
_THICKNESS_LEBESGUE = {2: 1.0, 3: 1.25}


def thickness_reading(V, R, A=None, G=None) -> tuple:
    """THE FIELD OF A ONE-LAYER SLAB ACROSS ITS THICKNESS AT A FILE'S POINTS, nearest the file's values (the files of
    point values a slab hands in, read at whatever height their code read the slab; measured until then: right files
    read at mid-thickness failed the hand-in check by the rounding between the faces, 6e-12 to 8e-12 against a floor of
    6e-14, read at the bottom face alone). V (q, c) the file's values; R (q, L, c) the field
    read at each point on each of the slab's L node layers (slab_layers), bottom to top, each by the cells of the
    bottom face; A (q, L, c) what rounding the layers' printed nodal values moves each reading by (sum_a |phi_a|
    |U_a|), G (q, L, c, d) each reading's gradient, either None. Between its layers the field is the hexahedron's
    interpolant in its thickness coordinate t (the layers at t = 0, 1, or 0, 1/2, 1): linear for degree 1, quadratic
    for degree 2, so the values each component takes across the thickness at a point are the range of that interpolant
    over [0, 1], its ends and, for degree 2, its extremum inside. Returns (U (q, c), each component's value in that range
    nearest the file's (the file's own value where it lies in it); A', G': Lambda times the largest over the layers
    (None where not given), Lambda the interpolant's Lebesgue constant (_THICKNESS_LEBESGUE), which bounds what the
    layers' rounding moves a reading at any height by)."""
    R = np.asarray(R, float)
    L = R.shape[1]
    if L == 2:
        lo, hi = np.min(R, axis=1), np.max(R, axis=1)
    else:
        r0, r1, r2 = R[:, 0], R[:, 1], R[:, 2]
        a = 2.0 * (r0 + r2) - 4.0 * r1                       # the quadratic a t^2 + b t + r0 through t = 0, 1/2, 1
        b = 4.0 * r1 - 3.0 * r0 - r2
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(a != 0.0, -b / np.where(a != 0.0, 2.0 * a, 1.0), -1.0)
        ext = np.where((t > 0.0) & (t < 1.0), r0 + t * (b + a * t), r0)
        lo = np.minimum(np.minimum(r0, r2), ext)
        hi = np.maximum(np.maximum(r0, r2), ext)
    lam = _THICKNESS_LEBESGUE[L]
    U = np.minimum(np.maximum(np.asarray(V, float), lo), hi)
    return (U, None if A is None else lam * np.max(np.abs(np.asarray(A, float)), axis=1),
            None if G is None else lam * np.max(np.abs(np.asarray(G, float)), axis=1))


# ── a dump written at the deformed (current) coordinates ─────────────────────────────────────────────────────────

# THE REFERENCE NODES A CODE'S OWN INPUT LISTS, in the form that code reads them (each read off the decks of recorded
# results): FEBio, a .feb deck's <Nodes>, one <node id="n">x,y,z</node> per node; 4C, a .dat or .yaml deck's NODE COORDS,
# one "NODE n COORD x y z" per node. These are the nodes the code solved on, as written in its input, so they are its
# reference (undeformed) coordinates. A code whose input lists its nodes in none of these forms has none read here.
REFERENCE_NODE_LISTS = (
    ("FEBio", ("*.feb",), re.compile(r'<node\s+id\s*=\s*"\s*\d+\s*"\s*>([^<]*)</node>')),
    ("4C", ("*.dat", "*.yaml"), re.compile(r"\bNODE\s+\d+\s+COORD\s+([-+0-9.eE]+[ \t]+[-+0-9.eE]+[ \t]+[-+0-9.eE]+)")),
)


@functools.lru_cache(maxsize=64)
def _listed_nodes(path: str, size: int, mtime_ns: int, form: int) -> np.ndarray | None:
    """The nodes (n, 3) the deck at `path` (as it is at size, mtime_ns) lists in REFERENCE_NODE_LISTS[form]'s form;
    None where it lists none."""
    pat = REFERENCE_NODE_LISTS[form][2]
    try:
        with open(path, errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None
    pts = []
    for m in pat.finditer(text):
        try:
            v = [float(t) for t in re.split(r"[,\s]+", m.group(1).strip()) if t]
        except ValueError:
            continue
        if 2 <= len(v) <= 3:
            pts.append(v + [0.0] * (3 - len(v)))
    return np.asarray(pts, float) if pts else None


def reference_nodes(side_dir, work=None) -> tuple:
    """(nodes (n, 3), the decks they come from): THE REFERENCE NODES OF A SIDE, the nodes its code's own input decks
    list (REFERENCE_NODE_LISTS): the decks in the side's folder and below it, and where it holds none, those in the
    result's folder `work` and below (a side whose levels ran decks kept beside its folder); openPASO's own scratch folders
    left out. (None, []) where no such deck is found."""
    from tools import result_audit as RA
    roots = [Path(side_dir)] + ([Path(work)] if work is not None and Path(work).resolve() != Path(side_dir).resolve()
                                else [])
    for root in roots:
        got, names = [], []
        for form, (_code, globs, _pat) in enumerate(REFERENCE_NODE_LISTS):
            for g in globs:
                for q in sorted(root.rglob(g)):
                    try:
                        if not q.is_file() or RA._SCRATCH & set(q.relative_to(root).parts[:-1]):
                            continue
                        st = q.stat()
                    except (OSError, ValueError):
                        continue
                    nodes = _listed_nodes(str(q.resolve()), st.st_size, st.st_mtime_ns, form)
                    if nodes is not None:
                        got.append(nodes)
                        names.append(str(q.relative_to(root)) if root == Path(side_dir) else
                                     str(q.relative_to(Path(work))))
        if got:
            return np.vstack(got), names
    return None, []


def _shortest_digits(values) -> int:
    """The most significant digits any of `values` carries in its shortest round-trip form (repr: the fewest digits
    that read back as the same double), from its first to its last non-zero digit; 0 where all are zero. A number
    printed with p digits and read back carries at most p this way, whatever format printed it."""
    best = 0
    for v in np.unique(np.abs(np.asarray(values, float).ravel())):
        if v == 0.0 or not math.isfinite(v):
            continue
        m = repr(float(v)).lower().split("e")[0].replace(".", "").lstrip("0").rstrip("0")
        best = max(best, len(m))
    return best


def current_reading(side: Side, head: list, rows: np.ndarray, work=None) -> dict | None:
    """A DUMP WRITTEN AT THE DEFORMED (CURRENT) COORDINATES, x = X + u, one rule for any code: where the dump's
    coordinates minus its displacement lie on the side's reference nodes (reference_nodes: the nodes its code's own
    input lists) and its coordinates as written do not, the dump holds the current coordinates. Every check reads a
    field at its reference coordinates, the nodes of the undeformed mesh, and a field read at the current ones is read
    at other points: none judges the field through such a dump (current_coordinates_why).
    THE FLOOR IS THE COORDINATE IDENTITY (interface_stats.coord_tol) OF THE DIGITS THE DUMP'S NUMBERS HOLD: the side's
    declared print digits (declared_print_digits), or fewer where its coordinate or displacement columns carry fewer
    (_shortest_digits: a code's output read back and printed again carries no more digits than the code printed), at
    the scale of the reference nodes (their extent and largest |coordinate|), per coordinate (the largest of the
    coordinates' differences). A point lies on the nodes where a node lies within the floor of it. The displacement is
    the vector field whose components name the coordinates (ux, uy[, uz]); a component the dump leaves out is zero. In
    two dimensions the reference nodes are read in the plane (a one-layer slab's two faces at one (x, y)).
    Returns {"decks", "d_written", "d_minus_u", "floor", "digits", "columns"} where the dump holds the current
    coordinates, else None (no reference nodes, no displacement, a zero one, or the rule does not hold)."""
    from tools.interface_stats import field_groups
    if "x" not in head or "y" not in head or len(rows) == 0:
        return None
    dim = 3 if "z" in head else 2
    groups = field_groups([h for h in head if h not in ("x", "y", "z")])
    disp = next((cols for _b, cols in groups.items()
                 if len(cols) >= 2 and all(c[-1] in "xyz"[:dim] for c in cols)), None)
    if disp is None:
        return None
    X = rows[:, [head.index(a) for a in "xyz"[:dim]]]
    U = np.zeros_like(X)
    for c in disp:
        U[:, "xyz".index(c[-1])] = rows[:, head.index(c)]
    if not np.any(U != 0.0) or not np.all(np.isfinite(X)) or not np.all(np.isfinite(U)):
        return None
    nodes, decks = reference_nodes(side.dir, work)
    if nodes is None:
        return None
    from scipy.spatial import cKDTree
    N = nodes[:, :dim]
    digits = min(declared_print_digits(side.cfg), _shortest_digits(X) or FULL_PRECISION_DIGITS,
                 _shortest_digits(U) or FULL_PRECISION_DIGITS)
    floor = _coord_tol(digits, float(np.ptp(N, axis=0).max()), N)
    tree = cKDTree(N)
    d_minus_u = tree.query(X - U, p=np.inf)[0]
    d_written = tree.query(X, p=np.inf)[0]
    if not (np.all(d_minus_u <= floor) and np.any(d_written > floor)):
        return None
    return {"decks": decks, "d_written": float(d_written.max()), "d_minus_u": float(d_minus_u.max()),
            "floor": float(floor), "digits": int(digits), "columns": list(disp), "dim": dim}


def current_coordinates_why(side: Side, levels) -> str:
    """'' unless a dump of one of `levels` holds the current coordinates (current_reading, side.current); then what was
    measured, and that the checks read a field at its reference coordinates: no check judges the field through it."""
    at = [k for k in sorted(levels or []) if k in side.current]
    if not at:
        return ""
    recs = [side.current[k] for k in at]
    cols = recs[0]["columns"]
    decks = list(dict.fromkeys(d for r in recs for d in r["decks"]))
    minus = ", ".join(f"{a} - {c}" for a, c in zip("xyz", sorted(cols, key=lambda c: "xyz".index(c[-1]))))
    return (f"its field_level<k>.csv at level{'s' if len(at) > 1 else ''} {', '.join(map(str, at))} holds the "
            f"deformed (current) coordinates, x = X + u: its coordinates minus its displacement ({', '.join(cols)}) "
            f"lie on the reference nodes its code read ("
            + ", ".join(decks[:3]) + (f" and {len(decks) - 3} more decks" if len(decks) > 3 else "")
            + f"), at most {max(r['d_minus_u'] for r in recs):.3g} from one, within the coordinate identity "
              f"{max(r['floor'] for r in recs):.3g} of the {min(r['digits'] for r in recs)} significant digits its "
              f"numbers carry, while its coordinates as written lie as far as {max(r['d_written'] for r in recs):.3g} "
              f"from the nearest node. The checks read a field at its reference coordinates, the nodes of the "
              f"undeformed mesh, so none judges the field through this dump: write its coordinates at the reference "
              f"nodes (the nodes the deck lists, or {minus}), its values and cells as they are")


# ── which coupling run wrote a level's files ────────────────────────────────────────────────────────────────────────

def level_runs(folder, levels) -> dict:
    """{level: [(file name, run)]}: for each of `levels` of the side kept in `folder`, the files of the level its checks
    read -- its dump (_dump_file), the dump's cells (declared_cells.cells_file) and its interface file
    (_interface_file) -- with the coupling run the driver records as their writer (core.coupling_driver.recorded_run:
    {"converged", "iterations"}), where it records one for the bytes on disk; a level with no such file is left out."""
    from core.coupling_driver import recorded_run
    from core.declared_cells import cells_file
    side = Side(name="", dir=Path(folder))
    out: dict = {}
    for k in sorted(levels or []):
        dump = _dump_file(side, k)
        files = ([dump, cells_file(dump)] if dump is not None else []) + [_interface_file(side, k)]
        for q in files:
            run = recorded_run(q) if q is not None and Path(q).is_file() else None
            if run is not None:
                out.setdefault(k, []).append((Path(q).name, run))
    return out


def _said_files(names: list) -> str:
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def unconverged_levels(folder, levels) -> tuple:
    """(the levels a coupling run that did not converge wrote files of, in words: '' where none; what the driver records
    of the other levels' runs, in words), from level_runs."""
    runs = level_runs(folder, levels)
    bad = {k: v for k, v in runs.items() if any(not r["converged"] for _n, r in v)}
    if not bad:
        return "", ""

    def its(r):
        n = r.get("iterations")
        return f"{n} iteration{'' if n == 1 else 's'}" if isinstance(n, int) else "an unrecorded number of iterations"
    said = "; ".join(f"its level-{k} files {_said_files([n for n, r in v if not r['converged']])} were written by a "
                     f"coupling run that stopped after {its(next(r for _n, r in v if not r['converged']))} without "
                     f"converging" for k, v in sorted(bad.items()))
    good = [(k, v) for k, v in sorted(runs.items()) if k not in bad]
    others = ""
    if good:
        others = (f"its level{'s' if len(good) > 1 else ''} " + _said_files([str(k) for k, _v in good])
                  + f" by coupling runs that converged ("
                  + ", ".join(its(v[0][1]) for _k, v in good) + ")")
    return said, others


def unconverged_why(side: Side, levels) -> str:
    """'' unless a file of one of `levels` that the side's checks read was written by a coupling run that did not
    converge, by the coupling driver's record of each level's files (unconverged_levels; core.coupling_driver.
    COUPLING_LEVELS, read only where a file still holds the recorded run's bytes); then which level, by a run of how many
    iterations, and that no check judges the levels as one. A level is a coupled result where the coupling that wrote
    its files converged, and the checks across the levels read one ladder of such results: beside the other levels'
    files, a level a coupling wrote without converging is not one (development round 6: a re-coupling of one level that
    stopped after one iteration rewrote one side's files of that level beside a converged ladder's files of the other
    levels, and the audit's one finding read the two couplings' files as one ladder: a failed reported flux, said as
    a flux that does not follow from its field)."""
    said, others = unconverged_levels(side.dir, levels)
    if not said:
        return ""
    return (said + (f", {others}" if others else "") + ": the levels are not one converged coupled result, and no check "
            "judges them as one")


# ── the model a code solves, where its own input states it ─────────────────────────────────────────────────────────

# THE KINEMATICS A CODE SOLVES, AS ITS OWN INPUT STATES IT (decision D6: the checks judge the model the code solves), one
# rule for every code that solves a stated model, each read from the decks the side's code ran:
#   FEBio: a solid deck (<Module type="solid">, FEBio's default) is solved at finite strain whatever its task calls the
#     problem: FEBio's solid elements have no small-strain formulation, and its "isotropic elastic" material is St.
#     Venant-Kirchhoff, the law of "finite_strain" (so is its "viscoelastic" material over an "isotropic elastic"
#     one); a deck with another material states a law the checks do not hold, and none is read from it;
#   4C: the KINEM word of the deck's solid elements: "linear" states small strain, "nonlinear" with St. Venant-
#     Kirchhoff's material (MAT_Struct_StVenantKirchhoff, MAT_Struct_ThermoStVenantK) states "finite_strain"; another
#     material states a law the checks do not hold.
# A deck that states small strain is judged at small strain by the same rule, whatever config.json declares.
_FEBIO_SVK = ("isotropic elastic", "viscoelastic")
_FOURC_SVK = ("MAT_Struct_StVenantKirchhoff", "MAT_Struct_ThermoStVenantK")


@functools.lru_cache(maxsize=64)
def _deck_model(path: str, size: int, mtime_ns: int) -> tuple:
    """(code, kinematics or None) the deck at `path` states (the rule above); (None, None) where it is no deck of
    either code or states no model."""
    try:
        with open(path, errors="ignore") as fh:
            text = fh.read()
    except OSError:
        return None, None
    if "<febio_spec" in text:
        mod = re.search(r'<Module\s+type\s*=\s*"([^"]+)"', text)
        if mod is not None and mod.group(1).strip().lower() != "solid":
            return "FEBio", None
        types = {m.group(1).strip().lower() for m in re.finditer(
            r'<(?:material|elastic|solid)\b[^>]*\btype\s*=\s*"([^"]+)"', text)}
        return "FEBio", ("finite_strain" if types and types <= set(_FEBIO_SVK) and "isotropic elastic" in types
                         else None)
    kinem = {m.group(1).lower() for m in re.finditer(r'\bKINEM\s*:?\s*"?(linear|nonlinear)\b', text)}
    if not kinem:
        return None, None
    if kinem == {"linear"}:
        return "4C", "small_strain"
    mats = set(re.findall(r"\b(MAT_Struct_\w+|MAT_ElastHyper\w*|ELAST_\w+)", text))
    return "4C", ("finite_strain" if kinem == {"nonlinear"} and mats and mats <= set(_FOURC_SVK) else None)


def code_model(side_dir, work=None) -> dict:
    """{"kinematics", "code", "decks"} THE KINEMATICS THE SIDE'S CODE SOLVED, as its own decks state it (_deck_model):
    the decks in the side's folder and below it (not in a folder below it that holds another side's config.json), and
    where it holds none, the FEBio decks its own level logs name as read (result_audit._decks_the_levels_ran); {} where
    no deck states one, or where its decks state different ones."""
    from tools import result_audit as RA
    d = Path(side_dir)
    decks = []
    for g in ("*.feb", "*.dat", "*.yaml"):
        for q in sorted(d.rglob(g)):
            try:
                parts = q.relative_to(d).parts[:-1]
                if (q.is_file() and not (RA._SCRATCH & set(parts))
                        and not any((d.joinpath(*parts[:i + 1]) / "config.json").is_file() for i in range(len(parts)))):
                    decks.append(q)
            except (ValueError, OSError):
                continue
    if not decks and work is not None:
        try:
            ran = RA._decks_the_levels_ran(Path(work), RA._side_homes(Path(work)))
            decks = [q for home, rows in ran.items() if Path(home).resolve() == d.resolve() for q, _l in rows]
        except Exception:                                    # noqa: BLE001
            decks = []
    got = {}
    for q in decks:
        try:
            st = q.stat()
        except OSError:
            continue
        code, kin = _deck_model(str(q.resolve()), st.st_size, st.st_mtime_ns)
        if code is not None:
            got[q] = (code, kin)
    stated = {kin for _c, kin in got.values()}
    if len(stated) != 1 or None in stated:
        return {}
    kin = stated.pop()
    names = []
    for q in got:
        try:
            names.append(str(q.relative_to(d)))
        except ValueError:
            names.append(q.name)
    return {"kinematics": kin, "code": next(iter(got.values()))[0], "decks": names}


def side_kinematics(side: Side) -> tuple:
    """(kinematics, note): THE MODEL A DISPLACEMENT IS JUDGED BY (decision D6, one reading for the weak form and the
    traction): the one its code's own input states (side.model, code_model), else config.json's "kinematics" as
    declared (absent: small strain). `note` says where the two differ, else ''."""
    said = side.cfg.get("kinematics")
    stated = (side.model or {}).get("kinematics")
    if not stated:
        return said, ""
    if (said or "small_strain") == stated:
        return stated, ""
    words = {"finite_strain": "finite strain (St. Venant-Kirchhoff)", "small_strain": "small strain"}
    decks = side.model.get("decks") or []
    return stated, (f"judged at {words[stated]}, the model its code solved as its own input states it ("
                    + ("FEBio's solid elements solve at finite strain" if side.model.get("code") == "FEBio" else
                       f"{side.model.get('code')}'s KINEM")
                    + f": {', '.join(decks[:3])}{f' and {len(decks) - 3} more' if len(decks) > 3 else ''}); its "
                    + "config.json declares " + (f"\"kinematics\": {json.dumps(said)}" if said not in (None, "") else
                                                 "no \"kinematics\" (small strain)"))


def _orders(side: Side, fld: str, role: str = "field") -> float | None:
    """The formal order of a field's error (`role` "trace"/"field") or of its flux ("flux") under mesh refinement,
    from the discretisation the side DECLARES (vv_standards.formal_order_of): the element config.json names
    ("element": an id such as Q2_quad, TH_tri, MORLEY_tri, SIPG_P2_tri, HEX8_EAS_slab) or the Lagrange degree its
    files declare, a pressure-like field of a mixed pair at its own order, and for a transient side the time
    integrator it declares ("time_scheme", with "dt_over_h": the time step refined with the mesh), p = min(space,
    time). None when the declaration does not say (_orders_why says why). No order a caller states is read: the one
    route that took one (single_result, which no caller used) bypassed the element and cells checks and is removed
    (batch 10Q item 5, 12 Nov 2026)."""
    from tools.vv_standards import formal_order_of
    k = side.elem.get("degree")
    pressure = _is_pressure(side, fld)          # by the declared equation's unknowns, not by the field's name
    if pressure and side.elem.get("pressure_degree"):
        k = side.elem["pressure_degree"]
    el = side.cfg.get("element") if isinstance(side.cfg.get("element"), str) else None
    dt_h = side.cfg.get("dt_over_h")
    p, _how = formal_order_of(el, None if el else k, "flux" if role == "flux" else ("pressure" if pressure else
                                                                                       "field"),
                              time_scheme=side.cfg.get("time_scheme"), transient=_transient(side),
                              dt_with_h=dt_h not in (None, "", 0, False), regularity=side.cfg.get("regularity"))
    return p


def declared_order_why(folder, fld: str = "u", beside: bool = False) -> tuple:
    """(p, '') or (None, why): THE FORMAL ORDER the declaration in `folder` gives a field, read as every check reads a
    side (batch 10M, the main session's follow-up 3: one reader): read_sides on that folder (its config.json through
    read_config, compared with its problem file; its dumps and their cells), the contradiction rule over the levels its
    dumps hold (undetermined_why: a problem file config.json does not state unchanged, an element that is not its
    cells', print digits its files contradict, ...), then _orders, the one definition. (None, why) where the side's
    problem or declaration is not determined, so that no caller judges at a relaxed order, or where it declares
    none.
    `beside`: THE ORDER OF THE DECLARED ELEMENT BESIDE AN UNDETERMINED DECLARATION, for the convergence check of the
    files of point values, which reads only those files and their weights (result_audit.convergence_findings): the
    element's order is withheld only where the element itself is contradicted (element_contradictions); then (p, why)
    with the reason the side is not determined, to be said beside the check."""
    d = Path(folder)
    try:
        side = read_sides(d.parent, [d], since=None)[0]
    except Exception as exc:                                 # noqa: BLE001
        return None, f"its folder {d.name} could not be read ({type(exc).__name__})"
    why = undetermined_why(side, sorted(side.dumps))
    if why and not beside:
        return None, why
    if why:
        el = element_contradictions(side, sorted(side.dumps))
        if el:
            return None, "its declaration is contradicted: " + "; ".join(el)
    p = _orders(side, fld)
    return (p, why) if p is not None else (None, _orders_why(side, fld))


def declared_order(folder, fld: str = "u") -> float | None:
    """The formal order the declaration in `folder` gives a field (declared_order_why, the one reader); None where it is
    not determined or not declared."""
    return declared_order_why(folder, fld)[0]


def _orders_why(side: Side, fld: str, role: str = "field") -> str:
    """WHY THE SIDE'S DECLARATION GIVES A FIELD NO FORMAL ORDER (`role` as _orders: "field"/"trace", "flux"), from the
    same inputs _orders reads (vv_standards.formal_order_of's reason): the key that is missing or not in the table --
    the element or degree, the time scheme or dt_over_h of a transient side, the regularity -- so that every check that
    cannot judge a rate names the key that is actually missing (batch 10Q item 10, 12 Nov 2026: the boundary and
    interface checks named "element" or "degree" beside a declared element)."""
    from tools.vv_standards import formal_order_of
    k = side.elem.get("degree")
    pressure = _is_pressure(side, fld)
    if pressure and side.elem.get("pressure_degree"):
        k = side.elem["pressure_degree"]
    el = side.cfg.get("element") if isinstance(side.cfg.get("element"), str) else None
    p, how = formal_order_of(el, None if el else k, "flux" if role == "flux" else ("pressure" if pressure else "field"),
                             time_scheme=side.cfg.get("time_scheme"), transient=_transient(side),
                             dt_with_h=side.cfg.get("dt_over_h") not in (None, "", 0, False),
                             regularity=side.cfg.get("regularity"))
    if p is None and not el and k is None:
        return side.elem.get("why") or how
    return how


def _files_digits(side: Side, level=None):
    """The print digits of the side's files, by the one reader (declared_print_digits: the declared print_digits, else
    full precision; until 12 Nov 2026 the digits its files print, where it declared none). `level` is kept for the
    callers; the datum is the side's."""
    return declared_print_digits(side.cfg)


def level_cells(side: Side, level) -> tuple:
    """(cells, degree) the side's level declares (core.declared_cells: its cells file, or the cells its result file
    carries); CellsUndeclared with the reason when it declares none."""
    from core.declared_cells import CellsUndeclared
    got = side.cells.get(level) if level is not None else None
    if not got:
        raise CellsUndeclared(side.cells_why.get(level) or f"level {level} declares no cells")
    return got


def level_points(side: Side, level, X: np.ndarray) -> np.ndarray:
    """The coordinates a level's declared cells index: its dump's nodes X, or, for a degree-0 level (one value per
    cell, core.declared_cells.P0_SAYS), the vertices its cells file states."""
    return side.vertices[level] if level in side.vertices else X


def _mass_of(side: Side, level, X: np.ndarray):
    """The consistent mass matrix of a level's DECLARED cells over its nodes X (interface_stats.mass_matrix): the
    matrix of the exact L2 norm of a field on them (degree 0: diag of the cells' measures, one row per cell);
    CellsUndeclared when the level declares none. Kept per level for the same nodes (the solve check, the field's
    domain norm, the convergence check's printing floor and the pressure's gauge read the same matrix; callers do not
    change it)."""
    from tools.interface_stats import mass_matrix
    X = np.asarray(X, float)
    memo = side.__dict__.setdefault("_mass_memo", {})
    hit = memo.get(level)
    if hit is not None and hit[0].shape == X.shape and np.array_equal(hit[0], X):
        return hit[1]
    cells, degree = level_cells(side, level)
    M = mass_matrix(level_points(side, level, X), cells, degree)
    memo[level] = (X.copy(), M)
    return M


def ladder_type_why(side: Side, levels) -> str | None:
    """None when every cell of every level of the ladder is of one element type (dimension, nodes per cell, degree),
    else why not: a ladder uses one element type on every level -- the mesh size (|domain| / N)^(1/m) counts cells,
    so a ladder that mixes element types, on a level or between levels, changes what one cell is, and its ratios are
    no refinement ratios."""
    kinds = {}
    for k in levels:
        got = side.cells.get(k)
        if not got:
            continue
        cells, degree = got
        kinds[k] = (int(degree), tuple(sorted({len(c) for c in cells})))
    if len(set(kinds.values())) <= 1 and all(len(nn) <= 1 for _deg, nn in kinds.values()):
        return None
    return ("its levels do not declare one element type (" + "; ".join(
        f"level {k}: {'/'.join(str(n) for n in nn)}-node cells of degree {deg}" for k, (deg, nn) in sorted(kinds.items()))
        + "): a ladder uses one element type on every level, since the mesh size counts cells")


def _flux_density(side: Side, level, X: np.ndarray, U: np.ndarray, fld: str):
    """The flux density A(grad u_h) at the (k+2)-point Gauss points of the level's declared cells, from the field U
    (n, m) by its own elements' shape functions, with the coefficient the side declares at each point (the one reader,
    coefficients_at: per region where it states regions), and the points' weights: (values (q, d) for a scalar's
    K grad u, (q, d*d) for a stress, the first Piola-Kirchhoff stress where the side declares finite strain
    (conormal_flux.stress); weights (q,)). None when the side states no coefficient for the field."""
    from core.declared_cells import Elements
    cells, degree = level_cells(side, level)
    if degree == 0:
        return None                          # a degree-0 field has no gradient inside its cells
    d = X.shape[1]
    P, W, _V, G = Elements(X, cells, degree).quadrature(U, grad=True)      # G (q, m, d)
    spec = coefficients_at(side, fld, P)
    if spec is None:
        return None
    if U.shape[1] == 1 and "k" in spec:
        return np.einsum("sij,sj->si", np.asarray(spec["k"], float), G[:, 0, :]), W
    if U.shape[1] == d and "lam" in spec and "mu" in spec:
        sig = CF.stress(G, spec)                     # sigma (no thermal term), or P at finite strain
        return sig.reshape(len(sig), -1), W
    return None


def domain_norms(side: Side, level: int, fld: str) -> tuple:
    """(||u_h||, ||A grad u_h||) of a field over the side's domain at a level, in the weighted discrete L2 norm
    (interface_stats.norm): the field at its nodes with the nodal weights of its declared cells, the flux density at
    the cells' Gauss points with their weights. The scales the relative zero floor of every statistic of this field
    is taken against (interface_stats.REL_FLOOR); None where the level declares no cells (the floor then holds only
    an exact zero) or, for the flux, the side states no coefficient for the field."""
    key = (level, fld)
    memo = side.__dict__.setdefault("_norms", {})
    if key in memo:
        return memo[key]
    from tools.interface_stats import norm
    head, rows = side.dumps[level]
    cols = CF.fields_of(head).get(fld)
    if cols is None:
        memo[key] = (None, None)
        return memo[key]
    X = _coords(head, rows)
    U = rows[:, cols].reshape(len(rows), -1)
    try:
        un = norm(U, mass=_mass_of(side, level, X))
    except Exception:                                        # noqa: BLE001
        un = None
    qn = None
    try:
        fd = _flux_density(side, level, X, U, fld)
        if fd is not None:
            qn = norm(fd[0], fd[1])
    except Exception:                                        # noqa: BLE001
        qn = None
    memo[key] = (un, qn)
    return memo[key]


def _subject(side: str, fld: str) -> str:
    return f"side {side}, field {fld}"


def _ratio_inputs(side: Side, fld: str, X: np.ndarray, vals, level) -> tuple:
    """(f, s, how) or (None, None, why): THE INPUTS OF THE SOLVE CHECK'S NORM RATIOS r_p = s ||u||_p / ||f||_p
    (core.consistency.solve; Christian's comment 5: the ratio of the norms of solution and source, times a prefactor
    for the coefficients of these terms in the PDE), for EVERY declared equation, with its operator's own scaling and
    no exclusion by an equation's name: f the source the field's declared equation states, at the nodes X (the body
    force for a velocity or a displacement and for the pressure of a mixed problem), and s the scale of the operator
    that maps the field to it, s = c / L^m: c the smallest coefficient of the operator's principal part over the nodes
    (per region where the side states regions: one reader, declared_data and pde_consistency.datum_at), m its order
    and L the declared domain's extent (_extent):
      scalar                  c the smallest eigenvalue of k, m = 2;
      nonlinear diffusion     c the smallest a(u) at the computed field u_h (the operator at u_h), m = 2;
      biharmonic              c = D, m = 4;
      elasticity, near-incompressible, Stokes, Navier-Stokes      c = mu (the viscosity), m = 2;
      the pressure of a mixed problem                              c = 1, m = 1 (it enters as grad p);
      one step of a theta scheme (a transient scalar)              the step operator M / dt + theta K: s = rho_c / dt
                              + theta c / L^2, dt the level's own step (its step files), f the step's data
                              theta f(t_N) + (1 - theta) f(t_N - dt);
      the quasi-static viscoelastic step                           mu (g0 + g1 t1 (1 - exp(-dt / t1)) / dt) / L^2,
                              the coefficient of u^N in the effective displacement the integrator forms, f at t_N;
    any other transient field: its operator at t_end, f at t_end. (None, None, why) where the side states no source
    for the field or no coefficient, a datum cannot be evaluated, or the declared operator is not fully stated (a
    particle side; other_terms)."""
    from tools.pde_consistency import datum_at, stated
    d = X.shape[1]
    op = side.op or {}
    if op.get("dsmc"):
        return None, None, "a particle side has no continuum equation whose source the field could be measured by"
    if side.cfg.get("other_terms"):
        return None, None, ("its problem file states terms its keys cannot state (other_terms), so its operator's "
                            "scale is not declared")
    ncomp = 1 if np.ndim(vals) == 1 else int(np.shape(vals)[1])
    kind, why = _declared_kind(side, fld, ncomp, d)
    if kind is None:
        return None, None, why
    L = _extent(side)
    if not L:
        return None, None, "its declared domain has no extent"
    dd = declared_data(side, d)
    cfg = side.cfg
    transient = _transient(side)
    try:
        t_end = float(cfg["t_end"]) if transient and cfg.get("t_end") not in (None, "") else None
        t0 = float(cfg.get("t0") or 0.0)
    except (TypeError, ValueError):
        return None, None, "its declared time interval (t0, t_end) is not a number"
    if transient and t_end is None:
        return None, None, "its problem is transient and states no t_end, the time its field is at"

    def dt_of_level():
        """(dt, N) of the level's own time step: (t_end - t0) / N, N its last step file (field_level<k>_step<n>.csv
        newer than the side's cutoff, as the weak form reads them); (None, None) without them."""
        from tools import result_audit as RA
        cut = RA._cutoff_for(side.dir, None)
        steps = ({n_: q for n_, q in _step_files(side, level).items() if cut is None or q.stat().st_mtime >= cut}
                 if level is not None else {})
        n = max(steps) if steps else None
        return ((t_end - t0) / n, n) if (n and t_end is not None) else (None, None)

    def force(t):
        names = [f"source_u{c}" for c in "xyz"[:d]]
        if not all(stated(dd, nm) for nm in names):
            return None
        return np.column_stack([np.asarray(datum_at(dd, nm, X, t=t), float) for nm in names])
    try:
        if kind in ("scalar", "nonlinear_diffusion", "biharmonic"):
            src = "source_T" if (fld == _temperature_of(side) and stated(dd, "source_T")) else "source_expr"
            if not stated(dd, src):
                return None, None, "its config.json states no source for the field"
            if kind == "biharmonic":
                if not stated(dd, "D"):
                    return None, None, "its config.json states no D"
                c = float(np.min(np.asarray(datum_at(dd, "D", X), float)))
                return np.asarray(datum_at(dd, src, X), float), c / L ** 4, f"min D / L^4 (L = {L:g})"
            if kind == "nonlinear_diffusion":
                if not stated(dd, "a_u"):
                    return None, None, "its config.json states no a(u)"
                c = float(np.min(np.asarray(datum_at(dd, "a_u", X, u=np.asarray(vals, float).reshape(len(X))),
                                            float)))
                return (np.asarray(datum_at(dd, src, X), float), c / L ** 2,
                        f"min a(u_h) / L^2 at the computed field (L = {L:g})")
            if not stated(dd, "k"):
                return None, None, "its config.json states no coefficient k"
            t = t_end if transient else None
            K = datum_at(dd, "k", X, t=t, kind="tensor")
            c = float(np.min(np.linalg.eigvalsh(0.5 * (K + np.transpose(K, (0, 2, 1))))))
            if not transient:
                return np.asarray(datum_at(dd, src, X), float), c / L ** 2, f"min eig(k) / L^2 (L = {L:g})"
            sch = str(cfg.get("time_scheme") or "").strip().lower()
            th = cfg.get("theta")
            theta = float(th) if th not in (None, "") else _THETA.get(sch)
            dt, n = dt_of_level()
            if theta is None or dt is None:
                return None, None, ("its problem is transient and the step operator M / dt + theta K needs the "
                                    "declared integrator (time_scheme or theta) and the level's time step (its step "
                                    "files field_level<k>_step<n>.csv)")
            rho = (float(np.min(np.asarray(datum_at(dd, "rhoc", X, t=t_end), float)))
                   if stated(dd, "rhoc") else 1.0)
            f = (theta * np.asarray(datum_at(dd, src, X, t=t_end), float)
                 + (1.0 - theta) * np.asarray(datum_at(dd, src, X, t=t_end - dt), float))
            return f, rho / dt + theta * c / L ** 2, (f"the step operator: min rho_c / dt + theta min eig(k) / L^2 "
                                                      f"(dt = {dt:g}, its {n} steps; theta = {theta:g}; L = {L:g})")
        f = force(t_end)
        if f is None:
            return None, None, "its config.json states no body force (source_ux, source_uy[, source_uz])"
        if kind == "pressure_momentum":
            return f, 1.0 / L, f"1 / L, the pressure entering as its gradient (L = {L:g})"
        if kind in ("stokes", "navier_stokes"):
            # a flow's viscosity under its one name (12.8.24; a fallback to "mu" or "nu" here could not be reached,
            # _canonical_data reading neither for a flow, and is removed: batch 10Q item 12)
            if not stated(dd, "viscosity"):
                return None, None, "its config.json states no viscosity"
            c = float(np.min(np.asarray(datum_at(dd, "viscosity", X), float)))
            return f, c / L ** 2, f"min viscosity / L^2 (L = {L:g})"
        if not stated(dd, "mu"):
            return None, None, "its config.json states no elastic material (lam and mu, or E and nu)"
        mu = float(np.min(np.asarray(datum_at(dd, "mu", X), float)))
        if kind == "viscoelastic":
            dt, n = dt_of_level()
            try:
                g0, g1, t1 = float(cfg["g0"]), float(cfg["g1"]), float(cfg["t1"])
            except (KeyError, TypeError, ValueError):
                return None, None, "its viscoelastic relaxation (g0, g1, t1) is not stated in config.json"
            if dt is None:
                return None, None, ("its quasi-static viscoelastic step needs the level's time step (its step files "
                                    "field_level<k>_step<n>.csv)")
            g = g0 + g1 * t1 * (1.0 - math.exp(-dt / t1)) / dt
            return f, mu * g / L ** 2, (f"the step operator: min mu (g0 + g1 t1 (1 - exp(-dt / t1)) / dt) / L^2 "
                                        f"(dt = {dt:g}, its {n} steps; L = {L:g})")
        return f, mu / L ** 2, f"min mu / L^2 (L = {L:g})" + (f", at t_end = {t_end:g}" if transient else "")
    except (ValueError, TypeError, NameError, SyntaxError, ZeroDivisionError, KeyError) as exc:
        return None, None, f"its declared data cannot be evaluated at the nodes ({type(exc).__name__}: {str(exc)[:80]})"


def _is_zero_datum(v) -> bool:
    """A declared datum is identically zero: a number 0, a list of zeros, or an expression that simplifies to 0
    (sympy; exact, no sampling). An expression whose interval enclosure at a stated point excludes 0 is not zero
    without the simplification (core.nonzero_certificate.is_zero: the same answer; sympy's simplification has a random
    cost, measured from 4 s to beyond 10 minutes on DL1's source, 7 Nov 2026)."""
    if v is None or isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return float(v) == 0.0
    if isinstance(v, (list, tuple)):
        return all(_is_zero_datum(c) for c in v)
    try:
        from core.nonzero_certificate import is_zero
        from core.safe_expr import to_sympy                  # read, never run (security rule 2)
        return is_zero(to_sympy(str(v).replace("^", "**")))
    except Exception:                                        # noqa: BLE001
        return False


def declared_data_zero(side: Side, levels: list[int]) -> bool:
    """Every datum the side declares for each of its fields is identically zero (_is_zero_datum: exact): the sources
    its declared equation names (per region where it states regions), its Dirichlet data on every held piece of its
    outer boundary (held_boundary), and, for a time-dependent problem, its initial data. False wherever a datum is not
    stated or not zero, or the side states terms the keys cannot state (other_terms). The interface data of a
    multi-code result are the transmission conditions, homogeneous by declaration; the result's data are zero when
    every side's are (result)."""
    if not levels or not side.dumps or not side.cfg or side.cfg.get("other_terms") or (side.op or {}).get("dsmc"):
        return False
    head, rows = side.dumps[levels[-1]]
    d = _coords(head, rows).shape[1]
    dd = declared_data(side, d)
    every = [dd] + list(dd["regions"])
    gamma = []
    if not side.alone:
        gamma, _w = _gamma_pieces(side)
        if gamma is None:
            return False
    for fld, cols in CF.fields_of(head).items():
        kind, _why = _declared_kind(side, fld, len(cols), d)
        if kind is None:
            return False
        if kind in ("scalar", "nonlinear_diffusion", "biharmonic"):
            names = ["source_T" if (fld == _temperature_of(side) and any(x.get("source_T") is not None for x in every))
                     else "source_expr"]
        elif kind == "pressure_momentum":
            names = []                                        # the momentum's body force is the velocity's datum
        else:
            names = [f"source_u{c}" for c in "xyz"[:d]]
        for nm in names:
            if dd.get(nm) is None and (not dd["regions"] or any(r.get(nm) is None for r in dd["regions"])):
                return False                                  # a part of the domain whose source is not stated
            if not all(_is_zero_datum(x.get(nm)) for x in every if x.get(nm) is not None):
                return False
        if kind != "pressure_momentum":
            held, _nat, unstated, _how, why, _notes, _on = held_boundary(side, fld, len(cols), d, gamma)
            if held is None or unstated:
                return False
            raw, _key = _per_face_declaration(side, fld, len(cols))
            uni = side.cfg.get(outer_key(side, fld, len(cols)))
            X = _coords(head, rows)
            for pc in held:
                v = raw.get(pc["name"]) if raw is not None else uni
                if v is None:                                 # data held by a function of the point (pc["g"])
                    try:
                        if np.any(np.asarray(pc["g"](X), float)):
                            return False
                    except Exception:                         # noqa: BLE001
                        return False
                elif not _is_zero_datum(v):
                    return False
        if _transient(side):
            ini = side.cfg.get("initial")
            v = ini.get(fld) if isinstance(ini, dict) else None
            if not _is_zero_datum(v):
                return False
    return True


def _solve(side: Side, subject: str, vals, interior, fld: str | None = None, X=None,
           data_zero: bool = False, level: int | None = None) -> C.Check:
    """core.consistency.solve on a side's field, with the norm ratios of its declared equation reported
    (_ratio_inputs: every equation, its operator's own scaling); NOT_APPLICABLE where every declared datum of the
    result is zero (`data_zero`); a side whose interior the solve did not reach carries the remedy in its own code's
    words (numbers["remedy"], said beside the check wherever it is served)."""
    src, scale, says = None, None, ""
    if fld is not None and X is not None and vals is not None:
        X = np.asarray(X, float)
        F, scale, says = _ratio_inputs(side, fld, X, vals, level)
        if F is not None:
            src = np.asarray(F, float).tolist()
    wts = None
    if src is not None and X is not None:
        try:
            wts = _mass_of(side, level, np.asarray(X, float))           # the exact L2 norms of field and source
        except Exception:                                    # noqa: BLE001
            wts = None
    c = C.solve(subject, True, vals, interior=interior, source=src, scale=scale, scale_says=says,
                data_zero=data_zero, weights=wts)
    if "ratios" not in c.numbers and src is None and says:
        c.numbers["ratios_why"] = says              # why no norm ratio is reported for this field
    if c.status == C.FAIL and "interior" in c.numbers:
        try:
            from tools import result_audit as RA
            c.numbers["remedy"] = RA.unsolved_interior_remedy(side.dir)
        except Exception:                                    # noqa: BLE001
            pass
    return c


def _straight_bounded(side: Side, d: int) -> bool:
    """The side's declared domain is bounded by straight pieces (a box, regions, a polygon or a polyhedron without
    arcs): cells_read_why's premise that every cell of degree 2 is straight-sided holds there."""
    dom, _dwhy = _domain_of(side, d)
    return not (dom is None or dom[0] in ("disk", "mesh")
                or (dom[0] == "polygon" and any(len(e) == 4 for loop in dom[1] for e in loop)))


# the cells whose nodes are compared at once (a bound on the memory of the comparison, not a rule)
_ORDER_CHUNK = 4096


def cells_in_vtk_order(side: Side, X, cells, degree) -> tuple:
    """(cells, '') as declared, or (the cells with the non-corner nodes of some put in VTK order, what was read so):
    THE ONE RULE THAT READS A CELL OF DEGREE 2 WHATEVER THE ORDER ITS WRITER LISTED ITS NON-CORNER NODES IN, WHERE THAT
    ORDER IS UNAMBIGUOUS. In a straight-bounded domain (_straight_bounded, the premise of cells_read_why) every cell of
    degree 2 is straight-sided, so each of its non-corner nodes lies where the corners' (multi)linear map puts one of
    VTK's reference nodes of the cell (interface_stats.REFERENCE_NODES). Where every non-corner node of a cell lies at
    exactly one of those places within the side's coordinate identity (per coordinate, cells_read_why's test), and no
    two at one, each node is read in its place: a code's own local order (dolfinx lists a triangle's mid-edge nodes
    opposite its vertices 0, 1, 2, VTK along its edges 01, 12, 20) is read as VTK's. The corners are read as listed. A
    cell whose nodes do not all fit so is left as declared, and cells_read_why names its node. Measured until then: a
    right P2 field written with dolfinx's node order had every check that reads through its cells NOT CHECKED, and the
    run gave its result up; a wrong field written so was judged by none of them."""
    from collections import Counter
    from tools import interface_stats as IS
    if not degree or int(degree) != 2:
        return cells, ""
    X = np.asarray(X, float)
    d = X.shape[1]
    if not _straight_bounded(side, d):
        return cells, ""
    tol = _side_tol(side)
    out = None
    moved: Counter = Counter()
    kinds: Counter = Counter()
    by_len: dict = {}
    for ci, c in enumerate(cells):
        by_len.setdefault(len(c), []).append(ci)
    for n, idx in sorted(by_len.items()):
        try:
            key = IS.cell_type(d, n, degree)
        except ValueError:
            continue
        if key not in IS.REFERENCE_NODES:
            continue
        ref = np.asarray(IS.REFERENCE_NODES[key], float)
        nc = d + 1 if key in IS._SIMPLEX else 2 ** d
        if n <= nc:
            continue
        if key in IS._SIMPLEX:
            N = np.column_stack([1.0 - ref.sum(axis=1), ref])
        else:
            lin = np.asarray(IS.REFERENCE_NODES[(d, nc)], float)
            N = np.prod(np.where(lin[None, :, :] > 0.5, ref[:, None, :], 1.0 - ref[:, None, :]), axis=2)
        for s0 in range(0, len(idx), _ORDER_CHUNK):
            part = idx[s0:s0 + _ORDER_CHUNK]
            conn = np.asarray([cells[i] for i in part], int)                     # (C, n)
            want = np.einsum("rk,ckd->crd", N, X[conn[:, :nc]])[:, nc:, :]      # where VTK's non-corner nodes lie
            got = X[conn[:, nc:]]                                                # where the cell's own lie
            hit = np.max(np.abs(got[:, :, None, :] - want[:, None, :, :]), axis=3) <= tol     # (C, node, place)
            m = n - nc
            fits = (hit.sum(axis=2) == 1).all(axis=1) & (hit.sum(axis=1) == 1).all(axis=1)
            listed = hit[:, np.arange(m), np.arange(m)].all(axis=1)
            for t in np.flatnonzero(fits & ~listed):
                place = hit[t].argmax(axis=1)                                    # node j sits at VTK's place[j]
                if out is None:
                    out = [list(c) for c in cells]
                row = list(conn[t, :nc]) + [0] * m
                for j, r in enumerate(place):
                    row[nc + int(r)] = int(conn[t, nc + j])
                out[part[t]] = row
                moved[tuple(int(nc + r) for r in place)] += 1
                kinds[n] += 1
    if out is None:
        return cells, ""
    m_ = sum(moved.values())
    orders = "; ".join(f"{k} of them each where VTK's nodes {list(p)} belong" for p, k in moved.most_common(3))
    what = " and ".join(f"{IS.cell_type(d, n_, degree)[1]}-node cells" for n_ in sorted(kinds))
    return out, (f"{m_} of its {len(cells)} {what} list their non-corner nodes in another order than VTK's ({orders}"
                 f"{'; and more orders' if len(moved) > 3 else ''}): each sits where one of VTK's nodes of its "
                 f"straight-sided cell belongs, and no two at one, so every check read them there")


def cells_read_why(side: Side, X, cells, degree) -> str:
    """'' where a level's declared cells can be read through, else why not (E3, development round 2, 17 Nov 2026: a
    precondition of every check that reads a field through its cells; it judges degree-2 cells only). THE NODES OF A
    STRAIGHT-SIDED CELL OF DEGREE 2 -- A PREMISE OF THE READING, NOT A CONSEQUENCE: where the declared domain is
    bounded by straight pieces (a box, regions, a polygon or a polyhedron without arcs), the reading takes every cell
    to be straight-sided, so that each of its non-corner nodes lies where the corners' linear (multilinear) map puts
    its reference coordinates (interface_stats.REFERENCE_NODES, VTK order). A straight boundary does not make every
    cell straight (an isoparametric mesh of a box may carry curved cells and converge at the optimal order): such a
    mesh is not read, NOT CHECKED with the node named, never a FAIL.
    THE TOLERANCE, DERIVED (the mathematical review of batch 12, section 3): per coordinate the side's coordinate
    identity tol -- the node's own printing contributes at most tol / 2 and the corners' printing, through a convex
    combination, at most tol / 2 -- so each coordinate of the departure is compared with tol (until then the Euclidean
    distance, which can reach sqrt(d) tol). A node elsewhere is named, with the order of its nodes that would fit where
    one does (a code's own node order, not VTK's). Measured until then: a P2 field written with its code's own node
    order made the boundary check fail on a right field and the hand-in check could not run ("the cells do not cover
    the domain: they measure 1.25781 of its 1.09375"). WHETHER THE CELLS COVER THE DECLARED DOMAIN is no precondition
    of reading through them: it relates the cells to the declaration, not the cells' own reading, and a side that
    declares a domain larger than its mesh (a notch, an L-shaped side stating its box) is told so with the measure by
    the equation check (pde_consistency._covered, the derived tolerance), while every other check reads its cells, as
    before E3 (until 17 Nov 2026 the coverage was tested here too, and the suite's notched and bent sides, whose
    declared box is larger than their meshes, lost their interface checks and their measured coverage message)."""
    import numpy as np
    from tools import interface_stats as IS
    if not degree:
        return ""
    X = np.asarray(X, float)
    d = X.shape[1]
    dom, _dwhy = _domain_of(side, d)
    curved = (dom is None or dom[0] in ("disk", "mesh")                       # an arc of a polygon is (a, b, centre, angle)
              or (dom[0] == "polygon" and any(len(e) == 4 for loop in dom[1] for e in loop)))
    tol = _side_tol(side)
    if not curved and int(degree) == 2:
        for ci, c in enumerate(cells):
            key = IS.cell_type(d, len(c), degree)
            ref = np.asarray(IS.REFERENCE_NODES[key], float)
            nc = d + 1 if key in IS._SIMPLEX else 2 ** d
            corners = X[list(c[:nc])]
            if key in IS._SIMPLEX:
                N = np.column_stack([1.0 - ref.sum(axis=1), ref])
            else:
                lin = np.asarray(IS.REFERENCE_NODES[(d, nc)], float)
                N = np.prod(np.where(lin[None, :, :] > 0.5, ref[:, None, :], 1.0 - ref[:, None, :]), axis=2)
            want = N @ corners                                     # where each node of a straight-sided cell lies
            dev = np.max(np.abs(X[list(c)] - want), axis=1)        # per coordinate, each within tol
            bad = [j for j in range(nc, len(c)) if dev[j] > tol]
            if not bad:
                continue
            j = bad[0]
            fit = []
            for jj in range(nc, len(c)):
                hit = [r for r in range(nc, len(c)) if np.linalg.norm(X[c[jj]] - want[r]) <= tol]
                fit.append(hit[0] if len(hit) == 1 else None)
            perm = (f"; its non-corner nodes do sit where VTK's nodes {[f for f in fit]} of the cell belong, in that "
                    f"order: the cell lists them in another order than VTK's (write each cell's nodes in VTK order: "
                    f"corners first, then the mid-edge nodes edge by edge as VTK numbers the edges)"
                    if all(f is not None for f in fit) and len(set(fit)) == len(fit) else "")
            return (f"node {j} of its cell {ci} (row {c[j]} of the dump, at ({', '.join(f'{v:.6g}' for v in X[c[j]])})) "
                    f"is not where a straight-sided cell of degree {degree} puts it, ({', '.join(f'{v:.6g}' for v in want[j])}), "
                    f"the corners' map at its reference coordinates {tuple(float(v) for v in ref[j])} (VTK order; the "
                    f"reading takes the cells of a straight-bounded domain to be straight-sided, and a curved cell is "
                    f"not read)" + perm)
    # CELLS THAT FOLD OR OVERLAP ARE NO MESH (E5, development round 3, 18 Nov 2026), a precondition of every check that
    # reads through them, as E3's node test is. A FOLDED CELL: per cell, the Jacobians of its corners' (multi)linear map
    # at its corners carry one sign; one whose corners carry both turns over itself (a simplex has one Jacobian, and a
    # mesh listed with clockwise and counter-clockwise cells, as supplied meshes are, folds nothing). THE CELLS' MEASURE
    # ABOVE THE DECLARED DOMAIN'S, beyond the derived tolerance of the equation check's coverage (pde_consistency.
    # _MEASURE_TOL with the arcs' slack, 785e4ec5): cells that tile a domain measure it, and more covers part of it
    # twice or reaches outside it. A measure BELOW the domain's (a notch, a side stating its box) stays the equation
    # check's question (009c1d26). Measured until then: a dump whose rows were not in the order its cells index them
    # (47 of 77 cells folded; the cells measuring 3.31 of the domain's 1.20) was read by the convergence and hand-in
    # checks, which failed with causes that did not include the cells, and a right solve was given up over it.
    folded = _folded_cells(X, cells, degree, tol)
    said = []
    if folded:
        ci = folded[0]
        nc = 2 ** d
        said.append(f"{len(folded)} of its {len(cells)} cells are folded: the Jacobians of cell {ci}'s corners' map "
                    f"(rows {list(cells[ci][:nc])} of the dump) carry both signs at its corners, so its corners do not go "
                    f"around it in one sense and the cell covers part of the plane twice (VTK order lists a cell's "
                    f"corners around it; a dump whose rows are not the nodes its cells index folds them too)")
    over = _cells_measure_above(side, X, cells, degree, dom, d)
    if over:
        said.append(over)
    if said:
        return "; and ".join(said) + ": cells that fold or overlap are no mesh, and no check reads a field through them"
    return ""


def _cofactors(J):
    """The cofactor matrices of a stack of 2 x 2 or 3 x 3 matrices (..., d, d): det(J) = sum_k J_ik C_ik for each i."""
    import numpy as np
    C = np.empty_like(J)
    if J.shape[-1] == 2:
        C[..., 0, 0], C[..., 0, 1] = J[..., 1, 1], -J[..., 1, 0]
        C[..., 1, 0], C[..., 1, 1] = -J[..., 0, 1], J[..., 0, 0]
        return C
    for i in range(3):
        C[..., i, :] = np.cross(J[..., (i + 1) % 3, :], J[..., (i + 2) % 3, :])
    return C


def _folded_cells(X, cells, degree, tol) -> list:
    """The indices of the quadrilateral and hexahedral cells whose corners' (multi)linear map has Jacobians of both
    signs at its corners (E5: a folded cell). A corner's sign counts where its Jacobian exceeds what the coordinate
    identity `tol` (per coordinate) can move it by, to first order: |delta det J| <= tol sum_dm |C_dm| sum_a
    |d_m phi_a| (J_dm = sum_a X_a,d d_m phi_a, C its cofactors); a corner within that is of no sign. Simplices (one
    Jacobian each) and degree 0 are not read here."""
    import numpy as np
    from tools import interface_stats as IS
    if not degree:
        return []
    X = np.asarray(X, float)
    d = X.shape[1]
    if d not in (2, 3):
        return []
    nc = 2 ** d
    items = [(ci, [int(i) for i in c[:nc]]) for ci, c in enumerate(cells)
             if len(c) >= nc and IS.cell_type(d, len(c), degree) not in IS._SIMPLEX]
    if not items:
        return []
    lin = (d, nc)
    ref = np.asarray(IS.REFERENCE_NODES[lin], float)
    _phi, dphi = IS.shape(lin, ref)                                  # at the corners: (q = nc, n = nc, d)
    conn = np.asarray([c for _ci, c in items], int)
    J = np.einsum("cnd,qnm->cqdm", X[conn], dphi)                    # (c, q, d, d)
    det = np.linalg.det(J)
    bound = float(tol) * np.einsum("cqdm,qm->cq", np.abs(_cofactors(J)), np.sum(np.abs(dphi), axis=1))
    both = (det > bound).any(axis=1) & (det < -bound).any(axis=1)
    return [items[k][0] for k in np.flatnonzero(both)]


def _cells_measure_above(side: Side, X, cells, degree, dom, d: int) -> str:
    """'' unless the cells measure more than the declared domain (E5): their measure by their own Gauss rule (the
    measure the equation check's coverage reads, core.declared_cells.Elements.quadrature) above the domain's beyond the
    derived tolerance pde_consistency._MEASURE_TOL (with each arc's slack); a disk's by its area. No declared domain
    (a mesh's own boundary) is no measure to exceed."""
    import math
    from core.declared_cells import Elements
    from tools import pde_consistency as PC
    if dom is None or dom[0] == "mesh":
        return ""
    try:
        tot = float(Elements(X, cells, degree, _digits_declared(side)).quadrature()[1].sum())
        if dom[0] == "disk":
            M = math.pi * float(dom[2]) ** 2
            above = tot > M * (1.0 + PC._MEASURE_TOL(d, dom))
        else:
            M = PC._domain_measure(dom)
            above = M is not None and tot - M > PC._MEASURE_TOL(d, dom) * M + PC._BO.arc_slack(dom)
    except (ValueError, IndexError, KeyError, ArithmeticError, np.linalg.LinAlgError):
        return ""
    if not above:
        return ""
    return (f"the cells measure {tot:.6g}, more than the declared domain's {M:.6g} beyond what the coordinate identity "
            f"allows (cells that tile a domain measure it: these overlap or reach outside it)")


def read_sides(work: Path, side_dirs, since=None, readings: dict | None = None) -> list[Side]:
    """The sides of a coupled result with their current dumps (newer than each side's cutoff). `readings`: {a side's
    folder (resolved): digits}, the side read with `digits` as its print digits, one reading of a declaration its files
    contradict (digits_readings, sides_read_at): its config.json's print_digits taken as that number wherever its files
    are read, and its files held to it by no rule (Side.reading)."""
    from tools import result_audit as RA
    from core.declared_cells import CellsUndeclared, read_cells
    work = Path(work)
    ops = {}
    try:
        for _nm, e in RA._side_operators(work).items():
            ops[str(Path(e["dir"]).resolve())] = e
    except Exception:                                        # noqa: BLE001
        pass
    sides = []
    side_dirs = list(side_dirs)
    for d in side_dirs:
        d = Path(d)
        s = Side(name=d.name, dir=d, op=ops.get(str(d.resolve())))
        s.read_as = (work, tuple(side_dirs), since)
        try:
            raw = json.loads((d / "config.json").read_text() or "{}")
        except Exception:                                    # noqa: BLE001
            raw = {}
        rd = (readings or {}).get(str(d.resolve()))
        if rd is not None:
            # ONE READING OF ITS PRINT DIGITS (digits_readings): the declared digits leave config.json as it is
            s.reading = int(rd)
            if declared_print_digits(raw) != int(rd):
                raw = dict(raw if isinstance(raw, dict) else {}, print_digits=int(rd))
        # the problem's keys and the declarations, against the problem supplied at the session's start or the side's
        # problem files on its folder chain up to `work` (declared_problem_why); one folder named: a result of one side
        read_config(s, raw, work=work, alone=len(side_dirs) == 1, peers=side_dirs)
        if s.op is None and s.cfg:
            # a side folder _side_operators does not list (deeper, or a single-code result's own folder): its problem
            # file read by the same reader
            try:
                s.op = RA.operator_of(s.cfg, d)
            except Exception:                                # noqa: BLE001
                pass
        s.elem = _declared_element(d, s.cfg)
        try:
            # THE MODEL ITS CODE SOLVED, where the code's own input states it (code_model; decision D6)
            s.model = code_model(d, work)
        except Exception:                                    # noqa: BLE001
            s.model = {}
        cut = RA._cutoff_for(d, since)
        lf = RA.level_folders(d)
        found = ([(k, RA.level_dump(d, k)) for k in sorted(lf)] if lf else
                 [(int(m.group(1)), p) for p in sorted(d.glob("field_level*.csv"))
                  for m in [re.fullmatch(r"field_level(\d+)\.csv", p.name)] if m])
        unread: dict = {}                                    # why a dump on disk is not read -> the dumps
        for lvl, p in found:
            if p is None:
                continue
            try:
                if cut is not None and p.stat().st_mtime < cut:
                    continue
                head, rows = CF.read_csv(p)
                read = {"x", "y"} <= set(head) and len(rows) >= 4
            except Exception:                                # noqa: BLE001
                read = False
            if not read:
                s.unread[lvl] = CF.unread_why(p, least=4)
                unread.setdefault(s.unread[lvl], []).append(p.name)
                continue
            s.dumps[lvl] = (head, rows)
            try:
                # A DUMP AT THE DEFORMED (CURRENT) COORDINATES is read as written and judged by no check
                # (current_reading, current_coordinates_why)
                cur = current_reading(s, head, rows, work)
            except Exception:                                # noqa: BLE001
                cur = None
            if cur is not None:
                s.current[lvl] = cur
            X = _coords(head, rows)
            try:
                # A ONE-LAYER SLAB OF A DECLARED 2-D PROBLEM is read as the field of its bottom face (slab_reading, A1):
                # every check reads that field, its opposite face kept for the slab check
                slab = slab_reading(s, p, head, rows)
                if slab is not None and slab.get("why"):
                    raise CellsUndeclared(slab["why"])
                if slab is not None:
                    s.dumps[lvl] = (slab["head"], slab["rows"])
                    s.cells[lvl] = (slab["cells"], slab["degree"])
                    s.slab[lvl] = {k_: slab[k_] for k_ in ("top", "top_why", "middle", "dropped", "from", "nodes",
                                                           "n")}
                    X = _coords(*s.dumps[lvl])
                else:
                    s.cells[lvl] = read_cells(p, len(rows), X.shape[1], p0=True)
                    # A CELL OF DEGREE 2 IS READ WHATEVER THE ORDER ITS WRITER LISTED ITS NON-CORNER NODES IN, where
                    # that order is unambiguous (cells_in_vtk_order), and what was read so is said (cells_read)
                    _cv, _how = cells_in_vtk_order(s, X, *s.cells[lvl])
                    if _how:
                        s.cells[lvl] = (_cv, s.cells[lvl][1])
                        s.cells_read[lvl] = _how
                why_cells = cells_read_why(s, X, *s.cells[lvl]) if s.cells[lvl][1] else ""
                if why_cells:
                    # THE CELLS ARE CHECKED BEFORE ANYTHING IS READ THROUGH THEM (cells_read_why, E3)
                    raise CellsUndeclared(why_cells)
                if s.cells[lvl][1] == 0:
                    # A DEGREE-0 LEVEL: its cells index the vertices its cells file states, and row i of the dump is
                    # cell i's value; the point the row names must lie in that cell (the rows are in the order of the
                    # cells), else the level is not read
                    from core.declared_cells import Elements, read_vertices
                    V = read_vertices(p, X.shape[1])
                    at, _r = Elements(V, s.cells[lvl][0], 0).locate(X)
                    if np.any(at != np.arange(len(X))):
                        raise CellsUndeclared(f"row {int(np.argmax(at != np.arange(len(X))))} of {p.name} names a "
                                              f"point outside its cell: a degree-0 dump lists one row per cell, each "
                                              f"a point of that cell and its value, in the order of the cells file")
                    s.vertices[lvl] = V
                s.h[lvl], hwhy = level_mesh_size(s, level_points(s, lvl, X), *s.cells[lvl])
                if hwhy:
                    s.h_why[lvl] = hwhy
            except (CellsUndeclared, ValueError) as exc:
                s.cells.pop(lvl, None)
                s.cells_read.pop(lvl, None)
                s.vertices.pop(lvl, None)
                s.slab.pop(lvl, None)
                s.cells_why[lvl] = str(exc)
                s.h[lvl] = None
        s.notes += [f"{', '.join(names)} could not be read" + (f": {why}" if why else "") for why, names in unread.items()]
        if s.vertices and s.elem.get("degree") is None and not isinstance(s.cfg.get("element"), str):
            s.elem = {"degree": 0, "how": "its cells files declare degree 0"}
        sides.append(s)
    # ONE PROBLEM, ONE SIDE (batch 10Q item 19): two sides that claim one problem (side_claim) are each not determined,
    # the folders named: a field judged against another side's problem is judged against neither
    by_claim: dict = {}
    for s in sides:
        if s.claim:
            by_claim.setdefault(s.claim, []).append(s)
    for claim, same in by_claim.items():
        if len(same) > 1:
            said = (f"its problem is not determined: the side folders {', '.join(x.dir.name for x in same)} all claim "
                    f"problem_{claim}.json ({_CLAIM_RULE}), and one problem is one side's")
            for x in same:
                x.problem_why = said + ("; " + x.problem_why[len("its problem is not determined: "):]
                                        if x.problem_why else "")
    return sides


# ── per side: solve, convergence, weak form, boundary ────────────────────────────────────────────────────

def _field_values(head, rows, cols):
    return rows[:, cols] if len(cols) > 1 else rows[:, cols[0]]


def _xy(head, rows):
    return rows[:, [head.index("x"), head.index("y")]]


def _coords(head, rows):
    """A dump's node coordinates: x and y, and z where the dump carries one that varies (a 3-D side). The readers
    that pair nodes across levels, tell the interior and measure the mesh use these; the boundary and interface
    readers are written in two dimensions and say so for a 3-D side."""
    cols = [head.index("x"), head.index("y")]
    if "z" in head and float(np.ptp(rows[:, head.index("z")])) > 0.0:
        cols.append(head.index("z"))
    return rows[:, cols]


# ── a level's field between its nodes: its own element's interpolation ─────────────────────────────────────────

def level_interpolant(side: Side, level: int, cols: list[int]):
    """(f, how): the field of a level read between its nodes by its OWN elements: the shape functions of the cell
    of its declared cells (level_cells) that contains each point (core.declared_cells.Elements). f(P) -> (m, c), NaN
    outside its cells. CellsUndeclared when the level declares no cells."""
    from core.declared_cells import Elements
    head, rows = side.dumps[level]
    X = _coords(head, rows)
    U = rows[:, cols].reshape(len(rows), -1)
    cells, degree = level_cells(side, level)
    E = Elements(level_points(side, level, X), cells, degree, _digits_declared(side, level))
    return (lambda P: E.evaluate(U, P)), ("its own cells' shape functions" if degree else
                                           "its own cells (degree 0: a point takes its cell's value)")


def _convergence_quantity(side: Side, levels: list[int], fld: str, located: bool = False):
    """THE LEVELS' OWN FIELDS AT THE (k+2)-POINT GAUSS POINTS OF THE FINEST CELLS (7 Nov 2026; the grader's quadrature
    on quadrilaterals and hexahedra, not on triangles): the finest level read at its own Gauss points by its own cells,
    every coarser level read there by its
    own cell that holds the point (core.declared_cells.on_finest_gauss_points), with the points' weights; over the
    finest cells every level covers (a curved boundary's finest cells may lie outside a coarser polygon). One rule for
    continuous and discontinuous elements: a Gauss point lies inside one cell of every level, so no node with several
    values is paired with anything (until 7 Nov 2026 every level was read at the finest level's nodes, where a
    discontinuous field such as DU2's SIPG has several values, paired arbitrarily: DU2's correct field read the order
    2.34 and 2.46 against its formal 3). On nested meshes the weighted sum is the exact squared L2 norm of every level
    change; on non-nested meshes it is not exact and is over a subdomain (declared_cells.on_finest_gauss_points says
    why, with the measured bias). Degree-0 levels alike (one value per cell, constant on
    it). Returns ((values per level, the points' weights), note); (None, why) when a level declares no cells it needs
    or no cell is covered by every level. `located`: also, last, {"levels": each level's (points, cells, degree,
    values), "where": each level's (cell, reference point) of every point kept, "W": their weights, "P": the points}
    (None with a why), the inputs of the change's printing floor (_printing_floors)."""
    from core.declared_cells import on_finest_gauss_points
    two = []
    for k in levels:
        head, rows = side.dumps[k]
        cols = CF.fields_of(head).get(fld)
        if cols is None:
            return (None, f"level {k} has no column for field {fld}") + ((None,) if located else ())
        try:
            cells, degree = level_cells(side, k)
        except ValueError as exc:
            return (None, f"level {k}: {exc}") + ((None,) if located else ())
        X = _coords(head, rows)
        two.append((level_points(side, k, X), cells, degree, rows[:, cols].reshape(len(rows), -1)))
    try:
        got = on_finest_gauss_points(two, _digits_declared(side), located=located)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return (None, f"the levels cannot be read at the finest cells' Gauss points: {exc}") + \
            ((None,) if located else ())
    P, W, per, keep = got[:4]
    if not keep.any():
        return (None, "no cell of the finest level lies inside every level's mesh") + ((None,) if located else ())
    ncell = len(level_cells(side, levels[-1])[0])
    part = "" if keep.all() else ", over the finest cells every level covers"
    out = (([a[keep].tolist() for a in per], W[keep]),
           f"the (k+2)-point Gauss points of the finest level's {ncell} cells (every level read by its own cells{part})")
    if located:
        out = out + ({"levels": two, "where": [(c[keep], R[keep]) for c, R in got[4]], "W": W[keep], "P": P[keep]},)
    return out


def _printing_floors(side: Side, levels: list[int], fld: str, at: dict | None) -> list | None:
    """[f_1, .., f_(L-1)]: THE FLOOR OF EACH LEVEL CHANGE OF THE CONVERGENCE CHECK, what the files' printing alone can
    put into the change d_l = ||phi_(l+1) - phi_l|| at the finest level's Gauss points (_convergence_quantity with
    `located`: `at`; the norm sqrt(sum W |.|^2 / sum W)): f_l = F_l + F_(l+1) (batch 10K item 2, decision 12.8.18: u_d
    (||phi_l|| + ||phi_(l+1)||), each term made a bound), with ONE RULE FOR EVERY FLOOR (follow-up 1 of 9 Nov 2026: as
    the interface and boundary floors, the printing of the values and of the node coordinates):
      THE VALUES. A level's file prints each nodal value U_a to its digits, and a point's value is the sum over its
      cell's n nodes: it carries at most e_l sum_a |phi_a| |U_a| of itself, e_l = u_d + gamma_n (_eps_of, the one
      printing precision of every floor: u_d = 0.5 x 10^(1 - digits), the printing's half unit, and gamma_n the
      rounding of the sum; Higham 2002, eq. 3.5), at the point where the level reads it (declared_cells.Elements.
      absolute_at);
      THE COORDINATES. The points are placed by the finest level's printed nodes, and each coarser level j reads a point
      through its own printed nodes, so its reading is its field at a point moved by at most, along axis c,
      e_L sum_a |phi_a^L| |X_a,c^L| + e_j sum_a |phi_a^j| |X_a,c^j| (the two printed maps' displacements): its value
      there moves by at most sum_c |d phi_j / d x_c| times that, to first order (the gradient read by its own cell);
      the finest level is read at its own cells' Gauss points, where its printed nodes move nothing.
    F_l = ||e_l sum_a |phi_a| |U_a| ||_W + ||sum_c |d phi_l / d x_c| (displacement_c)||_W. A field read in a gauge
    (pressure_gauge) has its written values printed: its floor is theirs (the gauge's subtraction of a mean adds
    nothing). None where `at` is None (then no floor is passed: the rule without floors)."""
    from core.declared_cells import Elements
    from tools.interface_stats import norm
    if not at:
        return None
    W = np.asarray(at["W"], float)
    digits = _digits_declared(side)
    parts = []
    for k, (X, cells, degree, U), (cell, R) in zip(levels, at["levels"], at["where"]):
        E = Elements(X, cells, degree, digits)
        e = _eps_of(_dump_file(side, k), max(len(c) for c in cells) if degree else 0, side,
                    basis=_basis_of(cells, X.shape[1], degree))
        Ua, Xa, G = E.absolute_at(U, cell, R)
        if not (np.all(np.isfinite(Ua)) and np.all(np.isfinite(Xa)) and np.all(np.isfinite(G))):
            return None
        parts.append((e, Ua, Xa, G))
    eL, _UaL, XaL, _GL = parts[-1]
    F = []
    for j, (e, Ua, Xa, G) in enumerate(parts):
        val = e * norm(Ua, W)
        if j == len(parts) - 1:
            F.append(val)
            continue
        shift = eL * XaL + e * Xa                                    # (q, d): the reading's displacement per axis
        F.append(val + norm(np.einsum("qcd,qd->qc", np.abs(G), shift), W))
    return [a + b for a, b in zip(F, F[1:])]


def point_values_floors(files, levels, w, folder) -> list | None:
    """[f_1, .., f_(L-1)]: THE PRINTING FLOOR OF EACH LEVEL CHANGE OF FIELD VALUES A RESULT HANDS IN AT POINTS (its
    per-level files of the task's points, result_audit.convergence_findings; 11 Nov 2026, one rule for every floor): a
    value printed at a point carries at most e_l |v| of itself, e_l = _eps_of(file of level l, 0) (the printing's half
    unit of the digits the side's config.json declares, else of those the file prints, and the reading's rounding), so
    the change between levels l and l + 1 at the points carries at most f_l = e_l ||v_l||_w + e_(l+1) ||v_(l+1)||_w in
    the norm the change is measured in (the declared weights w). The values were evaluated at the points before they
    were printed, so no coordinate of a point moves them. `files` one per level, coarse to fine; `levels` the values
    per level (rows at the points); `folder` the side's folder (its config.json). None where the files and the levels
    do not pair."""
    from tools.interface_stats import norm
    files = list(files or [])
    if len(files) != len(levels) or len(levels) < 2:
        return None
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text() or "{}")
    except Exception:                                        # noqa: BLE001
        cfg = {}
    side = Side(name=Path(folder).name, dir=Path(folder), cfg=cfg if isinstance(cfg, dict) else {})
    try:
        F = [_eps_of(Path(f), 0, side) * norm(np.asarray(v, float), np.asarray(w, float))
             for f, v in zip(files, levels)]
    except (ValueError, TypeError):
        return None                                  # values or weights that do not form a norm: no floor is passed
    return [a + b for a, b in zip(F, F[1:])]


def _inside(head, rows) -> np.ndarray:
    """The nodes strictly inside the bounding box of a level's nodes (its interior for a box-shaped domain)."""
    xy = _coords(head, rows)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    tol = _coord_tol(None, float(np.max(hi - lo) or 1.0), xy)
    return np.all((xy > lo + tol) & (xy < hi - tol), axis=1)


def _unread_keys(side: Side, work: Path) -> list[str]:
    try:
        from tools.result_audit import unread_config_key_findings
        return [str(f.get("finding", "")) for f in unread_config_key_findings(work, dirs=[side.dir])]
    except Exception:                                        # noqa: BLE001
        return []


def _domain_of(side: Side, d: int):
    """The field's domain as the weak form's test functions see it: ("disk", centre, R) where config.json states a
    centre and a radius; ("regions", boxes) where it states regions (a union of boxes, each with its own
    coefficient); ("polygon" | "polyhedron", ...) where it states a boundary; else ("box", its box); else ("mesh",),
    the boundary of its coarsest level's own cells, where its files give cells. None, with the reason, otherwise."""
    cfg = side.cfg
    try:
        if cfg.get("radius") is not None and cfg.get("center") is not None:
            c = [float(v) for v in cfg["center"]][:2]
            return ("disk", tuple(c), float(cfg["radius"])), ""
        if isinstance(cfg.get("regions"), list) and cfg["regions"]:
            boxes = []
            for r in cfg["regions"]:
                b = [(float(r["x0"]), float(r["x1"])), (float(r["y0"]), float(r["y1"]))]
                if d == 3:
                    b.append((float(r["z0"]), float(r["z1"])))
                boxes.append(tuple(b))
            return ("regions", tuple(boxes)), ""
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"its config.json states a disk or regions it cannot read ({type(exc).__name__})"
    # any polygon / polyhedron (tools.boundary_omega); A CURVED BOUNDARY IS STATED WITH ITS ARCS: the boundary of a
    # mesh is a polygon, which the finer levels' nodes on a curve leave (check_equation then says so)
    if cfg.get("boundary") is not None:
        from tools.boundary_omega import domain_of_boundary
        dom, why = domain_of_boundary(cfg["boundary"], d, digits=_digits_declared(side))
        return dom, ("" if dom else f"its config.json boundary cannot be read: {why}")
    box = _box_of(side, d)
    if box is None:
        if any(side.cells.values()):                          # the boundary of its coarsest level's own cells
            return ("mesh",), ""
        if d == 3 and declared_dimension(side) == 2:
            return None, _SLAB_UNREAD
        return None, ("its config.json states no domain (x0, x1, y0, y1[, z0, z1]; or center and radius; or regions; "
                      "or boundary)")
    return ("box", tuple(tuple(b) for b in box)), ""


# A 2-D DOMAIN STATED BESIDE A 3-D FIELD READ WITHOUT ITS CELLS (_domain_of, outer_pieces): said as it is, with both
# readings it leaves open (config.json alone does not tell a plane problem's slab from a 3-D problem whose z extent is
# not stated). Measured until then: a plane problem's one-layer slab whose cells file was 1-based was told "its
# config.json states no domain (x0, x1, y0, y1, z0, z1 ...)" beside a config.json that stated x0, x1, y0, y1, and z0, z1
# were added to it
_SLAB_UNREAD = ("its config.json states the 2-D domain x0, x1, y0, y1 and its field is three-dimensional: a 2-D problem "
                "is read from a 3-D dump only as a one-layer slab, through its cells, and its cells are not read (the "
                "cells' own reason is said with the checks that read them); a three-dimensional problem states its "
                "domain with z0, z1 as well")


_EQUATIONS = ("scalar", "nonlinear_diffusion", "elasticity", "thermoelastic", "near_incompressible", "stokes",
              "navier_stokes", "biharmonic", "viscoelastic")


# THE UNKNOWNS OF A TWO-FIELD EQUATION (follow-up 3 of 9 Nov 2026 for the pressure; the temperature on 11 Nov 2026):
# the Stokes, Navier-Stokes and near-incompressible equations have two unknowns, a d-component field (the velocity, the
# displacement) and a scalar, the pressure; the thermoelastic equations a displacement and a scalar, the temperature. A
# side's scalar field is that scalar unknown by its DECLARED EQUATION, whatever its column is called; until then the
# field's name decided (p, pres, pressure: result_audit._PRESSURE_FIELD; "T"), so an unknown under another name was
# refused and a scalar named p was given the pressure's order under any equation. Where the side's dump carries more
# than one scalar field, which one is the equation's is not declared, and none is read as it (_scalar_unknown).
_MIXED = ("stokes", "navier_stokes", "near_incompressible")


def _field_header(side: Side) -> list:
    """The column names of the side's fields: its newest dump's header, else the newest field_level<k>.csv in its
    folder (a side read without its dumps, declared_order); [] without either."""
    if side.dumps:
        return list(side.dumps[max(side.dumps)][0])
    try:
        files = sorted(side.dir.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime)
        if files:
            with open(files[-1], newline="") as fh:
                return [c.strip() for c in fh.readline().split(",")]
    except OSError:
        pass
    return []


def _is_pressure(side: Side, fld: str) -> bool:
    """The field is the pressure of a mixed problem: the scalar unknown of the side's declared mixed equation
    (_declared_kind "pressure_momentum")."""
    cols = CF.fields_of(_field_header(side)).get(fld)
    return cols is not None and len(cols) == 1 and _declared_kind(side, fld, 1, 2)[0] == "pressure_momentum"


def _scalar_unknown(side: Side, eq: str, what: str) -> tuple:
    """(the field, None) or (None, why): THE SCALAR UNKNOWN OF A SIDE'S DECLARED TWO-FIELD EQUATION `eq` (`what`: the
    pressure, the temperature), its one scalar field; (None, why) where its dump carries none or several."""
    scalars = [f for f, c in CF.fields_of(_field_header(side)).items() if len(c) == 1]
    if len(scalars) == 1:
        return scalars[0], None
    return None, (f"its config.json declares the {eq} equation, whose one scalar unknown is {what}, and its dump "
                  f"carries {len(scalars)} scalar fields" + (f" ({', '.join(scalars)}): which one is {what} is not "
                                                            f"declared" if scalars else ""))


def _temperature_of(side: Side) -> str | None:
    """The temperature field of a thermoelastic side (its declared equation's scalar unknown, _scalar_unknown): config.json
    "equation": "thermoelastic", or, where it declares no equation, its keys stating a thermal load (beta), as
    _declared_kind reads them; None for another equation, or where its dump does not tell it."""
    from tools.pde_consistency import stated
    eq = str(side.cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not eq:
        try:
            eq = "thermoelastic" if stated(declared_data(side), "beta") else ""
        except Exception:                                    # noqa: BLE001
            eq = ""
    return _scalar_unknown(side, "thermoelastic", "the temperature")[0] if eq == "thermoelastic" else None


def _declared_kind(side: Side, fld: str, ncomp: int, d: int) -> tuple:
    """(equation kind, why not) of a field from its side's declaration: config.json "equation", else what its keys
    state (a scalar field the scalar equation, a vector the momentum equation of elasticity, thermoelasticity where
    a thermal load beta is stated). The scalar field of a mixed equation (_MIXED) is its pressure, read by the
    momentum equation with the pressure ("pressure_momentum"); where the side's dump carries more than one scalar
    field, which one is the pressure is not declared, and none is read as it."""
    cfg = side.cfg
    eq = str(cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if eq and eq not in _EQUATIONS:
        return None, f"its config.json states the equation {eq!r}, not one of {', '.join(_EQUATIONS)}"
    if eq in _MIXED + ("thermoelastic",) and ncomp == 1:
        unknown, why = _scalar_unknown(side, eq, "the temperature" if eq == "thermoelastic" else "the pressure")
        if unknown != fld and _field_header(side):
            return None, why or f"field {fld} is not the {eq} equation's scalar unknown"
        return ("scalar" if eq == "thermoelastic" else "pressure_momentum"), ""
    if eq in ("stokes", "navier_stokes", "near_incompressible", "elasticity", "thermoelastic", "viscoelastic"):
        if ncomp != d:
            return None, f"field {fld} has {ncomp} component(s); the {eq} equation is one for a {d}-component field"
        return ("elasticity" if eq == "thermoelastic" else eq), ""
    if eq in ("nonlinear_diffusion", "biharmonic", "scalar"):
        return (eq if ncomp == 1 else None), ("" if ncomp == 1 else f"the {eq} equation is a scalar one")
    if ncomp == 1:
        return "scalar", ""
    if ncomp == d:
        return "elasticity", ""
    return None, f"field {fld} has {ncomp} components in {d} dimensions"


def _step_files(side: Side, level: int) -> dict:
    """{n: path} of a transient side's time steps at a level: field_level<k>_step<n>.csv, n = 0..N."""
    out = {}
    for p in side.dir.glob(f"field_level{level}_step*.csv"):
        m = re.fullmatch(rf"field_level{level}_step(\d+)\.csv", p.name)
        if m:
            out[int(m.group(1))] = p
    return out


_THETA = {"crank_nicolson": 0.5, "crank-nicolson": 0.5, "cn": 0.5, "theta_half": 0.5, "backward_euler": 1.0,
          "implicit_euler": 1.0, "bdf1": 1.0, "forward_euler": 0.0, "explicit_euler": 0.0}


def _is_expression(text: str) -> bool:
    """True when `text` parses as one expression (sympy) -- a coefficient varying in space."""
    try:
        from core.safe_expr import to_sympy                  # read, never run (security rule 2)
        to_sympy(str(text).replace("^", "**"))
        return True
    except Exception:                                        # noqa: BLE001
        return False


def _k_described(k) -> str:
    """How a config.json states a k the equation cannot take: a list, an object, a text."""
    if isinstance(k, list):
        if k and all(isinstance(r, (list, tuple)) for r in k):
            return f"a {len(k)}x{len(k[0])} matrix"
        return f"a list of {len(k)} values"
    if isinstance(k, dict):
        return "an object with keys " + ", ".join(str(q) for q in list(k)[:4]) + (" ..." if len(k) > 4 else "")
    return f"the text {str(k)[:40]!r}"


_DATA_KEYS = ("k", "reaction", "b", "rhoc", "a_u", "D", "lam", "mu", "beta", "viscosity", "g0", "g1", "t1",
              "source_expr", "source_T", "source_ux", "source_uy", "source_uz")
_BOX_KEYS = ("x0", "x1", "y0", "y1", "z0", "z1")


def _lame_of(E, nu) -> tuple:
    """(lam, mu) of Young's modulus E and Poisson's ratio nu (plane strain: the three-dimensional constants)."""
    E, nu = float(E), float(nu)
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


# THE PRECISION OF A STATED NUMBER (batch 10Q items 21 and 24, 13 Nov 2026; Christian Cyron's confirmation, C4): every
# number config.json or a problem file states is a double at full precision. JSON writers print the shortest form that
# reads back as the same double (json.dumps; PROBLEM_FILE_v1, section 1: an instance's rational is written as the
# double nearest to it), so "0.3" states the double 0.3, not one digit: the stated rational to within its rounding,
# u = 2^-53 of itself (Higham 2002, eq. 2.4). Written digits set a precision only for the handed-in CSV files, which
# print in a fixed format (declared_print_digits, _eps_of). Until item 24 each literal was read at half a unit in its
# last written digit, so nu written "0.3" pinned lam only to about 38 % and 1.2 lam passed.
_UNIT_ROUNDOFF = 2.0 ** -(sys.float_info.mant_dig)


def _gamma(n: int) -> float:
    """gamma_n = n u / (1 - n u): the relative rounding bound of n floating-point operations (Higham 2002, Lemma 3.1)."""
    return n * _UNIT_ROUNDOFF / (1.0 - n * _UNIT_ROUNDOFF)


def _forms_agree_carried(stated: float, computed: float, carried: float, ops: int) -> bool:
    """TWO STATEMENTS OF ONE NUMBER AGREE, THE ONE RULE IN ABSOLUTE FORM, continuous through zero:
    |stated - computed| <= (u + gamma_(2 ops)) |computed| + u carried: the stated value's own rounding u, the rounding of
    the conversion evaluated twice, once by whoever wrote the statement and once here (gamma_n), and `carried`, the
    first-order bound in units of u of the rounding of the numbers the conversion reads carried through it,
    sum_x |df/dx| b_x (b_x the bound of the number x in units of u: |x| for a number stated, more for one converted;
    Higham 2002, sec. 1.6). Where the conversion's value is not zero, carried is kappa |computed| with kappa = sum_x
    |x df/dx / f| b_x / |x| its relative condition number (_forms_agree); where it is zero, that form's room is zero
    while the numbers the conversion reads still carry their rounding through it (limit 39 of 26 Nov 2026: a nu that a
    deck computes as E / (2 mu) - 1, at a problem's lam = 0, lies one or two units of roundoff from 0, and the relative
    form named it in 157 of 2000 decks)."""
    return abs(stated - computed) <= (_UNIT_ROUNDOFF + _gamma(2 * ops)) * abs(computed) + _UNIT_ROUNDOFF * carried


def _forms_agree(stated: float, computed: float, kappa: float, ops: int) -> bool:
    """Two statements of one number agree (batch 10Q items 21 and 24): |stated - computed| <= ((1 + kappa) u +
    gamma_(2 ops)) |computed|: the stated value's own rounding u, the rounding u of the other form's numbers carried
    through the conversion by its relative condition numbers (kappa = sum_x |x df/dx / f|: the first-order bound,
    Higham 2002, sec. 1.6), and the rounding of the conversion evaluated twice, once by whoever wrote the statement and
    once here (gamma_n). A derived bound, no number of its own; until item 21 REL_FLOOR, which called two consistent
    full-precision statements of a nearly incompressible material contradictory (at nu = 0.4995 the conversion to lam
    is conditioned about 1000, ten times REL_FLOOR over u). The relative form of _forms_agree_carried, the one rule,
    for a caller that holds the relative condition number (carried = kappa |computed|)."""
    return _forms_agree_carried(stated, computed, kappa * abs(computed), ops)


# THE DECK CHECKS' CONVERSION RULE, THIS MODULE'S OWN COPY: the 4C and the FEBio deck checks each hold it
# (tools.fourc_deck_lint, tools.febio_deck_lint, one text), and tests/test_the_two_deck_checks_hold_one_zero.py holds the
# three copies equal. A module every type reads imports no code's deck check: a change of the 4C or the FEBio check
# then reaches that code's types alone (the reopening rule).
_CONVERSIONS = {"E": ("mu*(3*lam + 2*mu)/(lam + mu)", "2*mu*(1 + nu)", "lam*(1 + nu)*(1 - 2*nu)/nu"),
                "nu": ("lam/(2*(lam + mu))", "E/(2*mu) - 1", "2*lam/(E + lam + sqrt(E**2 + 2*E*lam + 9*lam**2))"),
                "lam": ("E*nu/((1 + nu)*(1 - 2*nu))",), "mu": ("E/(2*(1 + nu))",)}


@functools.lru_cache(maxsize=None)
def _conversion(text: str) -> tuple:
    """(the constants a conversion's text reads, the magnitudes |df/dx| of its derivatives in them as one function of
    (lam, mu, E, nu), the count of its operators): the derivative of the text and the operators of the text."""
    import ast
    import sympy as sp
    names = ("lam", "mu", "E", "nu")
    sym = {n: sp.Symbol(n) for n in names}
    from core.safe_expr import sympy_function, to_sympy    # read and evaluated, never run (security rule 2)
    f = to_sympy(text, locals=sym)
    read = tuple(n for n in names if sym[n] in f.free_symbols)
    slope = sympy_function([sym[n] for n in names], [sp.Abs(sp.diff(f, sym[n])) for n in read], "math", cse=False)
    return read, slope, sum(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(ast.parse(text, mode="eval")))


def _conversions_of(law: dict, stated: dict) -> dict:
    """{"E": [(carried, n), ...], "nu": [...]}: what core.catalogue_inputs._forms_agree_carried takes for each conversion
    of a law's E and nu (THE ZERO (3)), in absolute form, continuous through zero: n, its count of operations, and
    carried, the rounding of the numbers it reads carried through it to first order in units of u, sum_x |df/dx| b_x,
    b_x the bound of the number x in units of u: |x| for a number the problem states, |x| + carried + gamma_2n / u |x|
    (_forms_agree_carried's own bound) for a converted one. Where the conversion's value is not zero, carried is its
    relative condition number times each number's relative bound times |f|, the relative form's room; where it is zero,
    that room was zero (limit 39). `stated`: the problem's lam and mu, or its E and nu, whose lam and mu are then
    conversions too. A conversion whose derivative is not finite at these constants is left out; {} where one from the
    stated numbers is."""
    from core import catalogue_inputs as CI
    names = ("lam", "mu", "E", "nu")
    at, bound = dict(stated), {x: abs(float(v)) for x, v in stated.items()}

    def of(text):
        """(carried, n) of one conversion at the constants held so far, or None"""
        read, slope, n = _conversion(text)
        try:
            a = sum(s_ * bound[x] for x, s_ in zip(read, slope(*(at.get(x, math.nan) for x in names))))
        except ArithmeticError:
            return None
        return (a, n) if math.isfinite(a) else None

    def convert(c, text):
        """of(text) for the constant c, whose value and bound are held for the conversions that read it"""
        an = of(text)
        if an is not None:
            at[c] = float(_py_eval(text, at)[0])
            bound[c] = abs(at[c]) + an[0] + CI._gamma(2 * an[1]) / CI._UNIT_ROUNDOFF * abs(at[c])
        return an
    try:
        if not all(convert(c, _CONVERSIONS[c][0]) for c in ("lam", "mu") if c not in stated):
            return {}
        out = {c: [convert(c, law[c][0])] for c in ("E", "nu")}       # from lam and mu
    except ArithmeticError:
        return {}
    if None in out["E"] + out["nu"]:
        return {}
    for c in ("E", "nu"):                                             # from the other constant with mu, and with lam
        out[c] += [kn for kn in map(of, law[c][1:]) if kn is not None]
    return out


def _departs(got, lo, hi, mu_got, want, conversions) -> bool:
    """THE ZERO (3)'s verdict on a material's constant: the deck's `got` (its printing room lo <= 0 <= hi; mu_got, the
    bound of what this check computed of it) against the problem's `want`: True where no value the deck's number stands
    for agrees with it, by core.catalogue_inputs._forms_agree_carried, under any of the constant's conversions
    [(carried, n)]."""
    from core import catalogue_inputs as CI
    if not conversions or not all(math.isfinite(x) for x in (got, lo, hi, mu_got, want)):
        return False
    near = min(max(want, got + lo - mu_got), got + hi + mu_got)       # the value it stands for nearest the problem's
    return not any(CI._forms_agree_carried(near, want, carried, n) for carried, n in conversions)


def _py_eval(text: str, env: dict):
    """(the value of a conversion's text as Python evaluates it, nan): the conversion rule reads only the value (a
    converted number's bound it carries through the conversion's derivative, _conversions_of); the deck checks' own
    _py_eval carries a bound too, and the two values are one double (tests/test_the_two_deck_checks_hold_one_zero.py).
    The texts are _CONVERSIONS'."""
    from core.safe_expr import evaluate                      # read and evaluated, never run (security rule 2)
    return evaluate(str(text).replace("^", "**"), {"sqrt": math.sqrt, **dict(env)}), math.nan


def _inverse_forms_agree(dct: dict) -> bool:
    """E and nu agree with lam and mu, both stated (batch 10Q item 24), AS THE DECK CHECKS JUDGE A DECK'S E AND NU
    AGAINST A PROBLEM'S LAM AND MU, the one rule (this module's copy of it, above, held equal to the deck checks'): each
    of E and nu within the absolute form's bound (_forms_agree_carried) under any of its three
    conversions, from lam and mu and from the other constant with mu or with lam, each carrying the bounds of the numbers
    it reads (_conversions_of), the value compared the one the first conversion gives (_departs). Neither form is the
    source: a writer who had lam and mu and converted them leaves its rounding in E and nu, where the forward
    conversion multiplies it by its condition number (measured: such consistent pairs drew the forward comparison's
    finding in 22 of 489 draws with lam / mu between 100 and 1000). Until 28 Nov 2026 the conversion from lam and mu
    alone, in the relative form: where lam = 0 its room for nu was 0, and a nu that a writer computed as E / (2 mu) - 1
    from an E it had converted lies one or two units of roundoff from 0 (the math referee: a config.json stating lam =
    0 and mu with E and nu converted from them was called two forms that disagree in 160 of 2000)."""
    try:
        lam, mu, E, nu = (float(dct[k]) for k in ("lam", "mu", "E", "nu"))
        env = {"lam": lam, "mu": mu}
        forms = _conversions_of(_CONVERSIONS, env)
        if not forms:
            return False
        want = {c: float(_py_eval(_CONVERSIONS[c][0], env)[0]) for c in ("E", "nu")}
        return (not _departs(E, 0.0, 0.0, 0.0, want["E"], forms["E"])
                and not _departs(nu, 0.0, 0.0, 0.0, want["nu"], forms["nu"]))
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return False


def two_forms_why(dct: dict, eq: str = "", where: str = "") -> list:
    """EVERY DATUM ONE DICT OF DATA STATES IN TWO FORMS THAT DISAGREE (batch 10Q item 3, 12 Nov 2026; the math
    referee's fourth pass, B): the problem format offers two forms for two data -- the Lame constants as lam and mu or
    as E and nu, the nonlinear coefficient as a_u or as alpha (a_u = 1 + alpha u^2) -- and a statement of both is two
    statements of one datum. They agree within the rounding of the stated numbers, each a double at full precision,
    carried through the conversion (_forms_agree; batch 10Q items 21 and 24: until then REL_FLOOR, then the digits each
    literal was written with) in either direction (_inverse_forms_agree), a_u's polynomial in u coefficient by
    coefficient, or the side's problem is not
    determined: openPASO prefers neither, and the reason names both (until then lam and mu were read before E and nu,
    and a_u before alpha, so a config.json stating both inconsistently was read silently by precedence). A flow's mu
    is its viscosity's other name, no Lame constant, and is not compared. `where`: which part of the problem the dict
    is (a region), said.
    The conversions' relative condition numbers: lam = E nu / ((1 + nu)(1 - 2 nu)), 1 in E and
    |1 - nu / (1 + nu) + 2 nu / (1 - 2 nu)| in nu (about 1000 at nu = 0.4995); mu = E / (2 (1 + nu)), 1 in E and
    nu / (1 + nu) in nu; a_u's coefficient of u^2 is alpha, 1. The Lame constants are compared in the absolute form,
    continuous through zero (_forms_agree_carried: the bound each stated number carries through the conversion, sum_x
    |df/dx| |x|, the relative condition number times |f| where f is not 0), as the deck checks compare them."""
    out = []
    at = f" ({where})" if where else ""
    stated_ = (lambda v: v is not None and not (isinstance(v, str) and not v.strip()))
    if (eq not in ("stokes", "navier_stokes") and stated_(dct.get("E")) and stated_(dct.get("nu"))
            and (stated_(dct.get("lam")) or stated_(dct.get("mu")))):
        try:
            E_, nu = float(dct["E"]), float(dct["nu"])
            lam_c, mu_c = _lame_of(E_, nu)
            # each stated number's bound |x| carried by the derivative: d lam / dE = nu / ((1 + nu)(1 - 2 nu)),
            # d lam / d nu = E (1 + 2 nu^2) / ((1 + nu)^2 (1 - 2 nu)^2), d mu / dE = 1 / (2 (1 + nu)),
            # d mu / d nu = -E / (2 (1 + nu)^2): at lam, mu not 0 the relative condition numbers above times |f|
            carried = {"lam": (abs(nu / ((1.0 + nu) * (1.0 - 2.0 * nu))) * abs(E_)
                               + abs(E_ * (1.0 + 2.0 * nu * nu) / ((1.0 + nu) ** 2 * (1.0 - 2.0 * nu) ** 2)) * abs(nu)),
                       "mu": abs(1.0 / (2.0 * (1.0 + nu))) * abs(E_) + abs(E_ / (2.0 * (1.0 + nu) ** 2)) * abs(nu)}
            ops = {"lam": 5, "mu": 2}
            bad = [(n_, float(dct[n_]), c_) for n_, c_ in (("lam", lam_c), ("mu", mu_c))
                   if stated_(dct.get(n_)) and not _forms_agree_carried(float(dct[n_]), c_, carried[n_], ops[n_])]
        except (TypeError, ValueError, ZeroDivisionError):
            bad = [("E and nu", None, None)]
        if bad and _inverse_forms_agree(dct):               # agreement in either direction: neither form is the source
            bad = []
        if bad:
            out.append(f"its problem states the Lame constants in two forms that disagree{at}: "
                       + ", ".join(f"{n_} {_json_said(dct[n_])}" for n_ in ("lam", "mu") if stated_(dct.get(n_)))
                       + f", and E {_json_said(dct['E'])} with nu {_json_said(dct['nu'])}, which give "
                       + (", ".join(f"{n_} {c_!r}" for n_, _v, c_ in bad) if bad[0][1] is not None else
                          "no Lame constants (E and nu are not numbers a material can have)")
                       + " (beyond the precision of the stated numbers carried through the conversion)")
    if stated_(dct.get("a_u")) and stated_(dct.get("alpha")):
        why = ""
        try:
            import sympy as _sp
            u = _sp.Symbol("u")
            alpha = float(dct["alpha"])
            from core.safe_expr import to_sympy              # read, never run (security rule 2)
            diff = _sp.expand(to_sympy(str(dct["a_u"]).replace("^", "**"), locals={"u": u}) - 1 - alpha * u ** 2)
            if diff != 0:
                if diff.free_symbols - {u}:
                    why = "a_u depends on more than u"
                else:
                    # a_u - (1 + alpha u^2) coefficient by coefficient: the u^2 one within the rounding of alpha and
                    # of a_u's own number (each a double at full precision, u), conditioned 1; every other one within
                    # a_u's own rounding of the term it states (1 for the constant, none for the rest)
                    cs = list(reversed(_sp.Poly(diff, u).all_coeffs()))          # c_0, c_1, c_2, ...
                    c2 = float(cs[2]) if len(cs) > 2 else 0.0
                    if abs(c2) > (_UNIT_ROUNDOFF * abs(alpha) + _UNIT_ROUNDOFF * abs(c2 + alpha)
                                  + _gamma(4) * abs(alpha)):
                        why = "its coefficient of u^2 is not alpha"
                    elif (abs(float(cs[0])) > _UNIT_ROUNDOFF + _gamma(2)
                          or any(abs(float(c_)) > 0.0 for k_, c_ in enumerate(cs) if k_ not in (0, 2))):
                        why = "a_u is not 1 + alpha u^2"
        except Exception as exc:                             # noqa: BLE001
            why = f"they cannot be compared ({type(exc).__name__})"
        if why:
            out.append(f"its problem states the nonlinear coefficient in two forms that disagree{at}: a_u "
                       f"{_json_said(dct['a_u'])} and alpha {_json_said(dct['alpha'])} ({why})")
    return out


def problem_forms_why(cfg: dict) -> list:
    """two_forms_why of the side's declared problem: its top-level data and each region's, every stated number a
    double at full precision (batch 10Q item 24: no longer the digits its config.json writes it with)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    eq = str(cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    out = two_forms_why(cfg, eq)
    if isinstance(cfg.get("regions"), list):
        for i, r in enumerate(cfg["regions"]):
            if isinstance(r, dict):
                out += two_forms_why(r, eq, where=f"region {i + 1}")
    return out


def _canonical_data(dct: dict, eq: str) -> dict:
    """One dict of data (a side's top level, or one region) in the reader's names, each datum read under ITS ONE NAME in
    the problem file's format (batch 10M item 6, 12 Nov 2026; PROBLEM_FILE_v1.md, section 4): k as stated (a number, an
    expression, or a d x d matrix, its entries as floats); lam and mu from E and nu (plane strain: the
    three-dimensional constants), which the format offers for them, each where it is not stated itself; a_u from alpha
    (1 + alpha u^2), which it offers too. Where both forms state a datum they agree (two_forms_why), so neither takes
    precedence: a side whose two forms disagree is not determined and no check reads its data. No other name is read (OTHER_NAMES: until then lam from "lambda" or "lmbda", b from "velocity", source_expr
    from "source", k from kxx, kxy, kyy or four numbers row by row, and a flow's viscosity from mu or nu); a datum
    stated only under another name is not stated, and the check that needs it says which key states it."""
    stated_ = (lambda v: v is not None and not (isinstance(v, str) and not v.strip()))   # "" states nothing
    out = {k: dct[k] for k in _DATA_KEYS if stated_(dct.get(k))}
    k = out.get("k")
    if (isinstance(k, (list, tuple)) and len(k) in (2, 3)
            and all(isinstance(r, (list, tuple)) and len(r) == len(k) for r in k)):
        try:
            out["k"] = [[float(c) for c in r] for r in k]           # a d x d matrix, its entries as numbers
        except (TypeError, ValueError):
            pass
    if eq in ("stokes", "navier_stokes"):
        out.pop("mu", None)                  # a flow's coefficient is its viscosity; mu is the solid's shear modulus
    elif dct.get("E") is not None and dct.get("nu") is not None:
        # each Lame constant from E and nu where it is not stated itself; where both forms state it they agree, or the
        # side is not determined and nothing reads its data (two_forms_why: no precedence, batch 10Q item 3)
        try:
            lam_mu = _lame_of(dct["E"], dct["nu"])
            for name_, v_ in zip(("lam", "mu"), lam_mu):
                out.setdefault(name_, v_)
        except (TypeError, ValueError, ZeroDivisionError):
            pass
    if "a_u" not in out and dct.get("alpha") is not None:
        try:
            out["a_u"] = f"1 + {float(dct['alpha'])!r}*u**2"
        except (TypeError, ValueError):
            pass
    for k in ("source_expr", "source_T", "source_ux", "source_uy", "source_uz", "a_u"):
        if isinstance(out.get(k), str):
            out[k] = out[k].replace("^", "**")
    return out


def declared_data(side: Side, d: int | None = None) -> dict:
    """THE SIDE'S DECLARED DATA, for the one reader of every coefficient and source at a point
    (tools.pde_consistency.datum_at): its top-level data, and, where it states regions, each region's box and the data
    the region states (PROBLEM_FILE_v1.md E1: a region may state every datum a side may state, its source included; a
    datum it does not state is the side's). The weak form, the conormal flux and the flux density's norm all read
    through it."""
    memo = side.__dict__.setdefault("_data_memo", {})
    if "d" in memo:
        return memo["d"]
    cfg = side.cfg
    eq = str(cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    out = _canonical_data(cfg, eq)
    regions = []
    if isinstance(cfg.get("regions"), list):
        for r in cfg["regions"]:
            if not isinstance(r, dict):
                continue
            try:
                box = [(float(r["x0"]), float(r["x1"])), (float(r["y0"]), float(r["y1"]))]
                if r.get("z0") is not None or (d == 3):
                    box.append((float(r["z0"]), float(r["z1"])))
            except (KeyError, TypeError, ValueError):
                continue
            regions.append({"box": tuple(box), **_canonical_data(r, eq)})
    out["regions"] = regions
    memo["d"] = out
    return out


def coefficients_at(side: Side, fld: str, P, where=None) -> dict | None:
    """The coefficient of a field's conormal flux at the points P, as the side declares it there (declared_data and
    pde_consistency.datum_at; `where` the points that decide the region, a point inside the cell holding each point):
    {"k": (n, d, d)} for a scalar field, {"lam": (n,), "mu": (n,), "beta": (n,) or None, "temperature": the
    temperature field's name (_temperature_of) or None}
    for a displacement, with "kinematics": "finite_strain" where the side declares it (its traction is then the first
    Piola traction P N of St. Venant-Kirchhoff, the model its weak form is judged by: _flux_kinematics), or
    {"why": reason} where its declared model's traction is not computed (a viscoelastic side at either kinematics, a
    finite-strain declaration the traction cannot take); None where the side states none for the field (or its
    equation has no conormal flux of these kinds)."""
    from tools.pde_consistency import datum_at, stated
    P = np.asarray(P, float)
    d = P.shape[1]
    dd = declared_data(side, d)
    head = side.dumps[max(side.dumps)][0] if side.dumps else []
    cols = CF.fields_of(head).get(fld) if head else None
    ncomp = len(cols) if cols else 1
    try:
        if ncomp == 1 and stated(dd, "k"):
            return {"k": datum_at(dd, "k", P, where, kind="tensor")}
        if ncomp == d and stated(dd, "lam") and stated(dd, "mu"):
            beta = datum_at(dd, "beta", P, where) if stated(dd, "beta") else None
            if beta is not None and not np.any(beta != 0.0):
                beta = None
            kin, why = _flux_kinematics(side, fld, ncomp, d, beta)
            if why:
                return {"why": why}
            spec = {"lam": datum_at(dd, "lam", P, where), "mu": datum_at(dd, "mu", P, where), "beta": beta,
                    "temperature": _temperature_of(side) if beta is not None else None}
            if kin:
                spec["kinematics"] = kin
            return spec
    except (ValueError, TypeError, NameError, SyntaxError):
        return None                     # stated in a form no reader takes (an object, an unreadable expression)
    return None


def _viscoelastic_flux_why(kin) -> str:
    """Why a viscoelastic side has no interface traction (_flux_kinematics), at its declared kinematics."""
    finite = kin == "finite_strain"
    return (f"its config.json declares the viscoelastic equation ({'finite' if finite else 'small'} strain), whose "
            f"traction is the relaxation's on the whole history of the "
            f"{'second Piola-Kirchhoff stress' if finite else 'displacement'}: it needs the relaxation recursion over "
            f"the level's step dumps (field_level<k>_step<n>.csv), and the interface statistics take a side's "
            f"traction from one field, the field of its last step")


def _flux_kinematics(side: Side, fld: str, ncomp: int, d: int, beta) -> tuple:
    """("finite_strain" or None, None) or (None, why): THE KINEMATICS OF A DISPLACEMENT'S TRACTION, as the weak form
    reads the side's declaration (_equation_spec, decision D6): config.json "kinematics" absent or "small_strain", the
    declared equation's own linearised kinematics (sigma(u) n); "finite_strain", the first Piola traction P N of St.
    Venant-Kirchhoff with the declared lam and mu (conormal_flux.stress), the model the weak form judges the side by
    (batch 10F, item 1: one rule, every check of a side judges its declared model). Where the weak form's finite-strain
    forms take the declaration, so does the traction; where they refuse it (a near-incompressible material, a thermal
    load), the traction is not computed and says why.

    A VISCOELASTIC SIDE HAS NO TRACTION HERE, AT EITHER KINEMATICS (batch 10H, item 1, 8 Nov 2026). Its stress is the
    relaxation's, a function of its whole history: at small strain sigma_e(g0 u(t) + g1 H(t)), H(t) = int_0^t
    exp(-(t - s) / t1) du/ds ds (the effective displacement the weak form forms, pde_consistency "viscoelastic"); at
    finite strain the Prony recursion on the second Piola-Kirchhoff stress (pde_consistency._finite_strain_form). Both
    need the recursion over the level's step dumps, and the interface statistics take a side's traction from one field
    (the last step's), so it is not computed and says why (_viscoelastic_flux_why). Until 8 Nov 2026 a small-strain
    viscoelastic side's traction was sigma_e(u) n of its last step: the elastic stress without the relaxation."""
    kin = side_kinematics(side)[0]                           # the one reading of the weak form's (side_kinematics)
    if kin not in (None, "", "small_strain", "finite_strain"):
        return None, (f"its config.json declares \"kinematics\": {kin!r}; the traction reads \"small_strain\" or "
                      f"\"finite_strain\"")
    kind, _why = _declared_kind(side, fld, ncomp, d)
    if kind == "viscoelastic":
        return None, _viscoelastic_flux_why(kin)
    if kin != "finite_strain":
        return None, None
    if kind == "near_incompressible":
        return None, ("its config.json declares \"kinematics\": \"finite_strain\" for a near-incompressible "
                      "material, and the finite-strain traction is St. Venant-Kirchhoff's")
    if beta is not None:
        return None, ("its config.json declares \"kinematics\": \"finite_strain\" with a thermal load (beta), and "
                      "the finite-strain traction takes no thermal stress")
    return "finite_strain", None


def _cell_points(X, cells, cell_ids) -> np.ndarray:
    """A point inside each cell (the mean of its vertices; VTK lists them first), for the region of a point that lies on
    the cell's boundary."""
    from core.interface_refinement import _VERTICES
    out = np.zeros((len(cell_ids), X.shape[1]))
    for i, c in enumerate(cell_ids):
        nodes = np.asarray(cells[int(c)], int)
        nv = _VERTICES.get((X.shape[1], len(nodes)), len(nodes))
        out[i] = X[nodes[:nv]].mean(axis=0)
    return out


def _equation_spec(side: Side, levels: list[int], fld: str, cols: list[int]):
    """(spec, domain, {level: (X, U, cells)}) of a field's declared equation for pde_consistency.check_equation, or
    (None, reason, None). Every coefficient and source is the side's declaration (declared_data: per region where it
    states regions), read at the points by pde_consistency.datum_at; each level carries its own time step
    (spec["per_level"]: dt = (t_end - t0) / N_k, N_k its last step), never the last level's written into one spec."""
    from tools.pde_consistency import stated
    op = side.op or {}
    cfg = side.cfg
    if op.get("dsmc"):
        return None, "its operator (a particle side) has no weak form of a continuum equation", None
    head0 = side.dumps[levels[0]][0]
    d = _coords(*side.dumps[levels[0]]).shape[1]
    ncomp = len(cols)
    kind, why = _declared_kind(side, fld, ncomp, d)
    if kind is None:
        return None, why, None
    other = cfg.get("other_terms")
    if other:
        return None, f"its problem file states terms the declared equation does not hold ({str(other)[:120]})", None
    domain, why = _domain_of(side, d)
    if domain is None:
        return None, why, None
    dd = declared_data(side, d)
    regions = [dict(r) for r in dd["regions"]]
    spec: dict = {"kind": kind, **{k: v for k, v in dd.items() if k != "regions"}, "regions": regions}

    def alias(new, old):
        """The datum `old` under the name the form reads, at the top level and in every region."""
        for dct in [spec] + regions:
            if dct.get(old) is not None:
                dct[new] = dct[old]
    flds = CF.fields_of(head0)
    extra: dict = {}
    forces = [f"source_u{a}" for a in "xyz"[:d]]
    for c, nm in enumerate(forces):
        alias(f"f{c}", nm)
    if kind == "scalar":
        src = "source_T" if (fld == _temperature_of(side) and stated(dd, "source_T")) else "source_expr"
        if not stated(dd, src):
            return None, "its config.json states no source (source_expr; \"0\" when there is none)", None
        alias("source", src)
        if not stated(dd, "k"):
            return None, "its config.json states no coefficient k", None
        for dct in [dd] + list(dd["regions"]):
            k = dct.get("k")
            if k is None or isinstance(k, (int, float)) or (isinstance(k, str) and _is_expression(k)):
                continue
            if isinstance(k, list) and len(k) == d and all(isinstance(r, list) and len(r) == d for r in k):
                continue
            mat = ("one 2x2 matrix [[kxx, kxy], [kyx, kyy]]" if d == 2 else
                   "one 3x3 matrix [[kxx, kxy, kxz], [kyx, kyy, kyz], [kzx, kzy, kzz]]")
            return None, (f"its config.json states k as {_k_described(k)}; the equation takes k as one number, or "
                          f"{mat}, or one expression in x, y[, z]; a coefficient that differs by region is stated as "
                          f"regions"), None
        if _transient(side):
            sch = str(cfg.get("time_scheme") or "").strip().lower()
            th = cfg.get("theta")
            theta = float(th) if th not in (None, "") else _THETA.get(sch)
            if theta is None:
                return None, ("its problem is transient and its time integrator is not declared (config.json "
                              "\"time_scheme\": crank_nicolson or backward_euler, or \"theta\")"), None
            spec.update(kind="transient_scalar", theta=theta, scheme=sch or f"theta = {theta:g}")
            extra["u_prev"] = "steps"
    elif kind == "nonlinear_diffusion":
        alias("source", "source_expr")
        if not stated(dd, "a_u") or not stated(dd, "source_expr"):
            return None, ("its config.json states no coefficient a(u) (\"a_u\", an expression in u) or no source "
                          "(source_expr)"), None
    elif kind == "biharmonic":
        alias("source", "source_expr")
        if not stated(dd, "D") or not stated(dd, "source_expr"):
            return None, "its config.json states no D or no source (source_expr) of the biharmonic equation", None
    elif kind in ("elasticity", "near_incompressible", "viscoelastic"):
        if not (stated(dd, "lam") and stated(dd, "mu")):
            return None, "its config.json states no elastic material (lam and mu, or E and nu)", None
        # THE KINEMATICS (decision D6, 7 Nov 2026): the elasticity and viscoelastic equations are small-strain by their
        # definition (linearised kinematics), which an absent config.json "kinematics" leaves; "finite_strain"
        # declares the finite-strain model with the same data, St. Venant-Kirchhoff (pde_consistency.
        # _finite_strain_form), the model a code that solves at finite strain solves (FEBio's solid elements)
        kin = side_kinematics(side)[0]                       # the model its code solved where its input states it
        if kin not in (None, "", "small_strain", "finite_strain"):
            return None, (f"its config.json declares \"kinematics\": {kin!r}; the weak form reads \"small_strain\" "
                          f"(the declared equation's own linearised kinematics, also where the key is absent) or "
                          f"\"finite_strain\" (St. Venant-Kirchhoff with the declared lam and mu)"), None
        if kin == "finite_strain":
            if kind == "near_incompressible":
                return None, ("its config.json declares \"kinematics\": \"finite_strain\" for a near-incompressible "
                              "material, and the weak form's finite-strain forms are St. Venant-Kirchhoff's, for the "
                              "elasticity and viscoelastic equations"), None
            if stated(dd, "beta") and any(float(v) != 0.0 for v in [dd.get("beta")] + [r.get("beta") for r in regions]
                                          if isinstance(v, (int, float))):
                return None, ("its config.json declares \"kinematics\": \"finite_strain\" with a thermal load (beta), "
                              "and the weak form's finite-strain forms take no thermal stress"), None
            spec["kinematics"] = "finite_strain"
        if any(not stated(dd, f) for f in forces):
            return None, (f"its config.json states no body force (source_ux, source_uy{', source_uz' if d == 3 else ''}"
                          f"; \"0\" where there is none)"), None
        if stated(dd, "beta") and any(float(v) != 0.0 for v in [dd.get("beta")] + [r.get("beta") for r in regions]
                                      if isinstance(v, (int, float))):
            tc = flds.get(_temperature_of(side) or "")
            if tc is None or len(tc) != 1:
                return None, ("its thermal load (beta) needs the temperature, the thermoelastic equation's scalar "
                              "unknown, in the same dump"), None
            extra["T"] = tc
        if kind == "viscoelastic":
            if any(r.get(g) is not None for r in regions for g in ("g0", "g1", "t1")):
                return None, ("its regions state the viscoelastic relaxation (g0, g1, t1) by region, and the "
                              "effective displacement is formed at the nodes with one relaxation"), None
            try:
                spec.update(g0=float(cfg["g0"]), g1=float(cfg["g1"]), t1=float(cfg["t1"]))
            except (KeyError, TypeError, ValueError):
                return None, "its viscoelastic relaxation (g0, g1, t1) is not stated in config.json", None
            # small strain: the recursion on the displacement, one effective field; finite strain: on S, from every
            # computed step's own elastic stress (pde_consistency._finite_strain_form)
            extra["u_steps" if spec.get("kinematics") == "finite_strain" else "u_eff"] = "history"
    elif kind in ("stokes", "navier_stokes", "pressure_momentum"):
        eqn = str(cfg.get("equation") or "").lower()
        if eqn == "near_incompressible":
            alias("viscosity", "mu")
        if not stated(spec, "viscosity") or any(not stated(dd, f) for f in forces):
            return None, "its config.json states no viscosity or no body force (source_ux, source_uy)", None
        if kind == "pressure_momentum":
            uc = flds.get("u") or flds.get("v")
            if uc is None or len(uc) != d:
                return None, "the pressure's momentum equation needs the velocity (ux, uy) in the same dump", None
            extra["u_vel"] = uc
            spec.update(convective=eqn == "navier_stokes", symmetric_gradient=eqn == "near_incompressible")
    # the levels' data
    t_end = cfg.get("t_end")
    try:
        t0 = float(cfg.get("t0") or 0.0)
    except (TypeError, ValueError):
        return None, "its config.json states a t0 that is not a number", None
    # THE PRESSURE IN ITS GAUGE (pressure_gauge), as the convergence check reads it: the form's residual does not see a
    # constant (its test functions vanish on the boundary, so int c div v = 0), its norm of the unknown does
    gauge, gwhy = pressure_gauge(side, fld, d) if kind == "pressure_momentum" else ("", "")
    if gauge is None:
        return None, f"its pressure cannot be read in its gauge: {gwhy}", None
    data = {}
    spec["per_level"] = {}
    from tools import result_audit as RA
    cut = RA._cutoff_for(side.dir, None)
    for k in levels:
        head, rows = side.dumps[k]
        X = _coords(head, rows)
        cc = CF.fields_of(head).get(fld)
        U = [rows[:, cc] - gauge_constant(side, k, fld)] if gauge else [rows[:, cc]]
        col: dict = {}
        if kind in ("pressure_momentum",):
            col["p"] = 0
            U.append(rows[:, extra["u_vel"]])
            col["u"] = list(range(1, 1 + d))
        else:
            col["u"] = 0 if ncomp == 1 else list(range(ncomp))
        if "T" in extra:
            col["T"] = sum(a.shape[1] for a in U)
            U.append(rows[:, extra["T"]])
        if "u_prev" in extra or "u_eff" in extra or "u_steps" in extra:
            steps = {n: p for n, p in _step_files(side, k).items() if cut is None or p.stat().st_mtime >= cut}
            if len(steps) < 2 or t_end in (None, ""):
                return None, ("its problem is transient: its weak form is judged at the declared time levels, which "
                              "need each level's time steps (field_level<k>_step<n>.csv, n = 0..N, every step on the "
                              "level's nodes) and t_end in config.json"), None
            N = max(steps)
            dt = (float(t_end) - t0) / N                      # THIS level's own time step
            series = {}
            slab = side.slab.get(k)
            for n, p in steps.items():
                hs, rs = CF.read_csv(p)
                cs = CF.fields_of(hs).get(fld)
                if slab is not None and len(rs) == slab["n"]:
                    # A STEP OF A ONE-LAYER SLAB is read as its level is (slab_reading): its bottom face's nodes, the
                    # level's in-plane columns by their names
                    rs = rs[slab["nodes"]]
                    cs = [hs.index(head[i]) for i in cc] if all(head[i] in hs for i in cc) else None
                if cs is None or len(rs) != len(rows):
                    return None, f"{p.name} does not hold field {fld} on the level's nodes", None
                series[n] = rs[:, cs].reshape(len(rs), -1)
            if "u_prev" in extra:
                if N - 1 not in series:
                    return None, f"level {k} has no time step {N - 1}", None
                col["u_prev"] = sum(a.shape[1] for a in U)
                U.append(series[N - 1])
                spec["per_level"][k] = {"dt": dt}
                spec["t"] = float(t_end)
            elif "u_steps" in extra:
                if any(n not in series for n in range(N + 1)):
                    return None, f"level {k} lacks some of its time steps 0..{N}", None
                t1, tN = spec["t1"], float(t_end)
                first = sum(a.shape[1] for a in U)
                col["u_steps"] = [list(range(first + n * ncomp, first + (n + 1) * ncomp)) for n in range(N + 1)]
                U.extend(series[n] for n in range(N + 1))
                # the recursion's weight of each step's stress change, the stress linear over the step (as below)
                w = [t1 * (math.exp(-(tN - (t0 + n * dt)) / t1) - math.exp(-(tN - (t0 + (n - 1) * dt)) / t1)) / dt
                     for n in range(1, N + 1)]
                spec["t"] = tN
                spec["per_level"][k] = {"dt": dt, "w_steps": w, "col": col}      # each level its own steps
            else:
                if any(n not in series for n in range(N + 1)):
                    return None, f"level {k} lacks some of its time steps 0..{N}", None
                g0, g1, t1 = spec["g0"], spec["g1"], spec["t1"]
                tN = float(t_end)
                H = np.zeros_like(series[N])
                for n in range(1, N + 1):
                    a, b = t0 + (n - 1) * dt, t0 + n * dt
                    H += (series[n] - series[n - 1]) / dt * t1 * (math.exp(-(tN - b) / t1) - math.exp(-(tN - a) / t1))
                col["u_eff"] = list(range(sum(a.shape[1] for a in U), sum(a.shape[1] for a in U) + ncomp))
                U.append(g0 * series[N] + g1 * H)
                spec["t"] = tN
                spec["per_level"][k] = {"dt": dt}
        Ucat = np.column_stack([a.reshape(len(rows), -1) for a in U])
        data[k] = (X, Ucat, side.cells.get(k) or None)
        spec["col"] = col
    return spec, domain, data


def _bound_needs_convergence(conv) -> str:
    """'' where the convergence check of the weak form's unknown passed, else why the bound of core.consistency.
    weak_form is not offered (B1, development round 2, 17 Nov 2026): the bound takes the finest level's error as
    Richardson's estimate from the unknown's level change, which presumes the levels lie in the asymptotic range,
    converging at the declared order (Roache 1998, ch. 5); the convergence check of the same unknown is the check of
    that premise. Measured on the round: a field 1e15 times too large, its convergence check failing at an observed
    order of 0.28, bought itself a bound from its own level change and passed by it."""
    if conv is not None and getattr(conv, "status", None) == C.PASS:
        # ROACHE'S TEST OF THE ASYMPTOTIC RANGE IS TWO-SIDED (the mathematical review of batch 12, section 1, its
        # correction (a)): the passing check gives the observed order at least p - TAU_P; the estimate takes the
        # declared p, so an observed order above p + TAU_P makes it larger than the finest error by up to
        # (r^p_obs - 1) / (r^p - 1), which nothing bounds; the bound is then not offered. With the printing floors, the
        # best-case order of the split counts too. A change within its printing floor reads no order, and its level
        # change, so the bound, is of the printing's size: harmless, the bound is offered
        from core.consistency import TAU_P as _TP
        for q in (conv.numbers or {}).get("quantities") or []:
            if not q.get("judged") or q.get("within_floor"):
                continue
            p = q.get("formal_order")
            orders = ([q.get("order_worst"), q.get("order_best")] if q.get("floors") is not None
                      else [q.get("observed_order")])
            orders = [float(o) for o in orders if o is not None]
            if p is None or not orders:
                return ("the convergence check of the same field passes, but its observed order is not known, and the "
                        "bound presumes that the levels converge at the declared order (Richardson's premise)")
            if max(orders) > float(p) + _TP:
                return (f"the convergence check of the same field passes with an observed order of up to "
                        f"{max(orders):.2f}, above its declared order {float(p):g} + TAU_P: the levels converge faster "
                        f"than the declared order, so the estimate with the declared order is not the finest level's "
                        f"error (Richardson's premise needs the levels to converge at the declared order, Roache's "
                        f"two-sided test)")
        return ""
    said = "FAILS" if conv is not None and getattr(conv, "status", None) == C.FAIL else "did not run"
    return (f"the convergence check of the same field {said}, and the bound presumes what that check establishes: "
            f"that the levels converge at the declared order, so that the level change estimates the finest level's "
            f"error (Richardson's premise)")


def residual_near_boundary(side: Side, levels: list[int], fld: str, cols: list[int], equation: str) -> list | None:
    """pde_consistency.residual_near_boundary of the equation named `equation` of a field over its levels, on the data
    weak_form_check judges (_equation_spec) at the side's declared print digits: [(level, share of the residual in the
    cells that touch the boundary, those cells' share of the cells)], or None where it is not formed."""
    try:
        spec, domain, data = _equation_spec(side, levels, fld, cols)
        if spec is None:
            return None
        from tools import pde_consistency as PC
        return PC.residual_near_boundary(data, spec, domain, equation, digits=_digits_declared(side))
    except Exception:                                        # noqa: BLE001
        return None


def weak_form_check(side: Side, levels: list[int], fld: str, cols: list[int], work: Path,
                    level_change: float | None = None, convergence: C.Check | None = None) -> list:
    """The weak-form checks of a field: one per equation its declared problem holds for it (core.consistency.
    weak_form on the residuals of pde_consistency.check_equation). `level_change` is not used (kept for callers).
    THE BOUND IS OFFERED ONLY WHERE THE CONVERGENCE CHECK OF THE SAME UNKNOWN PASSES (B1, _bound_needs_convergence): a
    form whose bound is established (pde_consistency.Form.bound_established) takes its unknown's level change as the
    finest level's error only where the levels converge at the declared order; elsewhere the rate rule alone decides.
    `convergence`: that check, where the caller made it (side_checks); else it is made here (convergence_check), and
    only where a bound would be offered."""
    subj = _subject(side.name, fld)
    unread = _unread_keys(side, work)
    if unread:
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, "the declaration is ambiguous: " + unread[0][:300])]
    if not levels:
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, "no level holds its field")]
    if any(k in side.vertices for k in levels):
        from core.declared_cells import P0_SAYS
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, f"its levels are of degree 0, and {P0_SAYS}: the weak "
                        f"form a(u_h, v) needs the gradient of the field")]
    try:
        spec, domain, data = _equation_spec(side, levels, fld, cols)
    except Exception as exc:                                 # noqa: BLE001
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, f"the declared equation cannot be read "
                        f"({type(exc).__name__}: {str(exc)[:160]})")]
    if spec is None:
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, f"the declared equation cannot be read: {domain}")]
    from tools import pde_consistency as PC
    try:
        # THE DECLARED PRINT DIGITS reach the engine: its coordinate identity (a node on the declared boundary, the
        # cells covering the domain) is the result's own (measured until 7 Nov 2026: KR2's disk nodes, printed with 12
        # digits, lay "outside the domain" at the full-precision identity)
        results = PC.check_equation(data, spec, domain, q_max=_orders(side, fld), digits=_digits_declared(side))
    except Exception as exc:                                 # noqa: BLE001
        return [C.Check("weak_form", subj, C.NOT_CHECKABLE, f"the weak residual could not be computed "
                        f"({type(exc).__name__}: {str(exc)[:160]})")]
    out = []
    for res in results:
        good = list(res.levels)
        if not good:                                         # no level was judged: the check's own reason
            eq = res.explanation.split(":", 1)[0]
            out.append(C.Check("weak_form", subj, C.NOT_CHECKABLE, res.explanation[:400], {"equation": eq}))
            continue
        hs = [lv.h if lv.h == lv.h else None for lv in good]
        # THE BOUND ONLY INSIDE THE ASYMPTOTIC RANGE (B1): where a bound would be offered, the convergence check of the
        # same unknown must pass, else the rate rule alone decides (_bound_needs_convergence)
        lc, lc_why = res.bound, res.bound_why
        if lc is not None:
            if convergence is None:
                try:
                    convergence = convergence_check(side, levels, fld)
                except Exception as exc:                     # noqa: BLE001
                    convergence = C.Check("convergence", subj, C.NOT_CHECKABLE,
                                          f"it could not be computed ({type(exc).__name__}: {str(exc)[:120]})")
            no_bound = _bound_needs_convergence(convergence)
            if no_bound:
                lc, lc_why = None, no_bound
        # THE DERIVED RATE (pde_consistency._expected_rate: the field's order capped by the declared discretisation,
        # plus the growth rho_A of the norm of the level's form, its step operator's for a time step) and THE BOUND
        # (the form's unknown's level change, where the bound is established for the form: pde_consistency.Form.
        # bound_established, core.consistency.weak_form, with rho_A and the declared formal order)
        c = C.weak_form(subj, [lv.residual for lv in good], [lv.bound for lv in good],
                        h=hs if all(x is not None for x in hs[-2:]) else None, q=res.rate_expected,
                        level_change=lc, bound_why=lc_why,
                        form_growth=(res.rate_parts or {}).get("form_norm_rate"), formal_order=res.formal_order)
        c.numbers["rate_parts"] = res.rate_parts
        eq = res.explanation.split(":", 1)[0]
        c.reason = f"{eq}: {c.reason}"
        c.numbers["equation"] = eq
        _kin_note = side_kinematics(side)[1] if spec.get("kind") in ("elasticity", "near_incompressible",
                                                                      "viscoelastic") else ""
        if _kin_note:
            c.reason += f" ({_kin_note})"
        if c.status == C.NOT_CHECKABLE:
            why: dict = {}                                   # each level's own reason, once, with its levels
            for lv in good:
                if lv.residual != lv.residual and lv.detail:
                    # A LEVEL WHOSE CELLS ARE NOT READ says the side's own reason (read_sides: cells_read_why, a cells
                    # file that cannot be read), as every other check does, not that it declares none
                    said = side.cells_why.get(lv.level) if lv.level not in side.cells else None
                    why.setdefault(str(said or lv.detail), []).append(str(lv.level))
            if why:
                c.reason += ": " + "; ".join(f"{d} (level {', '.join(ls)})" for d, ls in why.items())[:300]
            elif res.explanation:
                c.reason += " (" + res.explanation[:300] + ")"
        out.append(c)
    return out


def _digits(path: Path) -> int | None:
    """The number of significant digits the file prints its numbers with: the most any of its numbers has, every
    number of the file read (conormal_flux.printed_digits, the one reader)."""
    return CF.printed_digits(path)


# ── the boundary data: one reader for a side of any result, n = 1 or n >= 2, in two or three dimensions ────────
#
# A box face is named by its axis and end: left/right (x), bottom/top (y), back/front (z). The faces a side's
# Dirichlet data hold are the faces of its box less its interface (a result of one code has none) and less the faces
# it states natural. Data are stated in config.json under their one name (batch 10M item 6: outer, <field>_outer,
# u_outer; a number or an expression in x, y[, z] for a scalar field, a list of numbers or expressions for a vector;
# either for every piece or per piece as a dict, a piece given None being natural); data that are not stated are not
# judged.

_EDGE_OF = (("left", 0, 0), ("right", 0, 1), ("bottom", 1, 0), ("top", 1, 1), ("back", 2, 0), ("front", 2, 1))
_OPPOSITE = {"left": "right", "right": "left", "bottom": "top", "top": "bottom", "back": "front", "front": "back"}
_AXIS_OF = {name: a for name, a, _end in _EDGE_OF}


def _faces(d: int) -> list[tuple]:
    return [f for f in _EDGE_OF if f[1] < d]


def _adjacent(face: str, d: int) -> list[str]:
    """The faces that meet `face` along its rim: those of the other axes (in two dimensions, the two edges at the
    ends of an edge)."""
    return [n for n, a, _e in _faces(d) if a != _AXIS_OF[face]]


def _box_of(side: Side, d: int):
    """[(lo, hi)] per axis: the box the side's config.json states (x0..y1, and z0, z1 in three dimensions); None when
    it states none."""
    op = side.op or {}
    box = op.get("box")
    if box is None and all(k in side.cfg for k in ("x0", "x1", "y0", "y1")):
        try:
            box = [(float(side.cfg["x0"]), float(side.cfg["x1"])), (float(side.cfg["y0"]), float(side.cfg["y1"]))]
        except (TypeError, ValueError):
            box = None
    if box is None:
        return None
    box = [tuple(map(float, b)) for b in box][:2]
    if d == 3:
        try:
            box.append((float(side.cfg["z0"]), float(side.cfg["z1"])))
        except (KeyError, TypeError, ValueError):
            return None
    return box


def outer_key(side: Side, fld: str, ncomp: int) -> str:
    """THE ONE NAME OF A FIELD'S DIRICHLET DATA (PROBLEM_FILE_v1.md, section 5; batch 10M item 6, 12 Nov 2026), BY THE
    DECLARED EQUATION'S UNKNOWNS, never by the column's name (10K's rule for the temperature and the pressure):
    "u_outer" for every vector unknown, "T_outer" for the temperature of the thermoelastic equation (_temperature_of),
    "outer" for the scalar unknown of the scalar, nonlinear-diffusion and biharmonic equations whatever its column is
    called (u or T). Until then the column's name chose among outer, <field>_outer and u_outer, each a fallback of
    the others: second names of one datum, read no more."""
    if ncomp != 1:
        return "u_outer"
    return "T_outer" if _temperature_of(side) == fld else "outer"


def _per_face_declaration(side: Side, fld: str, ncomp: int):
    """The per-face form of the data: {face: value or expression, or None for a natural face} from the field's one key
    (outer_key) when it is a dict; else None."""
    key = outer_key(side, fld, ncomp)
    v = side.cfg.get(key)
    if isinstance(v, dict):
        return {str(f).strip().lower(): g for f, g in v.items()}, key
    return None, ""


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _data_fn(val, ncomp: int, d: int, where: str):
    """(g, how) for one stated datum: a number, an expression in x, y[, z] (a scalar field), a list of ncomp entries,
    each a number or an expression in x, y[, z] (a vector: one per component, read as a scalar datum is; batch 10K item
    4: a vector datum such as an inflow profile, "u_outer": {"left": ["6*0.75*y*(0.18-y)/0.18**2", "0"]}); (None, why)
    when it cannot be read. g maps the nodes (n, d) to (n,) or (n, ncomp)."""
    if ncomp == 1:
        if _number(val):
            return (lambda X, v=float(val): np.full(len(X), v)), f"{where} = {val:g}"
        try:
            from tools.pde_consistency import _eval_source
            expr = str(val).replace("^", "**")
            _eval_source(expr, [tuple([0.1, 0.2, 0.3][:d])], d)
            return (lambda X, e=expr: np.asarray(_eval_source(e, np.asarray(X, float), d), float)), \
                f"{where} = {val}"
        except Exception:                                    # noqa: BLE001
            return None, f"{where} = {val!r} cannot be evaluated"
    if _number(val):
        return (lambda X, v=float(val): np.full((len(X), ncomp), v)), f"{where} = {val:g} for each component"
    if isinstance(val, (list, tuple)) and len(val) == ncomp and all(_number(c) for c in val):
        return (lambda X, v=tuple(map(float, val)): np.tile(np.asarray(v), (len(X), 1))), f"{where} = {list(val)}"
    if isinstance(val, (list, tuple)) and len(val) == ncomp:
        # A LIST OF ncomp COMPONENTS, numbers or expressions: each read as the scalar datum of its component
        comps = []
        for j, c in enumerate(val):
            g, how = _data_fn(c, 1, d, f"{where}[{j}]")
            if g is None:
                return None, f"{where} = {val!r}: its component {j + 1} {how.split(' = ', 1)[-1]}"
            comps.append(g)
        return (lambda X, gs=tuple(comps): np.column_stack([np.asarray(g(X), float).reshape(len(X)) for g in gs])), \
            f"{where} = {list(val)}"
    return None, f"{where} = {val!r} is not a number or a list of {ncomp} (numbers or expressions)"


def _outer_data(side: Side, fld: str, ncomp: int, d: int = 2):
    """({face: g or None}, how): the Dirichlet data the side STATES for a field, per held face, in its config.json under
    the data's one name (outer_key) and nowhere else (7 Nov 2026: until then the constants of its script, T_OUTER,
    U_OUTER, UDX and UDY, UX_OUTER and UY_OUTER, were read where config.json stated none; 12 Nov 2026, batch 10M item 6:
    until then udx and udy, UX_outer and UY_outer (ux_outer, uy_outer) too). g maps the nodes (n, d) to the data; a face
    whose data are not stated maps to None. ({}, why) when nothing is stated: why names the config.json key."""
    cfg = side.cfg
    per, key = _per_face_declaration(side, fld, ncomp)
    if per is not None:
        out, hows = {}, []
        for face, val in per.items():
            if val is None:
                continue
            g, how = _data_fn(val, ncomp, d, f"config.json {key}[{face}]")
            if g is None:
                return {}, how
            out[face] = g
            hows.append(how)
        return {"*per-face*": out}, "; ".join(hows) or f"config.json {key} (per face)"
    key = outer_key(side, fld, ncomp)
    if cfg.get(key) is not None:
        g, how = _data_fn(cfg[key], ncomp, d, f"config.json {key}")
        return ({"*": g}, how) if g is not None else ({}, how)
    return {}, (f"its config.json states no Dirichlet data: \"{key}\": "
                + ("a number, an expression, or one per piece of its boundary" if ncomp == 1 else
                   "a value per component, or one per piece of its boundary"))


# ── THE OUTER BOUNDARY OF EVERY DECLARED DOMAIN, AS PIECES (7 Nov 2026) ─────────────────────────────────────────────
#
# A side's outer boundary is a list of named pieces of its declared domain (PROBLEM_FILE_v1.md section 2): a box's
# faces (left, right, bottom, top, back, front), a disk's circle ("circle"), the parts of each region's faces on the
# boundary of the union of the regions ("<i>.<face>"), a declared boundary's pieces in their order ("<i>"). Each is a
# piece in the format of core.interface_refinement (a segment, an arc, a rectangle, a face), so the boundary check
# finds its facets with the machinery that finds the interface's: the boundary facets of the declared cells whose
# vertices lie on a piece, at the coordinate identity.

def _box_pieces(box) -> list:
    """The faces of a box as named pieces: segments in 2-D, rectangles in 3-D."""
    d = len(box)
    out = []
    for name, ax, end in _faces(d):
        val = box[ax][end]
        if d == 2:
            p0, p1 = np.zeros(2), np.zeros(2)
            p0[ax] = p1[ax] = val
            p0[1 - ax], p1[1 - ax] = box[1 - ax]
            out.append({"kind": "segment", "p0": p0, "p1": p1, "name": name})
        else:
            out.append({"kind": "rect", "axis": ax, "value": float(val), "name": name,
                        "ranges": [tuple(box[a]) for a in range(3) if a != ax]})
    return out


def _union_faces(boxes: list, tol: float) -> list:
    """The parts of the regions' faces on the boundary of their union, named "<i>.<face>": each face split at every
    region's coordinates in its plane, a part kept where the point just outside its centre lies in no region (just
    outside: half the smallest gap between two of the regions' coordinates along the face's axis)."""
    d = len(boxes[0])
    cuts = []
    for a in range(d):
        c = sorted({float(b[a][e]) for b in boxes for e in (0, 1)})
        merged = []
        for v in c:
            if not merged or v - merged[-1] > tol:
                merged.append(v)
        cuts.append(merged)
    gap = [min((y - x for x, y in zip(c, c[1:])), default=1.0) for c in cuts]

    def inside(x):
        return any(all(b[a][0] - tol < x[a] < b[a][1] + tol for a in range(d)) for b in boxes)
    out = []
    for i, b in enumerate(boxes):
        for name, ax, end in _faces(d):
            val = float(b[ax][end])
            sgn = -1.0 if end == 0 else 1.0
            others = [a for a in range(d) if a != ax]
            spans = []
            for a in others:
                lo, hi = b[a]
                cs = [v for v in cuts[a] if lo - tol <= v <= hi + tol]
                spans.append(list(zip(cs, cs[1:])))
            import itertools
            for cell in itertools.product(*spans):
                c = np.zeros(d)
                c[ax] = val + sgn * 0.5 * gap[ax]
                for a, (lo, hi) in zip(others, cell):
                    c[a] = 0.5 * (lo + hi)
                if inside(c):
                    continue
                if d == 2:
                    (lo, hi), = cell
                    p0, p1 = np.zeros(2), np.zeros(2)
                    p0[ax] = p1[ax] = val
                    p0[others[0]], p1[others[0]] = lo, hi
                    out.append({"kind": "segment", "p0": p0, "p1": p1, "name": f"{i}.{name}"})
                else:
                    out.append({"kind": "rect", "axis": ax, "value": val, "name": f"{i}.{name}",
                                "ranges": [tuple(r) for r in cell]})
    return out


def outer_pieces(side: Side, d: int) -> tuple:
    """(named pieces, None) or (None, why): the outer boundary of the side's DECLARED domain (see above); nothing is
    read from its files."""
    from core import interface_refinement as IR
    cfg = side.cfg
    tol = _side_tol(side)
    try:
        if cfg.get("radius") is not None and cfg.get("center") is not None:
            c = np.asarray([float(v) for v in cfg["center"]][:2])
            R = float(cfg["radius"])
            p = c + np.array([R, 0.0])
            return [{"kind": "arc", "c": c, "R": R, "t0": 0.0, "dl": 2.0 * math.pi, "p0": p, "p1": p,
                     "measure": 2.0 * math.pi * R, "name": "circle"}], None
        if isinstance(cfg.get("regions"), list) and cfg["regions"]:
            boxes = []
            for r in cfg["regions"]:
                bx = [(float(r["x0"]), float(r["x1"])), (float(r["y0"]), float(r["y1"]))]
                if d == 3:
                    bx.append((float(r["z0"]), float(r["z1"])))
                boxes.append(bx)
            return _union_faces(boxes, tol), None
    except (KeyError, TypeError, ValueError) as exc:
        return None, f"its config.json states a disk or regions it cannot read ({type(exc).__name__})"
    if cfg.get("boundary") is not None:
        from tools.boundary_omega import domain_of_boundary
        dom, why = domain_of_boundary(cfg["boundary"], d, digits=_digits_declared(side))
        if dom is None:
            return None, f"its config.json boundary cannot be read: {why}"
        return [{**pc, "name": str(i)} for i, pc in enumerate(IR.pieces_of_domain(dom))], None
    box = _box_of(side, d)
    if box is None and d == 3 and declared_dimension(side) == 2:
        return None, _SLAB_UNREAD
    if box is None:
        return None, ("its config.json states no domain (x0, x1, y0, y1" + (", z0, z1" if d == 3 else "")
                      + "; or center and radius; or regions; or boundary)")
    return _box_pieces(box), None


def _piece_ends(pc: dict) -> np.ndarray:
    """The end points (2-D) or corners (3-D) of a piece."""
    from core.interface_refinement import _corners
    if pc["kind"] in ("segment", "arc"):
        return np.asarray([pc["p0"], pc["p1"]], float)
    if pc["kind"] == "group":
        return np.vstack([_piece_ends(m) for m in pc["members"]])
    return _corners(pc)


def held_boundary(side: Side, fld: str, ncomp: int, d: int, gamma: list | None) -> tuple:
    """(held pieces, each with its data "g" and "data_id"; natural names; unstated names; how the data are read; why
    not; the notes on the pieces left natural, in the words the boundary check said before 7 Nov 2026; the names of
    the pieces that lie on the interface) of a field: THE HELD BOUNDARY, the declared outer boundary less the
    interface (the facets on Gamma, left out by the boundary check) and less the pieces stated natural (null in the
    per-piece data of the field's one key, outer, T_outer or u_outer; batch 10M item 6, 12 Nov 2026: held or natural
    comes from those data alone, and a served contract's full_outer_dirichlet, false for the pieces that meet the
    interface's rim, is read no more). A piece the per-piece data do not name has no stated data (unstated)."""
    pieces, why = outer_pieces(side, d)
    if pieces is None:
        return None, [], [], "", why, "", []
    data, how = _outer_data(side, fld, ncomp, d)
    g_all, per = data.get("*"), data.get("*per-face*")
    tol = _side_tol(side)
    # A PIECE THAT LIES ON THE INTERFACE (its ends and its middle on a declared piece of Gamma) is interface, not
    # held boundary; a piece that Gamma covers in part stays held, its facets on Gamma left out one by one
    from core.interface_refinement import _on_piece
    on_gamma = [pc["name"] for pc in pieces if gamma and all(
        any(bool(_on_piece(np.asarray(pt, float)[None, :], g, tol)[0]) for g in gamma)
        for pt in list(_piece_ends(pc)) + [_piece_midpoint(pc)])]
    raw, key = _per_face_declaration(side, fld, ncomp)
    natural = [pc["name"] for pc in pieces if pc["name"] not in on_gamma and raw is not None and pc["name"] in raw
               and raw[pc["name"]] is None]
    notes = [f"natural faces stated in config.json {key}: {', '.join(natural)}"] if natural else []
    held, unstated = [], []
    for pc in pieces:
        if pc["name"] in natural or pc["name"] in on_gamma:
            continue
        g = g_all if g_all is not None else (per or {}).get(pc["name"])
        if g is None:
            unstated.append(pc["name"])
            continue
        held.append({**pc, "g": g, "data_id": "*" if g_all is not None else pc["name"]})
    return held, natural, unstated, how, "", "; ".join(notes), on_gamma


def _domain_word(side: Side) -> str:
    """What the side's declared domain is called in the boundary check's words: its box, or its outer boundary (a
    disk, regions or a boundary of pieces)."""
    cfg = side.cfg
    if (cfg.get("radius") is not None and cfg.get("center") is not None) or cfg.get("regions") \
            or cfg.get("boundary") is not None:
        return "outer boundary"
    return "box"


# ── THE PRESSURE'S GAUGE (batch 10K item 1, decision 12.8.18 of 8 Nov 2026) ─────────────────────────────────────────
#
# The pressure of an incompressible flow enters the Stokes and Navier-Stokes equations only through its gradient (and
# the continuity equation not at all), so the equations with Dirichlet data for the velocity on the whole boundary fix
# it only up to an additive constant: the constants are the kernel of the gradient, and the pressure space is
# L2(Omega)/R, or L2_0(Omega) = {q : int_Omega q = 0} (Girault & Raviart 1986, Finite Element Methods for Navier-Stokes
# Equations, ch. I, sec. 5; Brezzi & Fortin 1991, sec. VI.1). A condition of the declared problem fixes the constant
# where the velocity holds no Dirichlet data on a piece of the boundary (an outflow or a traction, where the pressure
# enters the natural condition sigma(u, p) n = g), or a declared gauge fixes it. Where nothing fixes it, a correct
# result may carry any constant on each level, and a check that compares the levels' pressures as written reads that
# constant as an error: measured by 10I on SK1 and NG2 (scratchpad/b10i/item5), a correct velocity with its pressure
# plus a different constant on each level failed the pressure's convergence check, while the zero-mean pressure and the
# pressure pinned at a corner passed. DECLARED, NEVER INFERRED: the catalogue reads the gauge config.json states, and
# reads a pressure modulo constants only where the declared problem fixes it only up to one.

# THE GAUGES A PROBLEM FILE MAY DECLARE (config.json "pressure_gauge"), each with the condition it states
PRESSURE_GAUGES = {"zero_mean": "the integral of the pressure over the domain is zero"}


def pressure_gauge(side: Side, fld: str, d: int) -> tuple:
    """(gauge, why): HOW THE CATALOGUE READS A FIELD'S VALUE ON EACH LEVEL where the declared problem fixes it only up
    to an additive constant (see above). The field is a pressure of a mixed problem where its declared equation gives it
    the momentum equation with the pressure (_declared_kind "pressure_momentum": the pressure of a stokes, navier_stokes
    or near_incompressible side).
      ("zero_mean", why)  config.json "pressure_gauge": "zero_mean" (PRESSURE_GAUGES): each level's pressure is read in
                          that gauge, p_h - c_h with c_h = |Omega_h|^-1 int p_h over the level's own cells
                          (gauge_constant);
      ("constants", why)  no gauge declared; the pressure of an incompressible flow (stokes, navier_stokes) whose
                          declared problem holds the velocity's stated Dirichlet data on every piece of its declared
                          outer boundary and has no interface (a side judged alone, as the boundary check reads it):
                          the problem fixes the pressure only up to a constant, and each level's pressure is read
                          modulo constants by the same subtraction (on the points every level shares, the change of
                          two zero-mean fields is the change itself less its mean, which is the norm of L2/R:
                          ||q||_(L2/R) = min_c ||q - c|| = ||q - mean(q)||);
      ("", why or "")     the field as written: no pressure of a mixed problem; or one whose declared problem fixes it
                          (the constitutive law of a near-incompressible material, p = -lambda div u; a piece of the
                          boundary where the velocity holds no stated Dirichlet data: an outflow or a traction; an
                          interface, whose transmission conditions the side's declaration does not state); or a side
                          whose declared domain or boundary data cannot be read (nothing is inferred);
      (None, why)         a declared gauge the catalogue does not read.
    The solve check reads every field as written: it judges that the solve wrote finite values that are not all zero,
    which is a property of the file."""
    if not _is_pressure(side, fld):                 # the pressure by the declared equation's unknowns
        return "", ""
    decl = side.cfg.get("pressure_gauge")
    if decl not in (None, ""):
        g = str(decl).strip().lower() if isinstance(decl, str) else None
        if g not in PRESSURE_GAUGES:
            return None, (f"its config.json declares \"pressure_gauge\": {json.dumps(decl)[:60]}, which the catalogue "
                          f"does not read (it reads " + ", ".join(f"\"{k}\": {v}" for k, v in PRESSURE_GAUGES.items())
                          + ")")
        return g, (f"the pressure in its declared gauge, config.json \"pressure_gauge\": \"{g}\" "
                   f"({PRESSURE_GAUGES[g]}): each level's pressure less its mean over the level's own cells")
    eq = str(side.cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if eq not in ("stokes", "navier_stokes"):
        return "", ""                    # a near-incompressible pressure is fixed by its material, p = -lambda div u
    if not side.alone:
        return "", ""                    # its interface's transmission conditions are no data it states
    head = side.dumps[max(side.dumps)][0] if side.dumps else []
    flds = CF.fields_of(head) if head else {}
    vel = next((f for f in ("u", "v") if len(flds.get(f) or []) == d), None)
    if vel is None:
        return "", ""
    held, natural, unstated, _how, why, _notes, _on = held_boundary(side, vel, d, d, [])
    if held is None or why or natural or unstated or not held:
        return "", ""
    return "constants", (f"the pressure modulo constants: its declared problem holds the velocity's Dirichlet data on "
                         f"its whole {_domain_word(side)} ({', '.join(str(pc['name']) for pc in held)}), with no "
                         f"outflow and no interface, and declares no gauge (config.json \"pressure_gauge\"), so it "
                         f"fixes the pressure only up to an additive constant; each level's pressure less its mean "
                         f"over the level's own cells")


def gauge_constant(side: Side, level: int, fld: str) -> float:
    """c_h = |Omega_h|^-1 int_(Omega_h) p_h: THE MEAN OF A LEVEL'S FIELD over the level's own declared cells, 1^T M p /
    1^T M 1 with M the consistent mass matrix of the cells (_mass_of; exact for the field's own element, and for a
    degree-0 level the cells' measures). CellsUndeclared (a ValueError) where the level declares no cells."""
    memo = side.__dict__.setdefault("_gauge_memo", {})
    key = (level, fld)
    if key not in memo:
        head, rows = side.dumps[level]
        X = _coords(head, rows)
        M = _mass_of(side, level, X)
        p = np.asarray(rows[:, CF.fields_of(head)[fld][0]], float)
        one = np.ones(M.shape[0])
        memo[key] = float(one @ (M @ p)) / float(one @ (M @ one))
    return memo[key]


def _gauged_norm(side: Side, level: int, fld: str, c: float) -> float | None:
    """||p_h - c|| over the level's own cells (interface_stats.norm with their mass matrix, as domain_norms): the
    field's own domain norm in its gauge, the scale its level change's zero floor is taken against; None where the
    level declares no cells."""
    from tools.interface_stats import norm
    head, rows = side.dumps[level]
    try:
        return norm(np.asarray(rows[:, CF.fields_of(head)[fld]], float) - c,
                    mass=_mass_of(side, level, _coords(head, rows)))
    except ValueError:
        return None


def boundary_check(side: Side, levels: list[int], fld: str, cols: list[int]) -> C.Check:
    """THE BOUNDARY CHECK ON EVERY DECLARED DOMAIN (7 Nov 2026): the field takes its stated Dirichlet data g on its
    held boundary (held_boundary: the declared outer boundary less the interface and the pieces stated natural). Its
    facets are the boundary facets of each level's declared cells whose vertices lie on a held piece, found at the
    coordinate identity by core.interface_refinement.interface_cells (the facets on the declared interface left out),
    and the departure ||u_h - g|| over them, relative to ||g|| (where g is zero, to the field's norm over its domain: a
    declared normalisation), is integrated on those facets by their (k+2)-point Gauss rule (core.interface_refinement.
    on_own_cells; exact for a polynomial g of degree up to k + 1 on straight facets; on an arc integrated along the
    arc's normal lines at the chord points, as the interface is read, and not exactly). The floor of each level is the
    precision its own file states (its printing, below); the finest level is judged against its own floor (math review
    of 7 Nov 2026, 5(ii): until then the largest over the levels). HELD VALUES ARE IMPOSED VALUES (decision of 7 Nov
    2026, batch 10F item 6): a held value that a solve computes instead carries that solve's rounding, which has no
    a-priori bound for a direct solve (vv_standards.declared_solve_bound), so the floor holds no solve term and the
    remedy names such values (_boundary_remedy). A field whose declared equation gives it no
    Dirichlet data (the pressure of a mixed problem) has no held boundary: NOT_APPLICABLE. Judged by
    core.consistency.boundary."""
    from core import interface_refinement as IR
    from tools.interface_stats import is_zero, norm as _nrm, relative_to_reference
    subj = _subject(side.name, fld)
    op = side.op or {}
    if op.get("dsmc"):
        return C.Check("boundary", subj, C.NOT_CHECKABLE, "its operator (a particle side) has no finite-element field "
                       "on a boundary")
    if not levels:
        return C.Check("boundary", subj, C.NOT_CHECKABLE, "no level holds its field")
    if any(k in side.vertices for k in levels):
        from core.declared_cells import P0_SAYS
        return C.Check("boundary", subj, C.NOT_CHECKABLE, f"its levels are of degree 0, and {P0_SAYS}: it holds no "
                       f"value on the boundary to compare with the boundary data")
    d = _coords(*side.dumps[levels[0]]).shape[1]
    ncomp = len(cols)
    word = "edge" if d == 2 else "face"
    kind, _kwhy = _declared_kind(side, fld, ncomp, d)
    if kind == "pressure_momentum":
        return C.Check("boundary", subj, C.NOT_APPLICABLE, f"its declared equation "
                       f"({side.cfg.get('equation')}) gives the pressure {fld} no Dirichlet data: it has no held "
                       f"boundary")
    gamma = []
    if not side.alone:
        gamma, gwhy = _gamma_pieces(side, levels[-1])
        if gamma is None:
            return C.Check("boundary", subj, C.NOT_CHECKABLE, f"its held boundary is its outer boundary less its "
                           f"interface, and {gwhy}")
    held, natural, unstated, how, why, notes, on_gamma = held_boundary(side, fld, ncomp, d, gamma)
    if held is None:
        return C.Check("boundary", subj, C.NOT_CHECKABLE, f"its outer boundary cannot be told: {why}")
    if not held and not unstated:
        # every piece of its outer boundary is interface or natural: no Dirichlet data to judge
        said = ([f"its interface lies along {', '.join(on_gamma)}"] if on_gamma else []) + ([notes] if notes else [])
        return C.Check("boundary", subj, C.NOT_APPLICABLE, f"no {word} of its {_domain_word(side)} is held: "
                       + " and ".join(said))
    data, _how = _outer_data(side, fld, ncomp, d)
    if data.get("*") is None and data.get("*per-face*") is None:
        # NOT STATED: values that are not stated cannot be judged (no value is assumed for them)
        return C.Check("boundary", subj, C.NOT_CHECKABLE, f"its Dirichlet data are not stated: {how}; values that "
                       f"are not stated are not judged (state them in config.json)")
    if not held:
        return C.Check("boundary", subj, C.NOT_CHECKABLE, f"no held {word} has stated Dirichlet data "
                       f"({', '.join(unstated)}); values that are not stated are not judged")
    tol = _side_tol(side)
    vals, precs, whys = [], [], []
    worst = None
    partial = False                     # a held piece that the interface covers in part (its facets there left out)
    for k in levels:
        head, rows = side.dumps[k]
        X = _coords(head, rows)
        U = rows[:, cols].reshape(len(rows), -1)
        try:
            cells, deg = level_cells(side, k)
        except ValueError as exc:
            vals.append(None)
            whys.append(f"level {k}: {exc}")
            continue
        S, swhy = IR.interface_cells(X, cells, deg, held, tol, name=f"side {side.name}", exclude=gamma)
        if S is None:
            vals.append(None)
            whys.append(f"level {k}: no boundary facet of its declared cells lies on its held boundary")
            continue
        try:
            ref, PHI = IR.on_own_cells(S)
        except ValueError as exc:
            vals.append(None)
            whys.append(f"level {k}: {exc}")
            continue
        W = ref.W
        Ub = IR.nodal_on_facets(PHI, U)                                         # the trace on the held facets
        Ua = IR.nodal_on_facets(PHI, U, absolute=True)
        P = ref.P
        G = np.zeros_like(Ub)
        piece_of = np.asarray(S.piece, int)[np.asarray(ref.fa, int)]
        for i in sorted(set(piece_of.tolist())):
            sel = piece_of == i
            G[sel] = np.asarray(S.pieces[i]["g"](P[sel]), float).reshape(int(sel.sum()), -1)
        try:
            dom = _nrm(U, mass=_mass_of(side, k, X))
        except ValueError:
            dom = None
        rel = relative_to_reference(Ub, G, W, field_norm=dom, own_norm=dom)
        vals.append(rel)
        if rel is None:
            whys.append(f"level {k}: the departure is undefined (its data and the field are zero in floating point)")
            continue
        gn = _nrm(G, W)
        den = dom if is_zero(gn, dom) else gn
        # THE PRECISION THE FILE STATES (batch 10, item 8, as every floor of printed numbers): a value printed to nd
        # significant digits and summed over its facet's nodes in double precision carries at most e = hu +
        # gamma_n of itself (_eps_of), so the trace carries at most e sum_a |phi_a| |u_a| (Ua); the facets' printed
        # nodes move the point x(r) of a reference point along axis c by at most e sum_a |phi_a| |X_a,c|, and g there
        # by sum_c |d g / d x_c| times that (the slope by a forward difference of step sqrt(machine epsilon) x the
        # extent), point by point. The departure the file itself can carry, in the same relative norm.
        e_b = _eps_of(_dump_file(side, k), max(len(c) for c in S.facets), side, basis=_keys_basis(S.fkeys))
        dx = math.sqrt(np.finfo(float).eps) * (_extent(side) or 1.0)
        gterm = np.zeros(len(P))
        for a in range(d):
            Pd = P.copy()
            Pd[:, a] += dx
            Gd = np.zeros_like(G)
            for i in sorted(set(piece_of.tolist())):
                sel = piece_of == i
                Gd[sel] = np.asarray(S.pieces[i]["g"](Pd[sel]), float).reshape(int(sel.sum()), -1)
            xb = IR.nodal_on_facets(PHI, np.abs(X[:, a]), absolute=True)[:, 0]        # sum_a |phi_a| |X_a,c|
            gterm = gterm + np.linalg.norm(Gd - G, axis=1) / dx * e_b * xb
        precs.append((e_b * _nrm(Ua, W) + _nrm(gterm, W)) / den)
        diffs = np.linalg.norm(Ub - G, axis=1)
        w = int(np.argmax(diffs))
        fa = np.asarray(ref.fa, int)
        fw = int(fa[w])
        verts = [int(n) for n in np.asarray(S.facets[fw], int)[:IR._VERTICES[S.fkeys[fw]]]]
        on_g = [n for n in verts if any(bool(IR._on_piece(S.X[n:n + 1], g, tol)[0]) for g in gamma)]
        # where its facet meets the interface, the node there (the end node a loop that skips the interface column
        # leaves free); else the point of the largest departure. THE REST OF ITS PIECE (the facets of the same piece
        # off that node): held to the file's precision, the departure is a lone free node; otherwise the piece
        # itself departs
        lone = False
        if on_g:
            touch = np.array([on_g[0] in set(int(n) for n in f) for f in S.facets], bool)[fa]
            rest = (piece_of == piece_of[w]) & ~touch
            lone = bool(rest.any()) and float(diffs[rest].max()) / den <= precs[-1]
        worst = (k, S.X[on_g[0]] if on_g else P[w], bool(on_g), lone, float(diffs[w]),
                 float(np.max(np.linalg.norm(U, axis=1))) if len(U) else 0.0, _departing_nodes(S, U, e_b, dx, d))
        if k == levels[-1] and gamma:
            S_all, _w = IR.interface_cells(X, cells, deg, held, tol)
            partial = S_all is not None and len(S_all.facets) > len(S.facets)
    if any(v is None for v in vals):
        return C.Check("boundary", subj, C.NOT_CHECKABLE, "the departure from the stated data could not be read: "
                       + "; ".join(whys)[:400], {"values": vals})
    weak = _weakly_imposed(side)
    # THE FLOOR OF EACH LEVEL, the precision its own file states; the finest level judged against its own
    c = C.boundary(subj, vals, precision=precs if len(precs) == len(vals) else (precs[-1] if precs else 0.0),
                   rate=_orders(side, fld), h=[side.h.get(k) for k in levels], weak=weak,
                   rate_why=_orders_why(side, fld))
    pieces_said = ", ".join(dict.fromkeys(str(pc["name"]) for pc in held))      # in the declared order
    c.reason += (f" ({word}s {pieces_said}; data {how}" + (f"; {notes}" if notes else "")
                 + ("; less the interface where it lies on them" if partial else "") + ")")
    if unstated and c.status in (C.PASS, C.NOT_APPLICABLE):
        c.status = C.NOT_CHECKABLE
        c.reason = (f"the {word}s {', '.join(unstated)} are held but their Dirichlet data are not stated, so their "
                    f"values cannot be judged (values that are not stated are not judged); on the stated "
                    f"{word}s: " + c.reason)
    if worst is not None and (c.status == C.FAIL or open_at_one_level(c)):
        c.numbers["remedy"] = _boundary_remedy(side, worst, on_gamma)
    return c


def _weakly_imposed(side: Side) -> bool:
    """The side imposes its Dirichlet data weakly (a symmetric interior-penalty element, or config.json
    "dirichlet": "weak"): its boundary values approach the data at their own rate."""
    el = str(side.cfg.get("element") or "").upper()
    return ("SIPG" in el or str(side.cfg.get("dirichlet") or "").lower() == "weak"
            or "interior-penalty" in str(side.elem.get("how") or ""))


# A SETTING that decides only which guidance the boundary check's remedy shows, never a verdict: a departure at most
# the square root of the unit roundoff times the field's largest value (half the digits a double carries) is said to
# be the round-off a linear solve leaves on held values it computed rather than imposed (7 Nov 2026, item 6: DUNE's
# direct solve left 3e-17 to 1.1e-16 on held values that are 0, 1e-12 to 4e-12 of max |u|)
ROUNDOFF_REMEDY = math.sqrt(2.0 ** -53)


def _piece_at(pc: dict) -> str:
    """Where a held piece lies, in its declared coordinates ('y = 1.25' for a box's edge or face), or ''."""
    try:
        if pc.get("kind") == "segment":
            p0, p1 = np.asarray(pc["p0"], float), np.asarray(pc["p1"], float)
            fixed = [a for a in range(len(p0)) if p0[a] == p1[a]]
            return f"{'xyz'[fixed[0]]} = {p0[fixed[0]]:.4g}" if len(fixed) == 1 else ""
        if pc.get("kind") in ("rect", "plane"):
            return f"{'xyz'[int(pc['axis'])]} = {float(pc['value']):.4g}"
    except (KeyError, IndexError, TypeError, ValueError):
        return ""
    return ""


def _departing_nodes(S, U, e: float, dx: float, d: int) -> list:
    """[(piece name, where it lies, the nodes that depart, the nodes on it)] of each held piece of the level, in their
    order: the nodes of the piece's held facets (interface_cells: those on the interface left out) whose value departs
    from the piece's data g by more than the printing of the file carries there, e (|u_a| + sum_c |dg/dx_c| |x_a,c|)
    (the boundary check's own floor, node by node: the file's relative precision e, the slope of g by its forward
    difference of step dx), and by more than zero in floating point, REL_FLOOR times the field's largest value (the
    check's zero floor, tools.interface_stats.REL_FLOOR, on the field's scale). Said beside the largest departure
    (_boundary_remedy): a held edge none of whose interior nodes holds its datum (measured: 23 of the 25 nodes of a box's
    top edge at the finest level, its two corners held, every other edge exact) reads as one point otherwise."""
    from tools.interface_stats import REL_FLOOR
    out = []
    try:
        piece = np.asarray(S.piece, int)
        X = np.asarray(S.X, float)
        U = np.asarray(U, float).reshape(len(X), -1)
        zero = REL_FLOOR * (float(np.max(np.linalg.norm(U, axis=1))) if len(U) else 0.0)
        for i, pc in enumerate(S.pieces or []):
            fs = np.flatnonzero(piece == i)
            if not len(fs) or "g" not in pc:
                continue
            nodes = sorted({int(n) for f in fs for n in np.asarray(S.facets[f], int)})
            Xn, Un = X[nodes], U[nodes]
            G = np.asarray(pc["g"](Xn), float).reshape(len(nodes), -1)
            slope = np.zeros(len(nodes))
            for a in range(d):
                Xd = Xn.copy()
                Xd[:, a] += dx
                Gd = np.asarray(pc["g"](Xd), float).reshape(len(nodes), -1)
                slope += np.linalg.norm(Gd - G, axis=1) / dx * np.abs(Xn[:, a])
            dep = np.linalg.norm(Un - G, axis=1)
            floor = np.maximum(e * (np.linalg.norm(Un, axis=1) + slope), zero)
            out.append((str(pc.get("name", i)), _piece_at(pc), int(np.sum(dep > floor)), len(nodes)))
    except Exception:                                        # noqa: BLE001  (a count is said, never a verdict)
        return []
    return out


def _departing_said(k, counts, word: str) -> str:
    """The departing nodes of each held piece at level k (_departing_nodes) in a sentence, '' where none were counted."""
    if not counts:
        return ""
    dep = [f"{n} of the {m} on {name}" + (f" ({at})" if at else "") for name, at, n, m in counts if n]
    none = [name + (f" ({at})" if at else "") for name, at, n, _m in counts if not n]
    if not dep:
        return ""
    return (f"At level {k}, the nodes of the held {word}s whose values depart from the stated data beyond their "
            f"printed digits and round-off: "
            + "; ".join(dep) + (f"; none on {', '.join(none)}" if none else "") + ".")


def _boundary_remedy(side: Side, worst, on_gamma: list) -> str:
    """Where a side's field departs most from its boundary data, and what that points at: the guidance of the two
    rules the boundary check replaced, each where its case is -- the free interface end (a lone node where the
    DECLARED interface meets a piece whose other facets hold their data) and the outer value (with, for a side that
    states nothing about the pieces its interface ends on, how to state them natural) -- and, where the departure is
    of the size of a linear solve's round-off (ROUNDOFF_REMEDY), held values that came out of the solve rather than
    being imposed (held values are imposed values: the floor holds the printing of the held values, no solve's
    rounding, which has no a-priori bound for a direct solve, vv_standards.declared_solve_bound). Each says, as
    measured, how many nodes of each held piece depart at that level (_departing_nodes; one rule for every code), and
    the outer value's guidance says what a node no condition holds takes: the value the solve gives it, not the data
    (measured on a recorded 4C run: its deck's Dirichlet node list named the top edge's ids wrongly, and the 23 nodes
    between the top corners came out natural)."""
    k, point, at_end, lone, dep, umax, counts = (tuple(worst) + (None, None, None))[:7]   # (dep, umax: the largest
    point = np.asarray(point, float)                                  # departure and the field's largest value; counts:
    word = "edge" if len(point) == 2 else "face"                      # the departing nodes per held piece)
    said = _departing_said(k, counts, word)
    where = f"Its largest departure at level {k} is at ({', '.join(f'{v:.4g}' for v in point)})"
    if dep is not None and umax and umax > 0.0 and dep <= ROUNDOFF_REMEDY * umax:
        return (f"{where}: {dep:.2g}, {dep / umax:.2g} of the field's largest value ({umax:.4g}), the size of the "
                f"round-off a linear solve leaves, and it does not fall with refinement: the held values came out of "
                f"the solve rather than being imposed. " + (f"{said} " if said else "")
                + f"A held value is its datum to the last digit only where the "
                f"solve does not compute it: set each held row to the identity and zero each held column, after "
                f"subtracting that column times its datum from the right-hand side (the lifting), or condense the "
                f"held unknowns out of the system and write their data into the field.")
    if at_end and lone:
        return (f"{where}, where the interface meets an edge it holds. " + (f"{said} " if said else "")
                + f"An edge that is held is held end to end: a "
                f"loop over the edge's nodes that skips the interface column leaves exactly this node free, and the "
                f"boundary condition at that node is not the problem's.")
    per_piece = any(isinstance(v, dict) for q, v in side.cfg.items() if q == "outer" or q.endswith("_outer"))
    how = ("" if per_piece or not on_gamma else
           " If your problem leaves the two edges the interface ends on natural (zero flux), its outer data state "
           "them so, per piece (null for a natural piece, in \"outer\", \"T_outer\" or \"u_outer\"), and this "
           "check judges only " + ("the edge opposite the interface." if len(on_gamma) == 1
                                   and _domain_word(side) == "box" else "the other edges."))
    return (f"{where}. " + (f"{said} " if said else "") + f"A held node carries its value to round-off, and a weakly "
            f"imposed one comes closer at a trace's rate as the mesh refines; a departure that does neither is a value "
            f"this side put on its boundary, or a node no condition holds, which takes the value the solve gives it "
            f"under the natural condition, not the stated data. It solves the same interior equation, so the equation "
            f"check cannot see it. Check which nodes your participant writes values into, and which nodes its "
            f"Dirichlet set lists: every node of each held {word}, both ends included (a deck's node list, a loop's "
            f"bounds)." + how)


def _isolated(name: str, subject: str, fn, *args, **kw) -> list:
    """ONE FAILING COMPUTATION MAKES ONE CHECK NOT_CHECKABLE (A2, development round 2, 17 Nov 2026; fault isolation):
    the checks `fn` returns (one Check or a list of them), or, where it raises, one NOT_CHECKABLE check `name` on
    `subject` naming the exception -- a defect in the check, not a verdict on the result -- while every other check
    still runs. Measured until then: the printing floor of one convergence check raised on a slab's cells (a singular
    Jacobian), the whole catalogue stopped, and the audit said that no dump had been read."""
    try:
        got = fn(*args, **kw)
    except Exception as exc:                                 # noqa: BLE001
        return [C.Check(name, subject, C.NOT_CHECKABLE, f"it could not be computed ({type(exc).__name__}: "
                        f"{str(exc)[:160]}): a defect in this check, not a verdict on the result")]
    return list(got) if isinstance(got, (list, tuple)) else [got]


# ── A CONTRADICTED PRINT PRECISION WITHHOLDS A PASS, NEVER A FAILURE THAT HOLDS UNDER BOTH READINGS (3 Dec 2026) ────
#
# A side's print digits set the floor of every statistic a check measures on its files (_eps_of: half a unit of the
# printing, below which a level change, a residual or a departure is the files' printing and no property of the field)
# and its coordinate identity (_side_tol). Where the digits config.json declares and the digits its files carry are two
# numbers (declaration_contradictions; for a file it hands in, _digits_short), each check has two floors and openPASO
# prefers neither: a check that does not fail under each of them stays NOT_CHECKABLE, in the words it had. A check that
# FAILS under each of them is decided by neither statement: it is reported as that check's failure, as it reads at the
# declared digits, with the contradiction named beside it.
# ONE RULE FOR EVERY CHECK THE CONTRADICTION WITHHOLDS (the convergence, weak-form, boundary and slab checks of the
# side, its hand-in checks, the interface checks of its result) and for one side and several: the readings are the
# declared digits and every number of digits a contradicting file is said to carry (carried_digits: the numbers of the
# contradiction's own sentence); the side is read from its files again under each (sides_read_at: its cells, its mesh
# sizes and its coordinate identity are that reading's), and the same check is made on each. It holds only where the
# print digits are the side's one undetermined statement (digits_readings): beside a problem file config.json does not
# state unchanged, or another contradicted declaration, more than the precision is open, and every check stays
# withheld. No number of its own.
# Measured, development round 11 (330 runs): where config.json's print_digits contradicted the digits a dump carries,
# every check of the field said NOT CHECKED; in five runs graded wrong that was the reply at the last hand-in or on the
# final files (declared against carried: 15/16, 17/16, 12/16, 12/16, 16/17), and in one of them the momentum equation's
# backward error does not fall (1.56e-05 at level 2, 1.93e-05 at level 3), which no reading of the sixteenth or
# seventeenth digit decides; the run mended its declaration and handed in without an audit of the mended state.

def digits_readings(side: Side, levels) -> tuple:
    """([the declared digits, then each number of digits its contradicting files carry], the contradiction in
    declaration_contradictions' words) WHERE THE SIDE'S PRINT DIGITS ARE ITS ONE UNDETERMINED STATEMENT over `levels`
    (the rule above): its problem is determined (no problem_why, no problem_forms_why) and the one declaration
    contradicted is print_digits, by its files (_digits_files). ([], "") otherwise, and for a side that is itself one
    reading or was not read by read_sides (nothing says how to read it again)."""
    if side.reading is not None or not side.read_as or side.problem_why:
        return [], ""
    levels = [k for k in (levels or []) if k in side.dumps]
    try:
        if problem_forms_why(side.cfg):
            return [], ""
        contradicted = declaration_contradictions(side, levels)
    except Exception:                                        # noqa: BLE001
        return [], ""
    pd = side.cfg.get("print_digits")
    nd = FULL_PRECISION_DIGITS if pd in (None, "") else _digits_number(pd)
    if len(contradicted) != 1 or nd is None:
        return [], ""
    carried = sorted({d for q in _digits_files(side, levels) for d in carried_digits(q, nd)}, reverse=True)
    if not carried:
        return [], ""                                        # the one contradiction is another declaration's
    return [nd] + carried, f"its declaration is contradicted: {contradicted[0]}"


def sides_read_at(sides: list, digits: dict) -> list | None:
    """THE SIDES READ AGAIN FROM THEIR FILES, each side of `digits` ({id(side): digits}) with that number as its print
    digits (read_sides' `readings`: one reading of a contradicted declaration), the others as they declare: read as
    read_sides read them (Side.read_as: the result's folder, the side folders read together, the cutoff), in the
    order of `sides`, each with what its caller set on it after the read (whether it is the result's only code).
    None where they were not read together or cannot be read so."""
    if not sides or any(not s.read_as for s in sides) or any(s.read_as != sides[0].read_as for s in sides):
        return None
    work, dirs, since = sides[0].read_as

    def at(q) -> str:
        return str(Path(q).resolve())
    try:
        got = read_sides(work, list(dirs), since=since,
                         readings={at(s.dir): int(digits[id(s)]) for s in sides if id(s) in digits})
    except Exception:                                        # noqa: BLE001
        return None
    out = []
    for s in sides:
        r = next((x for x in got if at(x.dir) == at(s.dir)), None)
        if r is None:
            return None
        r.alone = s.alone
        out.append(r)
    return out


def _digits_said(readings) -> str:
    """The readings of a side's print digits in words: '17 and 16', '12, 16 and 17'."""
    ds = [str(int(d)) for d in readings]
    return ds[0] if len(ds) == 1 else ", ".join(ds[:-1]) + " and " + ds[-1]


def failing_under_every_reading(sides: list, levels, fn, readings: list | None = None, named: bool = False):
    """THE RULE ABOVE, for the checks `fn` makes: None where it does not apply -- the print digits are not the one
    undetermined statement of every side of `sides` (digits_readings; `readings`, where given, is each side's
    (readings, contradiction) from the caller, hand_in_checks), or a reading cannot be read -- else (first, held):
    `first` the checks `fn` gives with every side at its declared digits, `held` those of them that FAIL under every
    combination of the sides' readings, each as it reads at the declared digits with the contradiction named beside
    it (numbers["digits_readings"]: each side's readings), by its side where `named` (a check of several sides, the
    interface's) or several sides are contradicted. `fn({id(side): the side read at one reading})` -> [Check] for one
    combination (sides_read_at). A check is the same one under two readings where its name, its subject and its
    equation are, in its order among those."""
    import itertools
    per_side = list(readings) if readings is not None else [digits_readings(s, levels) for s in sides]
    if not sides or len(per_side) != len(sides) or any(not r for r, _c in per_side):
        return None
    got = []
    for combo in itertools.product(*[r for r, _c in per_side]):
        read = sides_read_at(sides, {id(s): d for s, d in zip(sides, combo)})
        if read is None:
            return None
        try:
            got.append(list(fn({id(s): r for s, r in zip(sides, read)})))
        except Exception:                                    # noqa: BLE001
            return None
        if not any(c.status == C.FAIL for c in got[0]):
            return got[0], []                                # (no check fails at the declared digits: none is held)

    def key(c) -> tuple:
        return (c.name, c.subject, str((c.numbers or {}).get("equation") or ""))

    def keyed(checks) -> dict:
        by: dict = {}
        for c in checks:
            by.setdefault(key(c), []).append(c)
        return by
    first, others = got[0], [keyed(g) for g in got[1:]]
    one = len(sides) == 1 and not named
    beside = "; ".join((c if one else f"side {s.name}: {c}") for s, (_r, c) in zip(sides, per_side))
    digits = "; ".join((_digits_said(r) if one else f"side {s.name}: {_digits_said(r)}")
                       for s, (r, _c) in zip(sides, per_side))
    held, seen = [], {}
    for c in first:
        j = seen.get(key(c), 0)                              # its place among the checks of its name, subject, equation
        seen[key(c)] = j + 1
        if c.status == C.FAIL and all(len(o.get(key(c), [])) > j and o[key(c)][j].status == C.FAIL for o in others):
            held.append(C.Check(c.name, c.subject, C.FAIL, (
                f"{c.reason}; beside it, {beside}; this check fails with the declared digits and with the digits "
                f"the files carry ({digits}), so the contradiction does not decide it"),
                {**(c.numbers or {}), "digits_readings": {s.name: list(r) for s, (r, _c) in zip(sides, per_side)}}))
    return first, held


def with_held(today: list, found, covers=None) -> list:
    """`today`, the checks as a contradiction withholds them (NOT_CHECKABLE, in the words they had), with the failures
    that hold under every reading (`found`: failing_under_every_reading's (first, held), or None) said before the
    withheld check that covers them; a withheld check every one of whose covered checks is such a failure is left
    out (nothing of it stays withheld), and a check of `today` that is judged stays as it is. `covers(t, c)`: whether
    the withheld check t stands for the check c of a reading; by default the same check name, and c's subject t's own
    or a part of it (a field's check for itself; a family of files for each of its fields)."""
    if not found:
        return list(today)
    first, held = found
    if covers is None:
        def covers(t, c) -> bool:
            return c.name == t.name and (c.subject == t.subject or c.subject.startswith(t.subject + ", "))
    out, said = [], set()
    for t in today:
        if t.status != C.NOT_CHECKABLE:
            out.append(t)
            continue
        mine = [c for c in first if covers(t, c)]
        mine_held = [h for h in held if covers(t, h)]
        for h in mine_held:
            if id(h) not in said:
                said.add(id(h))
                out.append(h)
        if not mine or len(mine_held) < len(mine):
            out.append(t)
    return out


def side_checks(side: Side, levels: list[int], work: Path,
                data_zero: bool = False) -> tuple[list[C.Check], list[str]]:
    """solve (every level), convergence, weak_form and boundary (over the levels) for every field of the side, and the
    slab check where its dumps are a one-layer slab read at its bottom face (slab_reading);
    `data_zero`: every declared datum of the result is zero (the solve check is then NOT_APPLICABLE). A side whose
    problem or declaration is not determined (undetermined_why: its config.json and its problem file differ, or a
    declaration its files or another declaration contradict, such as an element that is not the element of its cells)
    has its convergence, weak-form and boundary checks NOT_CHECKABLE with that reason, as each judges the field against
    what is not determined (batch 10M, 12 Nov 2026); its solve checks judge only the solve. Where its print digits
    alone are contradicted, a check that fails under every reading of them is said as failing, the contradiction beside
    it (failing_under_every_reading, with_held)."""
    checks, subjects = [], []
    if not levels:
        return checks, subjects
    head0 = side.dumps[levels[0]][0]
    try:
        undetermined = undetermined_why(side, levels)
    except Exception as exc:                                 # noqa: BLE001
        undetermined = (f"its problem and declarations could not be read ({type(exc).__name__}: {str(exc)[:160]}): a "
                        f"defect in the check, not a verdict on the result")

    def _solve_at(k, fld):
        head, rows = side.dumps[k]
        cc = CF.fields_of(head).get(fld)
        vals = None if cc is None else _field_values(head, rows, cc)
        return _solve(side, f"{_subject(side.name, fld)}, level {k}", None if vals is None else vals.tolist(),
                      None if vals is None else vals[_inside(head, rows)].tolist(),
                      fld=fld, X=_coords(head, rows), data_zero=data_zero, level=k)
    # A FAILURE THAT HOLDS UNDER EVERY READING OF CONTRADICTED PRINT DIGITS IS SAID (failing_under_every_reading): the
    # side's checks made on the side read at each reading; None where more than its print digits is undetermined
    found = failing_under_every_reading(
        [side], levels, lambda read: side_checks(read[id(side)], levels, work, data_zero)[0]) if undetermined else None
    if not undetermined:
        undetermined = next((str(side.cells_why[k]) for k in levels if k not in side.cells
                             and "only as a one-layer slab" in str(side.cells_why.get(k, ""))), "")
    if not undetermined:
        # A DUMP AT THE DEFORMED (CURRENT) COORDINATES (current_coordinates_why): no check judges the field through it
        undetermined = current_coordinates_why(side, levels)
    if not undetermined:
        # A LEVEL'S FILES WRITTEN BY A COUPLING THAT DID NOT CONVERGE (unconverged_why): no check judges the levels as one
        undetermined = unconverged_why(side, levels)
    for fld, cols in CF.fields_of(head0).items():
        subj = _subject(side.name, fld)
        subjects.append(subj)
        for k in levels:
            # EACH CHECK ISOLATED (_isolated, A2): one that raises is NOT_CHECKABLE naming the exception
            checks += _isolated("solve", f"{subj}, level {k}", _solve_at, k, fld)
        slabbed = [k for k in levels if k in side.slab]
        if undetermined:
            # NOTHING DETERMINED TO JUDGE AGAINST: two statements of one datum, and neither is taken (with_held: but
            # for a failure that holds under every reading of contradicted print digits)
            checks += with_held(([C.Check("slab", subj, C.NOT_CHECKABLE, undetermined)] if slabbed else [])
                                + [C.Check(name, subj, C.NOT_CHECKABLE, undetermined)
                                   for name in ("convergence", "weak_form", "boundary")], found)
            continue
        conv = _isolated("convergence", subj, convergence_check, side, levels, fld)[0]
        checks.append(conv)
        # A ONE-LAYER SLAB READ AT ITS BOTTOM FACE (slab_reading, A1): its opposite face agrees within the printing floor
        # and the solve error the passing convergence check of the same field bounds (consistency.slab), so the slab
        # check is made after that check
        if slabbed:
            recs = []
            for k in slabbed:
                try:
                    recs.append(_slab_level(side, k, fld))
                except Exception as exc:                     # noqa: BLE001
                    recs.append({"level": k, "why": f"it could not be computed ({type(exc).__name__}: "
                                                    f"{str(exc)[:120]})"})
            checks += _isolated("slab", subj, C.slab, subj, recs, convergence=conv, levels=levels)
        if len(levels) >= C.MIN_LEVELS:
            # THE CONVERGENCE CHECK OF THE SAME UNKNOWN decides whether the weak-form check's bound is offered (B1)
            checks.extend(_isolated("weak_form", subj, weak_form_check, side, levels, fld, cols, work,
                                    convergence=conv))
        else:
            checks.append(C.Check("weak_form", subj, C.NOT_CHECKABLE,
                                  f"{len(levels)} level(s); the rate needs at least {C.MIN_LEVELS}"))
        checks += _isolated("boundary", subj, boundary_check, side, levels, fld, cols)
    return checks, subjects


def _slab_level(side: Side, k: int, fld: str) -> dict:
    """One level's record of the slab check (consistency.slab) of field `fld`: the opposite face's values against the
    bottom face's, both read on the bottom face's cells by the hand-in check's exact route on a dump's own nodes (both
    nodal fields integrated on the cells by their Gauss rule): {"level", "value": ||top - bottom||_W / S(top,
    bottom), "floor": the two printed fields' floor (e_d ||sum |phi| |V|||_W + e_d ||sum |phi| |U|||_W) / S, e_d the
    half unit of the declared print digits plus the evaluation's rounding (_hand_in_level's), "worst": the largest
    single departure, "dropped"} or {"level", "why"}."""
    from core.declared_cells import Elements
    from tools.interface_stats import field_mismatch, norm, pooled, why_undefined
    rec = side.slab.get(k) or {}
    if rec.get("top") is None:
        return {"level": k, "why": rec.get("top_why") or "its opposite face is not on disk"}
    head, rows = side.dumps[k]
    cols = CF.fields_of(head).get(fld)
    if not cols:
        return {"level": k, "why": f"its dump holds no column of {fld}"}
    cells, degree = level_cells(side, k)
    Xn = level_points(side, k, _coords(head, rows))
    U = rows[:, cols]
    V = np.asarray(rec["top"], float)[:, cols]
    E = Elements(Xn, cells, degree, _digits_declared(side, k))
    Pq, Wq, both, cq, Rq = E.quadrature(np.hstack([V, U]), cells_too=True, refs_too=True)
    Vq, Uq = both[:, :len(cols)], both[:, len(cols):]
    Va = E.absolute_at(V, cq, Rq)[0]
    Ua = E.absolute_at(U, cq, Rq)[0]
    un = domain_norms(side, k, fld)[0]
    m = field_mismatch(Vq, Uq, Wq, field_norm=un)
    S = pooled(Vq, Uq, w=Wq)
    if m is None or not S > 0.0:
        return {"level": k, "why": why_undefined("the slab statistic", S, un)}
    terms = max(len(c) for c in cells)
    e_d = 0.5 * 10.0 ** (1 - declared_print_digits(side.cfg)) + _gamma(terms + _basis_of(cells, Xn.shape[1], degree) + 1)
    dep = np.abs(V - U)
    i, c = np.unravel_index(int(np.argmax(dep)), dep.shape)
    return {"level": k, "value": float(m), "floor": float((e_d * norm(Va, Wq) + e_d * norm(Ua, Wq)) / S),
            "worst": {"at": Xn[i].tolist(), "column": head[cols[c]], "top": float(V[i, c]), "bottom": float(U[i, c])},
            "dropped": rec.get("dropped") or {}, "from": rec.get("from", "")}


def convergence_check(side: Side, levels: list[int], fld: str) -> C.Check:
    """THE CONVERGENCE CHECK of one field of a side over `levels` (one definition: side_checks reports it, and the
    weak-form check of the same field reads it, since its bound presumes the levels converge: weak_form_check). The
    field's level changes at the finest level's Gauss points, every level read by its own cells
    (_convergence_quantity), within the floor of the written values (_printing_floors), judged at the formal order the
    side declares (_orders); a pressure in its gauge (pressure_gauge); NOT_CHECKABLE with the reason where the files
    hold one point set at every level (same_points_why), a ladder mixes cell types, fewer than MIN_LEVELS levels are
    held, or the quantity cannot be read."""
    subj = _subject(side.name, fld)
    _ok, elem_unseen = element_cells_why(side, levels, fld)          # what its cells cannot show of the element
    nodumps = same_points_why(side, levels)
    if nodumps:
        # NO MESH DUMPS (same_points_why): files that hold one point set at every level give no level's mesh size,
        # so no refinement is measured from them (until 15 Nov 2026 this read "the levels do not refine")
        return C.Check("convergence", subj, C.NOT_CHECKABLE, nodumps)
    if len(levels) < C.MIN_LEVELS:
        return C.Check("convergence", subj, C.NOT_CHECKABLE,
                       f"{len(levels)} level(s); a convergence study needs at least {C.MIN_LEVELS}")
    per, where, at = _convergence_quantity(side, levels, fld, located=True)
    mixed = ladder_type_why(side, levels)
    if mixed:
        per, where = None, mixed
    # THE PRESSURE'S GAUGE (pressure_gauge): each level's pressure in the declared gauge, or modulo constants where the
    # declared problem fixes it only up to one; the field as written otherwise
    gauge, gwhy = pressure_gauge(side, fld, _coords(*side.dumps[levels[0]]).shape[1])
    shifts = None
    if per is not None and gauge is None:
        per, where = None, f"its pressure cannot be read in its gauge: {gwhy}"
    elif per is not None and gauge:
        try:
            shifts = [gauge_constant(side, k, fld) for k in levels]
        except ValueError as exc:
            per, where = None, f"{gwhy}, and a level's mean cannot be formed ({exc})"
    if per is None:
        return C.Check("convergence", subj, C.NOT_CHECKABLE, where)
    fo = _orders(side, fld)
    fnorm = domain_norms(side, levels[-1], fld)[0]
    floors = _printing_floors(side, levels, fld, at)                          # of the written values
    if shifts is not None:
        per = ([(np.asarray(v, float) - c_).tolist() for v, c_ in zip(per[0], shifts)], per[1])
        fnorm = _gauged_norm(side, levels[-1], fld, shifts[-1])
    c = C.convergence(subj, [side.h[k] for k in levels],
                      {f"the field at {where}": (per[0], None, True, per[1], fnorm, floors)},
                      formal_order=fo)
    if shifts is not None:
        c.reason += f" ({gwhy})"
        c.numbers["gauge"] = {"gauge": gauge, "level_means": shifts}
    if fo is None and c.status == C.NOT_CHECKABLE:
        c.reason += f" ({_orders_why(side, fld)})"
    hw = [f"level {k}: {side.h_why[k]}" for k in levels if side.h.get(k) is None and side.h_why.get(k)]
    if hw and c.status != C.PASS:
        c.reason += " (" + "; ".join(dict.fromkeys(hw))[:400] + ")"
    if elem_unseen:
        # WHAT ITS CELLS CANNOT SHOW of the declared element is said, never assumed (element_cells_why)
        c.reason += f" ({elem_unseen})"
        c.numbers["element_cells"] = elem_unseen
    return c


def same_points_why(side: Side, levels) -> str:
    """'' unless the side's field_level<k>.csv files hold the same points at every one of `levels` (two or more): then
    why they are no mesh dumps. A dump holds the field at its level's own mesh nodes, and the nodes of a refined mesh
    are not the nodes of the coarser one; files that hold one point set at every level hold the field somewhere else
    (measured, development round 1: a run wrote its per-level values at the task's points into field_level<k>.csv, with
    cells files that index its mesh nodes, and the convergence check of its delivered files read "the levels do not
    refine", which was false of its solve)."""
    levels = [k for k in (levels or []) if k in side.dumps]
    if len(levels) < 2:
        return ""
    first = None
    for k in levels:
        head, rows = side.dumps[k]
        X = _coords(head, rows)
        if first is None:
            first = X
        elif X.shape != first.shape or not np.array_equal(X, first):
            return ""
    return (f"its field_level<k>.csv files hold the same {len(first)} points at every level "
            f"({', '.join(str(k) for k in levels)}), and files with the same points at every level are no mesh dumps: "
            f"a dump holds the field at its level's own mesh nodes, which change as the mesh refines, with its cells "
            f"in cells_level<k>.json (rows in the dump's order, VTK node order)")


# ── THE HAND-IN: EACH PER-LEVEL FILE OF POINT VALUES IS THE SIDE'S OWN FIELD (development round 1, 15 Nov 2026) ──────
#
# A result hands in, per level, files of its field's values at points (any <kind>_level<k>[_<side>].csv that is no
# dump, no interface file and no history: result_audit's file roles; the points are the ones its task prescribes).
# Every other check of the catalogue judges the dumps (field_level<k>.csv and their cells); this one judges the
# hand-in against them, BY ONE CONSTRUCTION WITH reported_trace (the review of b9b37cfc, item 1(a), 15 Nov 2026: one
# construction for one side and two; until then a pointwise maximum decided it): the statistic is the one the
# interface-file check uses at a point set, ||v - u_h||_W / S(v, u_h), the weighted L2 norm of the departure of the
# file's values v from the level's dump u_h read by its own cells at the file's points, with the weights the side
# declares for those points ("<kind>_weights", the solution_weights of prepare_simulation's hand-in list; on the
# dump's own nodes the exact route, as reported_trace on the nodes of its interface cells: both nodal fields on the
# dump's cells, integrated by their Gauss rule); its floor is the weighted L2 combination of the per-point floors
# (_hand_in_floor; |e_i| <= f_i at every point gives ||e||_W <= ||f||_W), over the same pooled norm; and it is judged
# as reported_trace is judged (consistency.hand_in through consistency.interface: within its floor at the finest
# level, or every split into a part within the floor and a part falling at the field's formal rate falls; the one rate
# rule). No pointwise maximum decides; the largest single departure is said as information. Measured on the round's
# records: five runs computed the right field and handed in a fixed scrambling of it (a vector's components read in
# the wrong order), and with their declarations completed every other check passed it.

def _dump_fails(own, side_name: str, fld: str | None = None) -> list:
    """The checks of a side's dump that the route through it presumes and that FAIL, by name: its convergence check and
    its boundary check of field `fld` (of any field where None), among `own`, the side's checks (side_checks), in that
    order. [] where `own` is not given."""
    subj = _subject(side_name, fld) if fld is not None else None
    return [said for name, said in (("convergence", "convergence check"), ("boundary", "boundary check"))
            if any(getattr(c, "name", None) == name and getattr(c, "status", None) == C.FAIL
                   and (str(getattr(c, "subject", "")) == subj if subj is not None
                        else str(getattr(c, "subject", "")).startswith(f"side {side_name}, field "))
                   for c in (own or ()))]


# A VALUE IS READ FROM A DUMP ONLY WHERE THE DUMP PASSES ITS OWN CHECKS (development round 22): the route through the
# dump (OwnElements on field_level<k>.csv) presumes that the dump holds the field, which its own convergence and boundary
# checks are there to show. Measured: SK2 397B seeds 4 (entry 79, then 88 to 93) and 5 (185, then 186 to 191) were sent
# by this remedy to "evaluate from the dump's nodal values with OwnElements" beside a dump whose convergence check failed
# at rate 0.01 (a Morley coefficient vector); both replaced a right hand-in by the dump's reading and gave up. Where one
# of those checks fails, the remedy says so and reads each value by the code's own point evaluation alone; the rest of
# it is as before. One rule for files of point values and interface files.
def _not_from_the_dump(failing) -> str:
    return (f"Not from the dump: its own {' and '.join(failing)} fail{'' if len(failing) > 1 else 's'}, so it is not "
            f"shown to hold the field, which a value read from it presumes; it is then not the field to evaluate from.")


_CODES_OWN = "the side's own field at the point by the code's own point evaluation (deal.II: VectorTools::point_value)"


def _hand_in_remedy(side: Side, work: Path | None = None, failing=()) -> str:
    """What a failing hand-in check asks for: each value from the side's own field at the file's point by the audit's
    one evaluation text (result_audit._own_cell_read and _own_cell_script, the library looked for in the side's folder
    and the result's; development round 4: this remedy wrote the call evaluate(values, points), one point per call
    being its form, and named no path to import the library from). `failing`: the dump's own checks of the field that
    fail (_dump_fails); where there are any, no value is sent through the dump (_not_from_the_dump)."""
    from tools.result_audit import _own_cell_read, _own_cell_script
    roots = [side.dir] + ([Path(work)] if work is not None else [])
    if failing:
        return ("Write each value of that file as " + _CODES_OWN + " in the script that solved -- never by an index "
                "into an array, a copy of the array into another space, a slice of a vector's components by position, "
                "or a nearest node. " + _not_from_the_dump(failing) + " Where the file is right, the dump is not the "
                "field: field_level<k>.csv holds the same field at the mesh nodes.")
    return ("Write each value of that file as " + _own_cell_read(*roots) + " in the script that solved -- never by an "
            "index into an array, a copy of the array into another space, a slice of a vector's components by "
            "position, or a nearest node. " + _own_cell_script(*roots) + " A code's own point evaluation can fail "
            "this where the code evaluates its basis in expanded or global monomials rather than in a product form "
            "(measured: scikit-fem's ElementHex2 and ElementTriMorley, near a corner where the field is small against "
            "its cell's values): there, evaluate from the dump's nodal values with OwnElements, whose basis is a "
            "product form. Where the file is right, the dump is not the field: field_level<k>.csv holds the same field "
            "at the mesh nodes.")


def _interface_hand_in_remedy(side: Side, work: Path | None = None, failing=()) -> str:
    """What a failing hand-in check of an interface file asks for (development round 4: C8 s3 handed in a flux from shape
    functions of its own): the side's own trace and own-element outward conormal flux at the file's points, which the
    served writer puts in the side's interface_level<k>.csv where config.json "interface_points" states them, or each
    value by the audit's one evaluation text. `failing`: as _hand_in_remedy's, the one rule."""
    from tools.result_audit import _own_cell_read, _own_cell_script
    roots = [side.dir] + ([Path(work)] if work is not None else [])
    return ("The interface file a side hands in holds, at each of the task's interface points, that side's own trace u "
            "and its own-element outward conormal flux q = -(K grad u_h) . n_s (n_s the side's own outward unit "
            "normal): the side's own interface_level<k>.csv holds exactly these where its config.json "
            "\"interface_points\" states those points (the served writer writes them there). Else write each u as "
            + (_CODES_OWN if failing else _own_cell_read(*roots)) + ", and each q from the gradient the same evaluation "
            "returns at the point -- never a received flux, a value carried along the interface from other points, or "
            "shape functions of your own. " + (_not_from_the_dump(failing) if failing else _own_cell_script(*roots)))


def tag_names(tag, name) -> bool:
    """ONE RULE FOR A TAG'S CASE, for any number of sides: the side tag of a per-level file
    (<kind>_level<k>_<tag>.<ext>) names the side `name` whatever its letters' case (solution_level1_a.csv is side A's
    file). The ownership rule (owner_of) and the completeness finding (result_audit.completeness_findings) read it.
    Until then the completeness finding of a result of one side compared the tag as written: measured on one code's
    files solution_level<k>_a.csv, it named solution_level<k>_A.csv absent while the hand-in check read the files, and
    two sides' tags a and b were accepted."""
    return bool(tag) and bool(name) and str(tag).lower() == str(name).lower()


def side_names(folder, peers=None, claim: str = "") -> set:
    """THE NAMES A FILE'S TAG MAY GIVE THE SIDE KEPT IN `folder`, in lower case (tag_names reads them): the problem it
    claims (side_claim: problem_<s>.json beside its config.json, else its folder's name, <s> or side_<s>), its
    folder's own name, and the problem it is paired with by elimination -- `claim` where its reader holds it
    (Side.claim, read among the judged sides), else paired_by_elimination among the result's side folders `peers`
    with the session's record. One definition for the catalogue's sides (_side_tags) and for the audit's side folders
    (result_audit._home_of). Until then the audit read a tag by the claim alone, and a file tagged with the name of a
    side folder that holds its problem file was that side's for the hand-in check and no side's for the audit."""
    folder = Path(folder)
    names = set(side_claim(folder)[0] or [])
    names.add(folder.name.lower())
    if claim:
        names.add(str(claim).lower())
    elif peers is not None:
        from core import problem_record as PR
        try:
            _wd, rec = PR.session_of(folder)
            names.add(paired_by_elimination(folder, list(peers), rec))
        except OSError:
            pass
    return {n for n in names if n}


def _side_tags(side: Side) -> set:
    """The names a delivered file's side tag (<kind>_level<k>_<tag>.csv) may give this side (side_names): the problem
    it claims, its folder's name and the side's."""
    return side_names(side.dir, claim=side.claim) | ({side.name.lower()} if side.name else set())


def owner_of(q, tag, owners):
    """THE ONE OWNERSHIP RULE OF A RESULT'S PER-LEVEL FILES, the one predicate of every place that asks whose a file
    is: the hand-in check (delivered_files), the files no side owns (unowned_checks), and the audit's finder of a
    file's side folder (result_audit._home_of), which its completeness, convergence and continuity findings and its
    ladder read. The file `q` (its name's side tag `tag`) is the side's whose name its tag is (tag_names over the
    side's names): a file is named by its side, wherever it lies. A file whose tag names no side, or that carries
    none, is the side's whose folder holds it (lies_in). `owners`: [(the side, its folder, its names)] in the result's
    order; returns the side, or None where the file is no side's. Where several sides bear the tag's name, the one
    whose folder holds the file, else the first.
    Two predicates stood here: the catalogue took the tag or the folder, so a file tagged for side B in side A's folder
    was both sides', and the audit took the folder before the tag, so it was side A's. Measured on side B's tagged
    files in side_A's folder: the completeness finding named B's files absent while the hand-in check compared B's
    values with A's dump."""
    owners = list(owners)
    named = [o for o in owners if any(tag_names(tag, n) for n in o[2])] if tag else []
    if named:
        return next((o[0] for o in named if lies_in(q, o[1])), named[0][0])
    return next((o[0] for o in owners if lies_in(q, o[1])), None)


def _owners(sides) -> list:
    """[(side, its folder, its names)] of the catalogue's sides, as owner_of takes them."""
    return [(s, s.dir, _side_tags(s)) for s in sides]


def file_is_sides(side: Side, q: Path, tag: str, sides=None) -> bool:
    """Whether the per-level file `q` (its name's side tag `tag`) is this side's among the result's `sides` (the side
    alone where its caller knows no other), by the one ownership rule (owner_of): its tag names the side, or it
    carries no tag that names a side and lies in the side's own folder, as found there (a link included) or as
    resolved (where it points), the folder as given and as resolved. delivered_files reads a side's files by it and
    unowned_checks names the files no side owns by it, so every file is read by one side's check or named as no
    side's. A file found in a side's folder as a link to a file outside the result is that side's (measured: side B's
    files, values 1 % off, so linked, were read by no check: VERIFIED)."""
    known = list(sides) if sides else [side]
    if not any(s is side for s in known):
        known.append(side)
    return owner_of(q, tag, _owners(known)) is side


def lies_in(q, folder) -> bool:
    """Whether the file `q` lies in `folder`: as found there (a link included) or as resolved (where it points), the
    folder as given and as resolved. The one reading of "in a side's folder", for the ownership rule (owner_of) of
    the catalogue and of the audit's own finder of a file's side folder (result_audit._home_of)."""
    forms = []
    for path in (q, folder):
        got = [Path(os.path.abspath(path))]
        try:
            got.append(Path(path).resolve())
        except OSError:
            pass
        forms.append(got)
    return any(a.is_relative_to(f) for a in forms[0] for f in forms[1])


def delivered_files(side: Side, work: Path | None, n_sides: int, role: str = "field", sides=None) -> dict:
    """{(kind, tag): {level: path}}: THE PER-LEVEL FILES the result hands in for this side in one `role`
    (result_audit._csv_role), found under the result's folder `work` and the side's own folder
    (result_audit._level_files, outside openPASO's own scratch folders; no backup copy):
      "field", THE FILES OF POINT VALUES: every <kind>_level<k>[_<tag>].csv whose role is a field's values at points (no
      dump field_level<k>.csv, no interface file, no history);
      "interface", THE INTERFACE FILES (development round 4, 20 Nov 2026: the files of point values leave them out, and
      a wrong flux went in unjudged), never the side's own level dump interface_level<k>.csv (_interface_file), which
      reported_trace and reported_flux judge; a side with no partner hands in none ({}).
    A result of one side owns every such file; of several, the files that are the side's by the one ownership rule
    (owner_of among the result's `sides`, the side alone where its caller knows no other: its tag names the side, or
    it names no side and the file lies in the side's own folder; file_declaration reads the side's declarations for
    it). One file per (kind,
    tag, level): the shallowest, as the audit reads them (_sequences_from_level_csvs). One finder for both roles (the
    math referee, 20 Nov 2026: the interface finder repeated this one's body)."""
    from tools import result_audit as RA
    if role == "interface" and (n_sides < 2 or getattr(side, "alone", False)):
        return {}
    roots = []
    for r in ([Path(work)] if work is not None else []) + [side.dir]:
        try:
            r = r.resolve()
        except OSError:
            continue
        if r not in roots and not any(r.is_relative_to(x) for x in roots):
            roots.append(r)
    own = set()
    if role == "interface":
        for k in side.dumps:
            try:
                own.add(_interface_file(side, k).resolve())
            except OSError:
                continue
    found: dict = {}
    known = list(sides) if sides else [side]
    owners = _owners(known if any(s is side for s in known) else known + [side]) if n_sides > 1 else []
    for root in roots:
        for q, kind, k, tag in RA._level_files(root):
            if RA._is_backup(q) or RA._csv_role(q, kind) != role:
                continue
            qr = q.resolve()
            if qr in own or (n_sides > 1 and owner_of(q, tag, owners) is not side):
                continue
            key = (kind, tag)
            depth = len(qr.parts)
            have = found.setdefault(key, {}).get(k)
            if have is None or depth < len(have.parts) or (depth == len(have.parts) and str(qr) < str(have)):
                found[key][k] = qr
    return found


# THE BINARY32 UNIT ROUNDOFF, 2^-24 (IEEE 754-2008, binary32: a 24-bit significand): what a single-precision number
# carries of the value it rounds; derived from the format, as FULL_PRECISION_DIGITS is from binary64's
_BINARY32_ROUNDOFF = 2.0 ** -24
# HOW MANY POINTS ARE READ AT ONCE: a SETTING that bounds memory and decides nothing (the cells' candidate pairs of a
# point set grow with its size; measured: 80640 points of one level at once asked 2.7 GiB of one array)
_HAND_IN_CHUNK = 4096


@functools.lru_cache(maxsize=256)
def _carried_scan(path: str, size: int, mtime_ns: int) -> dict:
    """{value column: (the most significant digits any of its numbers carries, the largest relative distance of a
    non-zero number from its nearest binary32 number, how many non-zero numbers, how many of these lie nearest a
    binary32 number whose 24-bit significand is odd, how many numbers are not printed exactly)} of the CSV file at
    `path` as it is at (`size`, `mtime_ns`), over its VALUE columns (the fields its header names, CF.fields_of; the
    coordinates x, y, z are the points', not values).
    A STATED LIMIT (the math referee's ruling of 21 Nov 2026 on the final head of batch 14): the flux columns an
    interface file reports are NOT scanned. A flux column printed short of the declared digits is therefore judged at
    the declared digits and fails on its printing, in a handed-in file ("do not approach") and in the side's own file
    ("does not follow from its own field") alike (measured: 1.5e-7, 1.3e-7, 1.35e-7 against floors of about 1e-10;
    none of 198 recorded interface files has such a column). The reason: the inference presumes computed numbers, and
    a flux column can hold a typed constant (a side that exports one value, 0.6). Scanned, such a column read as
    carrying one digit, every check of the side became NOT_CHECKABLE for its digits, and the finding that names the
    export was no longer said (measured on four tests of recorded defects); a correct pair whose flux columns print
    more digits than declared was refused too. A number carries the digits of its mantissa from its first non-zero
    digit to its last non-zero digit (a printed trailing zero is no digit it carries); it is printed exactly where the
    decimal it prints is the binary64 number it reads as, digit for digit (decimal.Decimal of both)."""
    from decimal import Decimal
    with open(path, errors="ignore") as fh:
        head = [h.strip() for h in fh.readline().split(",")]
        cols = sorted({i for cs in CF.fields_of(head).values() for i in cs})
        stats = {i: [0, 0.0, 0, 0, 0] for i in cols}
        for line in fh:
            cells = line.split(",")
            for i in cols:
                if i >= len(cells):
                    continue
                m = CF._NUMBER.search(cells[i])
                if not m:
                    continue
                st = stats[i]
                st[0] = max(st[0], len((m.group(1) + m.group(2)).strip("0")))
                try:
                    v = float(m.group(0))
                    if Decimal(m.group(0)) != Decimal(v):
                        st[4] += 1                    # printed as a rounding of the number it reads as
                except (ValueError, ArithmeticError):
                    continue
                if v != 0.0 and math.isfinite(v) and abs(v) < 3.4e38:
                    st[2] += 1
                    f32 = np.float32(v)
                    st[1] = max(st[1], abs(float(f32) - v) / abs(v))
                    if int(f32.view(np.uint32)) & 1:
                        st[3] += 1                    # a binary32 significand that uses its last bit
    return {head[i]: tuple(v) for i, v in stats.items()}


def carried_short_of(path, digits: int) -> str:
    """'' unless THE NUMBERS OF THE FILE AT `path` CARRY LESS THAN THE `digits` IT IS DECLARED TO PRINT (the review of
    b9b37cfc, item 1(c), 15 Nov 2026: no precision is read from a file's numbers in place of its declaration; until
    then the hand-in's floor took the coarser of the two, and one dump was read with two precisions); then what they
    carry, in words, for a value column (a field the header names; the coordinates are the points'):
      A BINARY32 SOURCE: every non-zero number of the column lies within the printing's half unit and the reading's
      rounding of a binary32 number, where binary32's unit roundoff 2^-24 exceeds the declared printing's half unit
      0.5 x 10^(1 - digits), and one of those binary32 numbers uses the last bit of its 24-bit significand (an odd
      significand: no binary fraction of fewer bits, so a single-precision rounding; an exact binary fraction of few
      bits, 0.5 or 1.375, is a binary32 number too and shows none);
      FEWER DECIMAL DIGITS: no number of the column carries more than p < digits significant digits, and one of them
      is printed as a rounding of the number it reads as (a source printed with p digits, printed again with more; a
      column whose every number is printed exactly -- its decimal is the binary64 number itself -- carries all of its
      values and shows none).
    The one rule of declaration_contradictions holds the file to its declaration with it: NOT_CHECKABLE, both named.
    A column of exact short decimals that are no binary fractions (0.3, 0.7: their binary64 numbers are roundings)
    still reads as one that carries fewer digits than it prints; a computed field is no such column (a stated limit of
    the inference)."""
    try:
        st = Path(path).stat()
        cols = _carried_scan(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return ""
    hu = 0.5 * 10.0 ** (1 - int(digits))
    name = Path(path).name
    b32 = [c for c, (_best, dmax, nz, odd, _inexact) in cols.items()
           if nz and odd and _BINARY32_ROUNDOFF > hu and dmax <= hu + _gamma(1)]
    if b32:
        return (f"every number of {name}'s {', '.join(b32)} is a binary32 number, which carries 2^-24 of its value (a "
                f"single-precision source), less than the half unit of {int(digits)} digits")
    short = {c: best for c, (best, _dmax, _nz, _odd, inexact) in cols.items() if 0 < best < int(digits) and inexact}
    if short:
        return ("no number of " + name + "'s " + ", ".join(f"{c} carries more than {b}" for c, b in short.items())
                + f" significant digits of the {int(digits)}")
    return ""


# THE DECIMAL DIGITS A BINARY32 COLUMN CARRIES (F-G1): the most d whose half unit 0.5 x 10^(1 - d) is not below
# binary32's unit roundoff 2^-24 (d = 7: 5e-7 >= 6.0e-8; at 8, 5e-8 < 6.0e-8). A HALF-UNIT BOUND, NOT A ROUND-TRIP COUNT,
# and the two caps rest on two premises (the math referee's review of batch 14): FULL_PRECISION_DIGITS = 17 is binary64's
# round-trip count, the digits that identify a double, because a binary64 column is the computed value itself; a
# binary32 column is a rounding of that value, so the digits it carries of it are those whose half unit its rounding
# does not exceed. binary32's own round-trip count, 9, would leave no declaration of such a column uncontradicted, and
# the half-unit rule would give binary64 16, not 17.
BINARY32_DIGITS = max(d for d in range(1, 18) if 0.5 * 10.0 ** (1 - d) >= _BINARY32_ROUNDOFF)


def _carried_cap(best: int, dmax: float, nz: int, odd: int) -> int:
    """The most significant digits a value column can carry: BINARY32_DIGITS where every non-zero number of it is a
    binary32 number as printed (carried_short_of's binary32 test at the digits the file prints, `best`), else
    FULL_PRECISION_DIGITS."""
    printed = 0.5 * 10.0 ** (1 - max(int(best), 1))
    if nz and odd and dmax <= printed + _gamma(1):
        return BINARY32_DIGITS
    return FULL_PRECISION_DIGITS


def carried_beyond(path, digits: int) -> str:
    """'' unless A VALUE COLUMN OF THE FILE AT `path` CARRIES MORE SIGNIFICANT DIGITS THAN THE `digits` IT IS DECLARED
    TO PRINT (G1', development round 3, 18 Nov 2026): the most digits any of its numbers carries (_carried_scan: from
    its first to its last non-zero digit, a printed trailing zero no digit) above the declaration; then what they carry,
    in words. Read for the files the checks read as the field (declaration_contradictions): the declared printing sets
    every check's floor, and a declaration below what the field's files carry would widen the floors beyond their own
    precision (a declaration does not relax its check, batch 10M, D1).
    A NUMBER CARRIES AT MOST THE DIGITS THAT IDENTIFY A DOUBLE, FULL_PRECISION_DIGITS (19 Nov 2026): every check reads
    the file as binary64 numbers, and the digits printed beyond those 17 are the binary value's own decimal expansion,
    which tell the check nothing more (numpy's default '%.18e' prints 19). Measured until then: a dump printed so beside
    a config.json that declares no print_digits (full precision) was contradicted, every check of a correct 3-D pair
    NOT_CHECKABLE (the suite's test_a_three_dimensional_pair_is_read_on_its_plane), where the base, by the printing,
    held a side that declares none only from below.
    AND A BINARY32 COLUMN CARRIES BINARY32'S DIGITS (F-G1, development round 4, 20 Nov 2026), on its own premise: a
    column whose every non-zero number is a binary32 number as printed (carried_short_of's test, at the digits the file
    prints: within their half unit and the reading's rounding of a binary32 number, one of them with an odd 24-bit
    significand) is a rounding of the computed value, not the value, and carries at most BINARY32_DIGITS of it, the
    most decimal digits whose half unit binary32's unit roundoff 2^-24 does not exceed (a half-unit bound; 17 above is
    binary64's round-trip count, for a column that is the computed value itself). Measured until then: a single-precision dump printed with 16 digits contradicted every
    declaration -- under 15 the binary32 rule (it carries less), under 7 this one (its binary32 values' decimal
    expansions counted as 16 carried digits) -- so no declaration let a check read it."""
    try:
        st = Path(path).stat()
        cols = _carried_scan(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return ""
    more = {c: min(best, _carried_cap(best, dmax, nz, odd)) for c, (best, dmax, nz, odd, _inexact) in cols.items()
            if min(best, _carried_cap(best, dmax, nz, odd)) > int(digits)}
    if not more:
        return ""
    return ("the numbers of " + Path(path).name + "'s " + ", ".join(f"{c} carry up to {b}" for c, b in more.items())
            + f" significant digits, more than the {int(digits)} declared (the declared printing would widen every "
              f"check's floor beyond the precision the file carries, and a declaration does not relax its check)")


def carried_digits(path, digits: int) -> list:
    """THE DIGITS THE NUMBERS OF THE FILE AT `path` CARRY WHERE THEY CONTRADICT THE `digits` IT IS DECLARED TO PRINT: the
    numbers the contradiction's own sentence says, in its order (declaration_contradictions: carried_short_of, else
    carried_beyond) -- BINARY32_DIGITS where a value column is a binary32 source, else what each column that carries
    fewer digits carries, else what each column that carries more carries (at most its cap, _carried_cap). [] where
    the file contradicts nothing. The other statement of the file's precision beside the declared one
    (digits_readings)."""
    try:
        st = Path(path).stat()
        cols = _carried_scan(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return []
    hu = 0.5 * 10.0 ** (1 - int(digits))
    if any(nz and odd and _BINARY32_ROUNDOFF > hu and dmax <= hu + _gamma(1)
           for _best, dmax, nz, odd, _inexact in cols.values()):
        return [BINARY32_DIGITS]
    short = [best for best, _dmax, _nz, _odd, inexact in cols.values() if 0 < best < int(digits) and inexact]
    if short:
        return short
    return [b for b in (min(best, _carried_cap(best, dmax, nz, odd)) for best, dmax, nz, odd, _inexact in cols.values())
            if b > int(digits)]


def _hand_in_floor(V, Ua, Xa, G, P, S, e_f: float, e_d: float, code: int, loc: float) -> np.ndarray:
    """(m, c) THE FLOOR OF EACH VALUE OF A HANDED-IN FILE against the side's own field at its point: what the two files'
    precision and the two evaluations' rounding alone can put between them, each term a bound to first order (the
    existing floors' construction: _printing_floors, _reported_at_points, _coordinate_printing; Higham 2002):
      THE FILE'S VALUE v was computed by the code from its nodal values, a sum of n products of computed basis values
      (gamma_code sum_a |phi_a| |U_a|, code = n + c: the n terms and the c roundings of one basis value, Higham eq. 3.5
      and Lemma 3.3, shape_roundings), and printed: e_F |v|, e_F the half unit of the declared printing
      plus the reading's rounding;
      THE FIELD'S VALUE u_h(x) is read here from the dump's numbers: e_D sum_a |phi_a| |U_a|, e_D the half unit of the
      declared printing plus this evaluation's rounding (_eps_of's gamma_(n+c+1));
      THE POINT: the code read its field at the point it held, which the file prints (e_F |x_c| along axis c); the
      dump's printed nodes place the cell (e_D sum_a |phi_a| |X_a,c|); and each of the two evaluations located the
      point in its cell, `loc` (|x_c| + 2 S_c) along axis c, loc = 2 gamma_(3d+2) for the two (_hand_in_location):
      so u_h is read at a point moved by at most delta_c = e_F |x_c| + e_D sum_a |phi_a| |X_a,c| + loc (|x_c| + 2 S_c),
      S_c = sum_a |X_a,c| over the cell's nodes, and moves by sum_c |d u_h / d x_c| delta_c.
    floor = e_F |v| + (e_D + gamma_code) sum_a |phi_a| |U_a| + sum_c |d u_h / d x_c| delta_c.
    THE PREMISE: gamma_code bounds a code's own evaluation where the code computes each basis value to relative accuracy
    (a product form, as openPASO's own does) and locates its point to rounding. A code whose basis is evaluated in
    expanded or global monomials departs by more where its field is small against its cell's values (math review of
    b9b37cfc, 1a, 1c: scikit-fem's ElementHex2, 3.9e-17 against 2.5e-21 there, and ElementTriMorley); that term is no
    file's to state, so the floor does not carry it: a limit of the check, said in its reason."""
    shift = _hand_in_shift(Xa, P, S, e_f, e_d, loc)
    return (e_f * np.abs(V) + (e_d + _gamma(code)) * Ua
            + np.einsum("mcd,md->mc", np.abs(G), shift))


def _hand_in_shift(Xa, P, S, e_f: float, e_d: float, loc: float) -> np.ndarray:
    """(m, d): THE POINT'S LOCATION FLOOR along each axis, delta_c = e_F |x_c| + e_D sum_a |phi_a| |X_a,c| +
    loc (|x_c| + 2 S_c) (_hand_in_floor; _hand_in_location gives `loc`)."""
    return e_f * np.abs(P) + e_d * Xa + loc * (np.abs(P) + 2.0 * S)


def _hand_in_location(d: int) -> float:
    """loc = 2 gamma_(3d+2): THE TWO EVALUATIONS' LOCATION OF A POINT IN ITS CELL, per unit of |x_c| + 2 S_c along axis
    c (S_c = sum_a |X_a,c| over the cell's nodes). Each evaluation inverts the cell's map x = F(xi):
      AN AFFINE CELL (a straight simplex) by one d x d solve with the differences of its node coordinates, whose
      computed solution is the exact one of a point moved by at most gamma_(3d+2) (|x_c| + 2 S_c) along axis c (the
      solve's backward error, Higham 2002, Thm 9.4, with the reference cell's sum xi_j <= 1);
      Q1, Q2 AND CURVED CELLS by Newton's method (declared_cells._invert_maps; scikit-fem's invF): its last iterate is
      the exact preimage of a point moved by the final residual's rounding, at most gamma_(n+c+1) (|x_c| + R_c),
      R_c = sum_a |phi_a| |X_a,c| (the map's sum of n products of computed basis values, Higham eq. 3.5 and Lemma
      3.3), plus the last step's backward error, a relative perturbation of a step that is itself of rounding size
      (second order). The stated term covers it on the catalogue's cells (math review of b9b37cfc, M3): on Lagrange
      cells of degree <= 2 every |phi_a| <= 1, so |x_c| <= R_c <= S_c, and gamma_(n+c+1)(|x_c| + R_c) <=
      gamma_(3d+2)(|x_c| + 2 S_c) holds wherever n + c + 1 <= 1.5 (3d + 2) (tri3, quad4, tet4, hex8: 6, 8, 8, 14
      against 12, 12, 16.5, 16.5); on tri6 and tet10 the straight cells of the catalogue's meshes are affine; on quad9
      and hex27 at least (k + 1)^(d - 1) nodes share each coordinate level of a cell of the catalogue's prescribed
      (box-aligned) meshes, so S_c >= 3 R_c / Lambda and |x_c| <= S_c / 3 on quad9 and S_c >= 9 R_c / Lambda and
      |x_c| <= S_c / 9 on hex27 (Lambda = 1.25^d, the cell's Lebesgue constant), which gives 17 (|x_c| + R_c) <= 16
      (|x_c| + 2 S_c) and 39 (|x_c| + R_c) <= 22 (|x_c| + 2 S_c) to first order in u. A curved cell whose nodes keep
      neither property is covered as far as these inequalities hold for it (tests/test_the_hand_in_is_one_construction
      _with_reported_trace.py samples them on the cell types)."""
    return 2.0 * _gamma(3 * int(d) + 2)


def _side_folders(home) -> list:
    """The folders of the side whose folder is `home`: its own, then each level's where it keeps its levels in per-level
    folders (<root>/level_<k>/<side>, result_audit.level_folders)."""
    out = [Path(home)]
    try:
        from tools.result_audit import level_folders
        out += [Path(q) for _k, q in sorted(level_folders(home).items()) if Path(q) != Path(home)]
    except Exception:                                        # noqa: BLE001
        pass
    return out


def _resolved(p) -> Path:
    try:
        return Path(p).resolve()
    except OSError:
        return Path(p)


def file_declaration(path, key: str, home=None, home_cfg: dict | None = None) -> tuple:
    """(the config.json's statements, its folder) of THE config.json THAT DECLARES `key` FOR THE FILE AT `path`, or ({},
    None) where none does: THE ONE ORDER IN WHICH A FILE'S DECLARATIONS ARE READ, for every datum a config.json states
    of a file (print_digits; interface_weights and every <kind>_weights) and for every reader of them (the hand-in
    check of the files of point values and of the interface files, the side's own interface file, the continuity check
    of the delivered interface files and every audit reader of a family's weights: file_print_digits,
    result_audit.file_points_weights). `home`: the folder of the side the file belongs to (Side.dir; for a delivered
    file the side its tag or its folder names, as delivered_files decides it, result_audit._home_of), None where no
    side folder is the file's; `home_cfg`: that side's statements as read (Side.cfg), read in place of its folder's
    config.json.
      1. THE SIDE FIRST: the folders from the file's own up to the side folder that holds it (the side's folder or one of
         its per-level folders, _side_folders), nearest first, then the side's own folder. A file's declarations are its
         side's, wherever the file lies: the side's config.json covers its dumps and every file it hands in, so a file
         handed in at the result's root is read with its side's digits and weights (development round 4: C8 s1 wrote a
         root config.json with interface_weights alone; one in the side's folder states each datum once).
      2. THEN, FOR A FILE OUTSIDE ITS SIDE'S FOLDERS, the file's own folder and the one above it: a result's folder that
         states what its sides do not (measured: a driver's work folder states print_digits and solution_weights only
         there, the 4C-Kratos pair; results that keep their files and their one config.json in one folder with no side
         folder, eight audit tests).
    A config.json that does not state the key is passed over. Where the side and the result's folder state it
    differently, the side's statement is read (no measured correct result states both: they are stated in the side
    folders; C8 s1 states one table in both)."""
    pr = _resolved(Path(path).parent)
    chain, holder, h0 = [], None, None
    if home is not None:
        homes = [_resolved(h) for h in _side_folders(home)]
        h0 = homes[0]
        holder = next((h for h in homes if pr == h or pr.is_relative_to(h)), None)
        if holder is not None:
            d = pr
            while True:
                chain.append(d)
                if d == holder or d == d.parent:
                    break
                d = d.parent
        chain.append(h0)
    if holder is None:
        chain += [pr, pr.parent]
    seen = []
    for d in chain:
        if d in seen:
            continue
        seen.append(d)
        if d == h0 and home_cfg is not None:
            cfg = home_cfg
        else:
            try:
                cfg = json.loads((d / "config.json").read_text() or "{}")
            except (OSError, ValueError):
                continue
        if isinstance(cfg, dict) and cfg.get(key) not in (None, ""):
            return cfg, d
    return {}, None


def file_print_digits(path, home=None, home_cfg: dict | None = None) -> tuple:
    """(digits, how they are stated, whether none is stated) of the file at `path`: the print_digits of the config.json
    that declares them for it (file_declaration, the one order) by the one reader of the datum (declared_print_digits);
    full precision where no config.json in the order states any (a side that declares none states full precision)."""
    cfg, _d = file_declaration(path, "print_digits", home, home_cfg)
    nd = declared_print_digits(cfg)
    pd = cfg.get("print_digits")
    stated = (f"no print_digits, which states full precision ({nd} significant digits)" if pd in (None, "")
              else f"print_digits {nd}")
    return nd, stated, pd in (None, "")


def _digits_short(side: Side, path: Path) -> str:
    """'' unless the delivered file at `path` carries FEWER digits than the print_digits that cover it
    (file_print_digits, carried_short_of); then both statements, named. '' for a side read at one reading of its print
    digits (Side.reading: no file is held to a reading)."""
    if side.reading is not None:
        return ""
    nd, stated, _none = file_print_digits(path, side.dir, side.cfg)
    short = carried_short_of(path, nd)
    return f"its config.json declares {stated}, and {short}" if short else ""


def _digits_contradicted(side: Side, path: Path) -> str:
    """'' unless the delivered file at `path` contradicts the print_digits that cover it (file_print_digits; the one rule
    of declaration_contradictions, held to the file the hand-in check reads, one-sided since G1', 18 Nov 2026): its
    numbers carry FEWER digits than declared (carried_short_of: a binary32 source, or no number carrying as many digits
    as declared, one of them printed as a rounding); a file that prints or carries more contradicts nothing (the
    declared printing is then a floor at least as wide as its own); then both statements (_digits_short)."""
    short = _digits_short(side, path)
    if short:
        return (f"{short}: the floor of each value is its declared printing, "
                f"and openPASO prefers neither statement; {_DIGITS_MENDS}")
    return ""


def _cells_padded(cells) -> tuple:
    """(conn (c, n_max) padded with -1, node count per cell (c,)) of a level's cells."""
    n = np.fromiter((len(c) for c in cells), int, count=len(cells))
    conn = np.full((len(cells), int(n.max()) if len(n) else 0), -1, int)
    for i, c in enumerate(cells):
        conn[i, :len(c)] = c
    return conn, n


def _node_sums(Xn, conn) -> np.ndarray:
    """(c, d): sum_a |X_a,c| over each cell's nodes (S_c of _hand_in_floor)."""
    A = np.abs(Xn)[np.where(conn >= 0, conn, 0)]                                          # (c, n_max, d)
    return np.sum(np.where((conn >= 0)[..., None], A, 0.0), axis=1)


def _read_by_cells(E, key, conn, U, P) -> tuple:
    """(values (q, c), sum_a |phi_a| |U_a| (q, c), sum_a |phi_a| |X_a| (q, d), gradient (q, c, d), converged (q,),
    reference coordinates (q, m)) of each point P[i] read by the polynomial of the cell whose nodes are conn[i] (one
    cell type `key`), its map inverted at the point wherever the point lies (declared_cells._invert_maps, to the
    coordinate identity): a cell's own polynomial at a point outside it is its extension there."""
    from core.declared_cells import _invert_maps
    from tools import interface_stats as IS
    Xc = E.X[conn]                                                                         # (q, n, d)
    r, conv, _tol = _invert_maps(key, Xc, P, E.ident)
    phi, dphi = IS.shape(key, r)
    Uc = U[conn]                                                                           # (q, n, c)
    val = np.einsum("qn,qnc->qc", phi, Uc)
    aphi = np.abs(phi)
    Ua = np.einsum("qn,qnc->qc", aphi, np.abs(Uc))
    Xa = np.einsum("qn,qnd->qd", aphi, np.abs(Xc))
    J = np.einsum("qnd,qnm->qdm", Xc, dphi)
    with np.errstate(all="ignore"):
        Gp = np.einsum("qnm,qmd->qnd", dphi, np.linalg.inv(J))
    G = np.einsum("qnd,qnc->qcd", Gp, Uc)
    return val, Ua, Xa, G, conv & np.all(np.isfinite(val), axis=1), r


def _within_of_cell(E, key, conn, P, r, delta, terms: int) -> np.ndarray:
    """(q,) whether each point P[i] LIES WITHIN ITS LOCATION FLOOR `delta[i]` (per axis) OF THE CELL conn[i]: its
    reference coordinates r[i] (the cell's map inverted at it) clamped into the reference cell and mapped back give a
    point of the cell no farther than delta along every axis, beside the map-back's own rounding gamma_(n+c+1)
    sum_a |phi_a| |X_a,c|. A point inside the cell is within; a point beyond the cell by more than its floor is not. The
    clamp is a point of the cell, so `True` says the point lies within its floor of the cell (a sufficient test)."""
    from tools import interface_stats as IS
    rc = np.where(np.isfinite(r), r, 0.0)
    if key in IS._SIMPLEX:
        rc = np.maximum(rc, 0.0)
        tot = rc.sum(axis=1)
        over = tot > 1.0
        rc[over] = rc[over] / tot[over][:, None]
    else:
        rc = np.clip(rc, 0.0, 1.0)
    phi, _d = IS.shape(key, rc)
    Xc = E.X[conn]
    xb = np.einsum("qn,qnd->qd", phi, Xc)
    back = _gamma(terms + shape_roundings(key) + 1) * np.einsum("qn,qnd->qd", np.abs(phi), np.abs(Xc))
    return np.all(np.isfinite(r), axis=1) & np.all(np.abs(xb - P) <= delta + back, axis=1)


def _beyond_every_cell(E, P, e_f: float, e_d: float, loc: float, terms: int) -> np.ndarray:
    """(q,) True where the point P[i] LIES BEYOND ITS LOCATION FLOOR OF EVERY CELL of the level's cells E: no cell holds
    it within delta_c = e_F |x_c| + e_D S_c + loc (|x_c| + 2 S_c) along every axis c (_within_of_cell's test, S_c =
    sum_a |X_a,c| over the cell's nodes). That delta is at least the location floor _hand_in_shift gives a point read
    by the cell, whose middle term is e_D sum_a |phi_a| |X_a,c| <= e_D S_c (|phi_a| <= 1 at the points of a Lagrange
    cell of degree <= 2), so a point said beyond lies beyond the derived floor. The cells tried are those whose node
    box, widened by that delta and the map-back's rounding, holds the point (a search structure, not a rule)."""
    from scipy.spatial import cKDTree
    from core.declared_cells import _invert_maps
    P = np.asarray(P, float).reshape(-1, E.d)
    beyond = np.ones(len(P), bool)
    if not len(P):
        return beyond
    for key, g in E.groups.items():
        conn = g["conn"]
        Xc = E.X[conn]                                                                     # (c, n, d)
        lo, hi = Xc.min(axis=1), Xc.max(axis=1)
        S = np.abs(Xc).sum(axis=1)                                                         # (c, d)
        # a point within delta + back of the box has |x_c| <= 2 max(|lo_c|, |hi_c|) wherever delta is below the box's
        # magnitude, which the rounding-size e_F, e_D and loc make it
        wide = ((e_f + loc) * 2.0 * np.maximum(np.abs(lo), np.abs(hi)) + (e_d + 2.0 * loc) * S
                + _gamma(terms + shape_roundings(key) + 1) * S)
        lo, hi = lo - wide, hi + wide
        cand = cKDTree(0.5 * (lo + hi)).query_ball_point(P, 0.5 * float(np.max(np.linalg.norm(hi - lo, axis=1))))
        pi = np.repeat(np.arange(len(P)), [len(c) for c in cand])
        if not len(pi):
            continue
        ci = np.fromiter((c for cs in cand for c in cs), int, count=len(pi))
        ok = np.all((P[pi] >= lo[ci]) & (P[pi] <= hi[ci]), axis=1)
        pi, ci = pi[ok], ci[ok]
        if not len(pi):
            continue
        r, _conv, _tol = _invert_maps(key, Xc[ci], P[pi], E.ident)
        delta = e_f * np.abs(P[pi]) + e_d * S[ci] + loc * (np.abs(P[pi]) + 2.0 * S[ci])
        beyond[pi[_within_of_cell(E, key, conn[ci], P[pi], r, delta, terms)]] = False
    return beyond


def repeated_points_why(P, ident: float) -> str:
    """'' or why a file's point set lists a point more than once (F-REP, development round 4, 20 Nov 2026): two rows
    are one point where every coordinate differs by at most `ident`, the coordinate identity of the declared digits
    (the identity the hand-in check reads the file's points at, and the one two points of a probe grid are told apart
    by). A point set lists each point once: a repeated row weighs its point twice in any statistic over the set, and
    a file of point values whose rows repeat is not the set of points it was asked for. Measured until then: two runs
    mapped their reference points onto a cell's two triangles twice, so half of each file's rows (14,336 of 28,672 and
    28,160 of 56,320) repeated a point listed before, and no check named it (the join of a family's levels kept one
    row per point, and each repeated row agreed with the dump); one audit of such files was clean."""
    import numpy as np
    from scipy.spatial import cKDTree
    P = np.asarray(P, float)
    if len(P) < 2:
        return ""
    pairs = cKDTree(P).query_pairs(r=float(ident), p=np.inf, output_type="ndarray")
    if not len(pairs):
        return ""
    later = np.unique(pairs.max(axis=1))
    i = int(later[0])
    j = int(pairs[pairs.max(axis=1) == i].min(axis=1).min())
    pt = ", ".join(f"{c:.12g}" for c in P[i])
    return (f"it lists {len(later)} of its {len(P)} points more than once: its row {i + 1} repeats the point ({pt}) "
            f"of its row {j + 1}, within the coordinate identity {float(ident):.3g} of its digits; a file of point "
            f"values lists each point once (a repeated row weighs its point twice), so the points of its rows are not "
            f"the set the file is for")


_CUT_SAYS = "its points are those of "                    # how cut_points_why's reason opens, which _cut_fails reads


def cut_points_why(side: Side, path: Path, kind: str, P) -> str:
    """'' or why THE POINTS OF A DELIVERED FILE ARE ITS SIDE'S POINTS CUT SHORT (development round 14): the file's
    points P against the side's points file (the table config.json "<kind>_weights" names, file_declaration's one
    order), AT THE POINTS FILE'S OWN DIGITS: print_digits, at which the checks look the points up, is declared for the
    field's values. Said where the two part there, each coordinate by one unit of its last printed digit at most, and
    the file's coordinates carry no more digits than single precision holds (two copies of a coordinate printed so
    differ by more than binary32's unit roundoff: coord_rel, eight digits or fewer). Coordinates that carry more, 12
    digits beside a points file of 16, are read at their own digits as before (H1). '' for a side read at one reading of
    its print digits (Side.reading): the contradiction is said first. Measured: a run whose dumps were single precision
    declared their 7 digits and printed its hand-in again with 8, the coordinates with the values; they lay up to 2.7e-8
    from its points file's, every check passed them at 7 digits, and whoever looks for the prescribed points finds none
    of them."""
    import numpy as np
    from decimal import Decimal
    from scipy.spatial import cKDTree
    from tools.interface_stats import coord_rel, coord_tol
    key = f"{kind}_weights"
    cfg, folder = file_declaration(path, key, side.dir, side.cfg) if side.reading is None else ({}, None)
    try:
        T = CF.weights_file_table(folder, cfg, key) if folder is not None else None
    except ValueError:
        T = None                                         # said by the reader of the weights
    if T is None or not len(P) or np.shape(P)[1] < np.shape(T)[1] - 1:
        return ""
    T = np.asarray(T, float)[:, :-1]
    points, tree = Path(folder) / str(cfg[key]).strip(), cKDTree(T)
    apart = float(tree.query(np.asarray(P, float)[:, :T.shape[1]])[0].max())
    if apart <= coord_tol(CF.printed_digits(points), float(np.ptp(T, axis=0).max()), T):
        return ""
    try:
        with open(path, errors="ignore") as fh:
            at = [i for i, h in enumerate(fh.readline().split(",")) if h.strip() in ("x", "y", "z")][:T.shape[1]]
            Q = [[Decimal(ln.split(",")[i].strip()) for i in at] for ln in fh if ln.strip()]
    except (OSError, ArithmeticError, IndexError):
        return ""
    n = max(len(q.normalize().as_tuple().digits) for row in Q for q in row)
    if coord_rel(n) <= _BINARY32_ROUNDOFF:
        return ""                                        # more digits than single precision holds
    X, last = np.asarray(Q, float), np.asarray([[10.0 ** q.as_tuple().exponent for q in row] for row in Q])
    if np.any(np.abs(X - T[tree.query(X)[1]]) > last + coord_tol(None, 0.0, T)):
        return ""                                        # other points, not these cut short
    return (f"{_CUT_SAYS}{points.name} cut to {n} significant digits, up to {apart:.2g} apart from them: print_digits "
            f"is of the field's values, and a coordinate keeps its full precision, so write each point as "
            f"{points.name} holds it")


def _cut_fails(c: C.Check) -> C.Check:
    """`c`, or a FAILED hand-in check with its reason where a file gives its side's points cut short (cut_points_why):
    the file was read and its points are not the side's, a finding and not a check that could not run. Its "outside"
    says what _in_no_cell's does: no value was compared, so the dump and the hand-in are not said to disagree."""
    if c.status != C.NOT_CHECKABLE or _CUT_SAYS not in c.reason:
        return c
    return C.Check("hand_in", c.subject, C.FAIL, c.reason, {**(c.numbers or {}), "outside": True})


def _hand_in_header(side: Side, k: int, path: Path) -> tuple[str, dict | None]:
    """THE FILE'S OWN HEADER AGAINST THE SIDE'S DUMP OF LEVEL k: the tests of a hand-in file that need no declaration
    beyond the problem's dimension -- the file reads as a CSV of numbers with one header line, holds the coordinate
    columns of the declared problem's points (declared_dimension, else the dump's dimension), and carries each of
    its fields under the dump's name and with the dump's components. ("", parsed) where it does ({"skip": True} for a
    file of coordinates alone, which hands in no field); (the reason, None) where it does not. Without the level's dump
    (side.dumps[k]) the file's own reading alone is tested: ("", None) where it is read. The one implementation of these
    tests: _hand_in_level judges by it, and a reply that cannot judge the file for another reason states its reason
    beside that one (_and_header, headers_why)."""
    try:
        head_f, rows_f = CF.read_csv(path)
    except (OSError, ValueError, StopIteration) as exc:
        return CF.unread_said(f"it cannot be read as a CSV of numbers with one header line ({type(exc).__name__})",
                              path), None
    head_d, rows_d = side.dumps.get(k) or (None, None)
    X = _coords(head_d, rows_d) if head_d else None
    d = X.shape[1] if head_d else 2
    # the points are the problem's (problem_dimension: config.json's, the problem recorded at the session's start where
    # config.json contradicts it): a dump that is not read as declared (a 3-D dump of a 2-D problem that is no one-layer
    # slab), or a config.json extended past the problem, does not make a 2-D problem's file need a z column
    m = problem_dimension(side) or d
    if not {"x", "y"} <= set(head_f) or (m == 3 and "z" not in head_f):
        return CF.unread_said(f"it carries no {'x, y, z' if m == 3 else 'x, y'} columns for its points", path,
                              ("x", "y", "z")[:m]), None
    if not head_d:
        return "", None
    own = CF.fields_of(head_d)
    theirs = CF.fields_of(head_f)
    if not theirs:
        return "", {"skip": True}
    missing = [f for f in theirs if f not in own]
    if missing:
        return (f"it carries {', '.join(missing)}, which the side's field_level{k}.csv does not hold under that name: "
                f"every field the file hands in is compared with the dump's column of the same name"), None
    cols_of = {}
    for f, cols_f in theirs.items():
        names = [head_f[i] for i in cols_f]
        try:
            cols_of[f] = (cols_f, [head_d.index(nm) for nm in names], names)
        except ValueError:
            return (f"its {f} has the components {', '.join(names)} and the dump's "
                    f"{', '.join(head_d[i] for i in own[f])}"), None
    return "", {"head_f": head_f, "rows_f": rows_f, "rows_d": rows_d, "X": X, "d": d, "cols_of": cols_of}


def _and_header(why: str, side: Side, k: int, path: Path, interface: bool = False) -> str:
    """`why`, and the file's own header reason beside it where it has one (_hand_in_header; _interface_header for an
    interface file). A REASON THAT IS DETERMINED IS SAID WHATEVER ELSE IS NOT. Measured: a result handed in its right
    values under a column name its dump does not use, with its declaration contradicted; the header test stood after
    the declaration's, so no reply named the column. What keeps the file from being read is said once where `why` says
    it too (CF.unread_why: a dump and a file written alike)."""
    try:
        said = _interface_header(side, k, path) if interface else _hand_in_header(side, k, path)[0]
    except Exception:                                    # noqa: BLE001
        said = ""
    of, _colon, keeps = said.partition(": ")
    return f"{why}; and " + (f"{of}, for the same reason" if keeps and keeps in why else said) if said else why


# an interface file none of whose fields the side's dump holds under its name (hand_in_checks, _interface_header)
_NO_FIELD_HELD = "it reports no field the side's dump holds under that name"


def _interface_header(side: Side, k: int, path: Path) -> str:
    """THE INTERFACE FILE'S OWN HEADER AGAINST THE SIDE'S DUMP OF LEVEL k, what needs no declaration beyond the
    problem's dimension: the file reads as points of the declared problem's dimension (declared_dimension, else the
    dump's) with finite numbers (CF.reported_rows, the reader of every interface file) and reports a field the dump holds
    under its name (without the level's dump the file's own reading alone is tested). '' where both hold, else the
    reason."""
    head, rows = side.dumps.get(k) or (None, None)
    _p, rep, why = CF.reported_rows(path, problem_dimension(side) or (_coords(head, rows).shape[1] if head else 2))
    if why:
        return _of_it(why, path)
    return "" if not head or set(rep) & set(CF.fields_of(head)) else _NO_FIELD_HELD


def _of_it(why, path):
    """A file's reason as it is said beside the file's name: its own name at its head read as "it", so that the files of
    a family with one reason share it."""
    own = Path(path).name + " "
    return "it " + why[len(own):] if str(why or "").startswith(own) else why


def _no_dump_why(side: Side, k: int, write: str = "") -> str:
    """Why a file the side hands in at level k has no field to be compared with: the side's dump of the level is on disk
    and is not read (Side.unread: its first line and what keeps it from being read), else it holds none (`write`: how it
    is written)."""
    if side.unread.get(k):
        return (f"the side's field_level<k>.csv of that level is on disk and is not read, so there is no field to compare "
                f"it with: {side.unread[k]}")
    return f"the side holds no field_level{k}.csv dump of this result to compare it with{write}"


def _interface_hand_in_why(side: Side, k: int, path: Path) -> str:
    """'' or why THE INTERFACE FILE THE SIDE HANDS IN AT `path` IS NOT READ AT LEVEL k: the preconditions of the files of
    point values (_hand_in_level's), read before its statistic (_reported_on_cells), each reason with the file's own
    header reason beside it (_and_header, _interface_header): the print digits that cover the file not contradicted by
    what its numbers carry (_digits_contradicted), and each of its points listed once at the coordinate identity its
    statistic reads them at (repeated_points_why at _interface_identity). Measured until then (the math referee, 20 Nov
    2026, on the planted pair of the tests): a right file printed with 7 digits under print_digits 12 failed with a
    sentence saying its values do not approach the field, and a file that listed every point twice was VERIFIED, each
    repeated row taking its point's declared weight. A STATED LIMIT: the digits are read on the field's columns, not on
    the flux columns (_carried_scan says why), so a flux column alone printed short still fails on its printing."""
    said = _digits_contradicted(side, path)
    if not said:
        head, rows = side.dumps[k]
        # the points are the problem's (problem_dimension, else the dump's), as _interface_header reads them
        P, _rep, _why = CF.reported_rows(path, problem_dimension(side) or _coords(head, rows).shape[1])
        said = (repeated_points_why(P, _interface_identity(side, k)) or cut_points_why(side, path, "interface", P)
                if P is not None else "")
    return _and_header(said, side, k, path, interface=True) if said else ""


def headers_why(side: Side, by: dict, interface: bool = False, root: Path | None = None) -> str:
    """The header reasons of one family's level files {level: path} (_hand_in_header; _interface_header for interface
    files), each reason once with the files that have it (a level's own number read as <k>; each file by its name, or
    by its path under `root`); '' where every file's header holds."""
    def shown(p) -> str:
        try:
            return str(Path(p).resolve().relative_to(Path(root).resolve())) if root is not None else Path(p).name
        except (OSError, ValueError):
            return Path(p).name
    said: dict = {}
    for k, p in sorted(by.items()):
        try:
            why = _interface_header(side, k, p) if interface else _hand_in_header(side, k, p)[0]
        except Exception:                                # noqa: BLE001
            why = ""
        if why:
            said.setdefault(why.replace(f"field_level{k}.csv", "field_level<k>.csv"), []).append(shown(p))
    return "; ".join(f"{', '.join(names)}: {why}" for why, names in said.items())


def _over_floor(dep, fl) -> np.ndarray:
    """EACH DEPARTURE IN UNITS OF ITS OWN FLOOR, dep / fl elementwise (inf where a departure meets a zero floor, 0 where
    both are zero): the measure of the pointwise rule (consistency.hand_in: every value within its own floor at every
    level bounds the weighted statistic for any weights) and of the largest single departure a hand-in record says. One
    implementation for the files of point values (_hand_in_level) and the interface files (_reported_at_points)."""
    dep, fl = np.asarray(dep, float), np.asarray(fl, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(fl > 0.0, dep / np.where(fl > 0.0, fl, 1.0), np.where(dep > 0.0, np.inf, 0.0))


def _worst_over_floor(E, F, P) -> dict:
    """{"ratio", "departure", "floor", "at"} of the point whose departure |E_i| lies farthest beyond its own floor F_i
    (_over_floor): E (q,) or (q, m), a row of a vector field by its length, as the norms of the statistic and its floor
    take it (interface_stats.norm); F (q,); P (q, d) the points."""
    P = np.asarray(P, float)
    dep = np.linalg.norm(np.asarray(E, float).reshape(len(P), -1), axis=1)
    fl = np.asarray(F, float).reshape(len(P))
    r = _over_floor(dep, fl)
    i = int(np.argmax(r))
    return {"ratio": float(r[i]), "departure": float(dep[i]), "floor": float(fl[i]), "at": P[i].tolist()}


def _hand_in_level(side: Side, k: int, path: Path, kind: str, work: Path | None) -> dict:
    """One level's record of consistency.hand_in for the file at `path` (family `kind`): {"level", "file", "fields":
    {field: {"value": ||v - u_h||_W / S(v, u_h), "floor": ||f||_W / S, "worst": the largest single departure, as
    information, "points", "adjacent", "why" where the statistic is undefined}}, "route"}, or {"level", "file", "why"}
    where the file cannot be compared, with "outside" ({"count", "points", "first", "extent"}: how many of its points
    lie beyond their location floor of every cell of the level's dump, _beyond_every_cell, the first, and the extent of
    the dump's nodes per axis) where that is why, or {"skip": True} for a file of coordinates alone.
    TWO ROUTES, as reported_trace has them: where the file's rows are the dump's own nodes (each once, at the coordinate
    identity), both nodal fields are read on the dump's cells and the statistic is integrated exactly by their Gauss
    rule, the floor the two files' printing and the two evaluations' rounding there; else the file's rows are a point
    set, normed with the weights the side DECLARES for its points ("<kind>_weights", result_audit.file_points_weights:
    no weight is read from where the points lie; without them NOT_CHECKABLE naming the key), each value against the
    dump read by its own cell at the point, within the per-point floor (_hand_in_floor).
    A NEIGHBOURING CELL (the review of b9b37cfc, item 1(b); math review M4): a value that departs from the cell that holds
    its point by more than its floor is read by a cell sharing a node with that cell ONLY where the point lies within
    its location floor (the derived rounding of its coordinates, _hand_in_shift) of that cell, that is of their shared
    face (_within_of_cell); otherwise never. A code whose point search reads a point by its neighbour beyond its
    location floor departs there."""
    from core.declared_cells import CellsUndeclared, Elements
    from scipy.spatial import cKDTree
    from tools import interface_stats as IS
    from tools.interface_stats import field_mismatch, norm, pooled, why_undefined
    name = Path(path).name
    if k not in side.dumps:
        return {"level": k, "file": name, "why": _and_header(_no_dump_why(
            side, k, f" (write the field at the mesh nodes of level {k} there, with cells_level{k}.json)"), side, k, path)}
    try:
        cells, degree = level_cells(side, k)
    except (CellsUndeclared, ValueError) as exc:
        return {"level": k, "file": name, "why": _and_header(f"its level's dump declares no cells to read the field "
                                                             f"between its nodes ({exc})", side, k, path)}
    said = _digits_contradicted(side, path)
    if said:
        return {"level": k, "file": name, "why": _and_header(said, side, k, path)}
    said, hp = _hand_in_header(side, k, path)
    if said:
        return {"level": k, "file": name, "why": said}
    if hp.get("skip"):
        return {"level": k, "file": name, "skip": True}
    head_f, rows_f, rows_d, X, d, cols_of = (hp[n] for n in ("head_f", "rows_f", "rows_d", "X", "d", "cols_of"))
    P = rows_f[:, [head_f.index(c) for c in ("x", "y", "z")[:d]]]
    Xn = level_points(side, k, X)
    E = Elements(Xn, cells, degree, _digits_declared(side, k))
    said = repeated_points_why(P, E.ident) or cut_points_why(side, path, kind, P)
    if said:
        return {"level": k, "file": name, "why": said}
    terms = max(len(c) for c in cells) if degree else 0
    basis = _basis_of(cells, d, degree)
    hu_f = 0.5 * 10.0 ** (1 - file_print_digits(path, side.dir, side.cfg)[0])
    hu_d = 0.5 * 10.0 ** (1 - declared_print_digits(side.cfg))
    e_f = hu_f + _gamma(1)                                   # the file's printed value, read
    e_d = hu_d + _gamma(terms + basis + 1)                   # the dump's numbers, read and evaluated here (_eps_of)
    code = terms + basis                                     # the code's own evaluation of its value
    loc = _hand_in_location(d)
    # A ONE-LAYER SLAB'S FILE IS READ ACROSS THE SLAB'S THICKNESS (slab_layers, thickness_reading): each value against
    # the value the field takes between the slab's faces at its point nearest it, as its code may have read the slab at
    # any height. Its code read that value from its hexahedron: the sum over the hexahedron's nodes with its basis, the
    # point located in three dimensions (the floor's code and location terms, derived as for any cell)
    layers = slab_layers(side, k) if degree else None
    if k in side.slab and degree:
        n_hex = (int(degree) + 1) ** 3
        code = n_hex + shape_roundings((3, n_hex))
        loc = 0.5 * (_hand_in_location(d) + _hand_in_location(3))      # this evaluation's in 2-D, the code's in 3-D
    out: dict = {}
    # THE DUMP'S OWN NODES: the exact route (reported_trace on its interface cells' nodes)
    on_nodes = None
    if degree and len(P) == len(Xn):
        dist, j = cKDTree(Xn).query(P)
        if np.all(dist <= E.ident) and len(np.unique(j)) == len(j):
            on_nodes = j
    if on_nodes is not None:
        for f, (cols_f, cols_d, names) in cols_of.items():
            V = np.zeros((len(Xn), len(cols_f)))
            V[on_nodes] = rows_f[:, cols_f]
            U = rows_d[:, cols_d]
            if layers:
                # at each node the field's value across the thickness nearest the file's, and the code's own reading
                # of it between the layers: its rounding on the largest layer (_THICKNESS_LEBESGUE)
                U = thickness_reading(V, np.stack([q[:, cols_d] for q in layers], axis=1))[0]
            Pq, Wq, both, cq, Rq = E.quadrature(np.hstack([V, U]), cells_too=True, refs_too=True)
            Vq, Uq = both[:, :len(cols_f)], both[:, len(cols_f):]
            Va = E.absolute_at(V, cq, Rq)[0]
            Ua = E.absolute_at(U, cq, Rq)[0]
            if layers:
                Ua = _THICKNESS_LEBESGUE[len(layers)] * np.max(
                    [E.absolute_at(q[:, cols_d], cq, Rq)[0] for q in layers], axis=0)
            un = domain_norms(side, k, f)[0]
            m = field_mismatch(Vq, Uq, Wq, field_norm=un)
            S = pooled(Vq, Uq, w=Wq)
            rec = {"value": m, "points": int(len(P)), "adjacent": 0}
            if layers:
                rec["across"] = True
            if m is None:
                rec["why"] = why_undefined("the hand-in statistic", S, un)
            elif S > 0.0:
                rec["floor"] = (e_d * norm(Va, Wq) + (e_d + (_gamma(code) if layers else 0.0)) * norm(Ua, Wq)) / S
            dep = np.abs(rows_f[:, cols_f] - U[on_nodes])
            fl = hu_f * np.abs(rows_f[:, cols_f]) + hu_d * np.abs(U[on_nodes])
            ratio = _over_floor(dep, fl)
            i, c = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
            rec["worst"] = {"ratio": float(ratio[i, c]), "departure": float(dep[i, c]), "floor": float(fl[i, c]),
                            "at": P[i].tolist(), "column": names[c], "file_value": float(rows_f[i, cols_f[c]]),
                            "field_value": float(U[on_nodes][i, c])}
            out[f] = rec
        return {"level": k, "file": name, "fields": out, "route": "the dump's own nodes"}
    # A POINT SET: the weights the side declares for its points (the one reader, result_audit.file_points_weights, in
    # the one order of file_declaration: the side's folders first), looked up at the file's own coordinate identity (H1,
    # development round 3, 18 Nov 2026: the digits the file prints, as the convergence check of the delivered files
    # joins them, result_audit.points_key_decimals; until then the identity of the folder holding the file, full
    # precision where it holds no config.json, so a file printed with 12 digits found no weight at its first point)
    from tools import result_audit as RA
    W, wwhy = RA.file_points_weights(P, [path], kind, side.dir, RA.points_key_decimals([path], P), side.cfg)
    # A DECLARED TABLE THAT CANNOT BE READ AT THESE POINTS IS NO ABSENCE OF WEIGHTS (H1): the pointwise rule below
    # holds for any weights, so it still decides, and its words say the failed lookup with its reason (until then every
    # failed lookup was answered "no weights are declared ... declare <key>", beside a config.json that declared them)
    unread = str(wwhy) if W is None and RA.WEIGHTS_NOT_DECLARED not in str(wwhy) else ""
    # NO DECLARED WEIGHTS: THE POINTWISE RULE (the math referee's confirmation of 0bb0ed02, 16 Nov 2026): where every
    # value lies within its own floor, the weighted statistic lies within its floor for any non-negative weights
    # (|e_i| <= f_i at every point gives ||e||_W <= ||f||_W), so the level passes without weights; where a value
    # departs beyond its floor, no weighted statistic can be formed, and the level is NOT_CHECKABLE naming the key.
    # The uniform weights below only form the information the record carries.
    # A DECLARED WEIGHTS FILE THAT CANNOT WEIGHT THESE POINTS IS NAMED BESIDE THE CHECK, NOT IN ITS PLACE (as the
    # convergence check of the files reads such a file): the statistic is formed with every point weighing the same, a
    # weight read from nothing (no weight is read from where the points lie, D1), and the reading's reason is carried
    # to be said beside the verdict (hand_in_checks). Measured until then: a right result whose weights file named half
    # its points twice had its hand-in check NOT CHECKED (one value at 1.24 times its own floor), and the run gave its
    # result up over the checks that did not run.
    pointwise = W is None and not unread
    if W is None:
        W = np.ones(len(P))
    W = np.asarray(W, float)
    conn, nper = _cells_padded(cells)
    S_cell = _node_sums(Xn, conn) if degree else np.zeros((len(cells), d))
    adj = None                                     # node -> cells, built when a value departs
    per = {f: {"U": np.full((len(P), len(c[0])), np.nan), "F": np.full((len(P), len(c[0])), np.nan),
               "worst": None, "adjacent": 0} for f, c in cols_of.items()}
    allc = sorted({i for c in cols_of.values() for i in c[1]})
    pos_d = {i: n for n, i in enumerate(allc)}
    Uall = rows_d[:, allc]
    nl, nc = (len(layers) if layers else 1), len(allc)
    if layers:
        Uall = np.hstack([q[:, allc] for q in layers])       # each layer's columns, bottom to top

    def _across(Vv, vals, Ua_, G_):
        """The field across the slab's thickness nearest the file's values, with its floor's terms
        (thickness_reading); the reading as it is where the level is read at one face."""
        if not layers:
            return vals, Ua_, G_
        q_ = len(vals)
        return thickness_reading(Vv, vals.reshape(q_, nl, nc), Ua_.reshape(q_, nl, nc), G_.reshape(q_, nl, nc, -1))
    for s0 in range(0, len(P), _HAND_IN_CHUNK):
        Pc = P[s0:s0 + _HAND_IN_CHUNK]
        Uh, cell, R = E.evaluate(Uall, Pc, located=True)
        outside = np.flatnonzero(cell < 0)
        if len(outside):
            p0 = ", ".join(f"{float(c):.9g}" for c in Pc[outside[0]])
            rec = {"level": k, "file": name, "why": (
                f"of its {len(P)} points, the one at ({p0}) lies in no cell of the level's dump (and "
                f"{len(outside) - 1} more of the {len(Pc)} read with it): the field is not defined there, and a "
                f"value its own cells do not give is not the field")}
            # THE FILE'S POINTS BEYOND THEIR LOCATION FLOOR OF EVERY CELL: a finding, not a check that could not run
            # (hand_in_checks, _in_no_cell)
            off = np.flatnonzero(E.locate(P)[0] < 0)
            far = off[_beyond_every_cell(E, P[off], e_f, e_d, loc, terms)]
            if len(far):
                rec["outside"] = {"count": int(len(far)), "points": int(len(P)), "first": P[far[0]].tolist(),
                                  "extent": [[float(Xn[:, c].min()), float(Xn[:, c].max())] for c in range(d)]}
            return rec
        Ua, Xa, G = E.absolute_at(Uall, cell, R)
        Vall = np.zeros((len(Pc), nc))
        for f, (cols_f, cols_d, _names) in cols_of.items():
            Vall[:, [pos_d[i] for i in cols_d]] = rows_f[s0:s0 + _HAND_IN_CHUNK][:, cols_f]
        Uh, Ua, G = _across(Vall, Uh, Ua, G)
        fl = _hand_in_floor(Vall, Ua, Xa, G, Pc, S_cell[cell], e_f, e_d, code, loc)
        dep = np.abs(Vall - Uh)
        if not (np.all(np.isfinite(dep)) and np.all(np.isfinite(fl))):
            return {"level": k, "file": name, "why": "a value of the file or the field there is not a finite number at "
                                                     "a point"}
        over = np.flatnonzero(np.any(dep > fl, axis=1))
        nb_from = np.full(len(Pc), -1, int)
        if len(over) and degree:
            if adj is None:
                by_node: dict = {}
                for ci, c in enumerate(cells):
                    for a in c:
                        by_node.setdefault(int(a), []).append(ci)
                adj = [np.asarray(sorted(set().union(*(by_node[int(a)] for a in c)) - {ci}), int)
                       for ci, c in enumerate(cells)]
            delta = _hand_in_shift(Xa, Pc, S_cell[cell], e_f, e_d, loc)
            best = np.max(np.where(fl > 0.0, dep / np.where(fl > 0.0, fl, 1.0), np.inf), axis=1)
            lens = np.fromiter((len(adj[int(cell[i])]) for i in over), int, count=len(over))
            if lens.sum():
                pi = np.repeat(over, lens)
                cj = np.concatenate([adj[int(cell[i])] for i in over])
                for nn in sorted(set(nper[cj].tolist())):
                    sel = np.flatnonzero(nper[cj] == nn)
                    key = IS.cell_type(d, int(nn), degree)
                    v2, Ua2, Xa2, G2, cv, r2 = _read_by_cells(E, key, conn[cj[sel], :nn], Uall, Pc[pi[sel]])
                    v2, Ua2, G2 = _across(Vall[pi[sel]], v2, Ua2, G2)
                    near = cv & _within_of_cell(E, key, conn[cj[sel], :nn], Pc[pi[sel]], r2, delta[pi[sel]], terms)
                    fl2 = _hand_in_floor(Vall[pi[sel]], Ua2, Xa2, G2, Pc[pi[sel]], S_cell[cj[sel]], e_f, e_d, code,
                                         loc)
                    dep2 = np.abs(Vall[pi[sel]] - v2)
                    r2max = np.max(np.where(fl2 > 0.0, dep2 / np.where(fl2 > 0.0, fl2, 1.0), np.inf), axis=1)
                    for t in np.flatnonzero(near & (r2max < best[pi[sel]])):
                        i = int(pi[sel][t])
                        best[i] = r2max[t]
                        Uh[i], fl[i], dep[i] = v2[t], fl2[t], dep2[t]
                        nb_from[i] = int(cj[sel][t])
        for f, (cols_f, cols_d, names) in cols_of.items():
            cs = [pos_d[i] for i in cols_d]
            rec = per[f]
            rec["U"][s0:s0 + len(Pc)] = Uh[:, cs]
            rec["F"][s0:s0 + len(Pc)] = fl[:, cs]
            rec["adjacent"] += int(np.sum(nb_from[np.any(dep[:, cs] > 0.0, axis=1)] >= 0))
            df, ff = dep[:, cs], fl[:, cs]
            ratio = _over_floor(df, ff)
            i, c = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
            if rec["worst"] is None or float(ratio[i, c]) > rec["worst"]["ratio"]:
                rec["worst"] = {"ratio": float(ratio[i, c]), "departure": float(df[i, c]), "floor": float(ff[i, c]),
                                "at": Pc[i].tolist(), "column": names[c],
                                "file_value": float(rows_f[s0 + i, cols_f[c]]), "field_value": float(Uh[i, cs[c]])}
    for f, (cols_f, _cols_d, _names) in cols_of.items():
        rec = per[f]
        V = rows_f[:, cols_f]
        un = domain_norms(side, k, f)[0]
        m = field_mismatch(V, rec["U"], W, field_norm=un)
        S = pooled(V, rec["U"], w=W)
        r = {"value": m, "points": int(len(P)), "adjacent": rec["adjacent"], "worst": rec["worst"]}
        if layers:
            r["across"] = True
        if m is None:
            r["why"] = why_undefined("the hand-in statistic", S, un)
        elif S > 0.0:
            r["floor"] = norm(rec["F"], W) / S          # ||e||_W <= ||f||_W where |e_i| <= f_i at every point
        if pointwise:
            r["pointwise"] = True
            r["weights_key"] = f"{kind}_weights"
            r["weights_why"] = wwhy
            r["weights_unread"] = unread
        elif unread:
            r["weights_key"] = f"{kind}_weights"
            r["weights_unread"] = unread
        out[f] = r
    return {"level": k, "file": name, "fields": out,
            "route": "a point set, every value within its own floor" if pointwise else
                     "a point set, with its declared weights"}


# ── the files of point values against the run's own 4C field ─────────────────────────────────────────────────────

# 4C'S OWN OUTPUT OF A STRUCTURE FIELD: <prefix>-vtk-files/structure-<step>-<rank>.vtu, one file per written step (step
# 00000 the initial state, the last step the solved field), its points one per element corner with the point data
# "displacement" (measured on 4C's VTU output of recorded results: Float64 values, hexahedra).
_FOURC_STEP = re.compile(r"^structure-(\d+)-(\d+)\.vtu$")
_LEVEL_WORD = re.compile(r"(?i)(?<![a-z0-9])level[_-]?(\d+)(?![0-9])")


def _same_nodes(P, X, ident: float) -> bool:
    """Whether the point sets P and X are one set of nodes (each point of either within `ident` of a point of the
    other, per coordinate)."""
    from scipy.spatial import cKDTree
    if not len(P) or not len(X):
        return False
    return (bool(np.all(cKDTree(X).query(P, p=np.inf)[0] <= ident))
            and bool(np.all(cKDTree(P).query(X, p=np.inf)[0] <= ident)))


def fourc_level_steps(side: Side) -> dict:
    """{level: {"last": path, "first": path or None, "step": n}}: THE 4C STRUCTURE OUTPUT OF EACH LEVEL OF A SIDE, its
    folder of structure-<step>-0.vtu files (one rank; 4C's own naming, _FOURC_STEP) under the side's folder: the
    folder whose path below the side's folder names the level (level<k>, level_<k>), else the one folder that names no
    level and whose nodes are the level's own nodes (_same_nodes, at the coordinate identity of the declared digits):
    those of its dump, or those of a deck of the side whose name names the level (REFERENCE_NODE_LISTS, the nodes its
    code read). A level with no such folder, with two, or whose folder holds no step after the initial one, has none."""
    from tools import field_probe as FP
    folders: dict = {}
    for q in side.dir.rglob("structure-*-*.vtu"):
        m = _FOURC_STEP.match(q.name)
        if not m or not q.is_file():
            continue
        folders.setdefault(q.parent, {}).setdefault(int(m.group(2)), {})[int(m.group(1))] = q
    named: dict = {}
    unnamed = []
    for f, by_rank in folders.items():
        if set(by_rank) != {0} or max(by_rank[0]) == 0:
            continue                                 # pieces of several ranks, or no solved step
        try:
            rel = str(f.relative_to(side.dir))
        except ValueError:
            continue
        ks = {int(g) for g in _LEVEL_WORD.findall(rel)}
        if len(ks) == 1:
            named.setdefault(ks.pop(), []).append(f)
        elif not ks:
            unnamed.append(f)
    decks: dict = {}                                         # level -> the node lists of the decks that name it
    if unnamed:
        for form, (_code, globs, _pat) in enumerate(REFERENCE_NODE_LISTS):
            for g in globs:
                for q in side.dir.rglob(g):
                    try:
                        ks = {int(x) for x in _LEVEL_WORD.findall(str(q.relative_to(side.dir)))}
                        st = q.stat()
                    except (OSError, ValueError):
                        continue
                    if len(ks) == 1:
                        nodes = _listed_nodes(str(q.resolve()), st.st_size, st.st_mtime_ns, form)
                        if nodes is not None:
                            decks.setdefault(ks.pop(), []).append(nodes)
    out = {}
    for k in sorted(set(side.dumps) | set(named) | set(decks)):
        pick = named.get(k) or []
        own = []                                             # the level's own nodes: its dump's, its decks'
        if k in side.dumps:
            own.append(_coords(*side.dumps[k]))
        own += decks.get(k, [])
        if not pick and own and unnamed:
            for f in unnamed:
                try:
                    m, _used, _top = FP._read_mesh(_last_step(folders[f][0]))
                except Exception:                            # noqa: BLE001
                    continue
                P = np.asarray(m.points, float)
                if any(_same_nodes(P[:, :X.shape[1]], X[:, :P.shape[1]], _side_tol(side)) for X in own):
                    pick.append(f)
        if len(pick) != 1:
            continue
        steps = folders[pick[0]][0]
        out[k] = {"last": steps[max(steps)], "first": steps.get(0), "step": max(steps)}
    return out


def _last_step(steps: dict):
    """The file of the last step of {step: path}."""
    return steps[max(steps)]


def fourc_field_reading(side: Side, k: int, path: Path, kind: str, vtu: Path) -> dict:
    """THE FILE OF POINT VALUES AGAINST THE RUN'S OWN 4C FIELD at one level: the file's values at its points against the
    displacement of the 4C output `vtu`, read at the same points by its own cells (core.declared_cells.Elements on the
    VTU's hexahedra; a file of a plane problem, its points x, y, read across the thickness of a one-layer slab, every
    hexahedron spanning it, as a slab's files of point values are read: thickness_reading, each value against the
    nearest the field takes between the slab's faces at its point; on the cells' bottom face z = their lowest where
    they are no one-layer slab). {"value": ||v - u||_W / S(v, u), "floor": ||f||_W / S, "departs",
    "worst", "points", "pointwise"} or {"why"}. THE FLOOR OF EACH VALUE is the hand-in check's (_hand_in_floor): the
    file's declared printing (file_print_digits) and its reading, the VTU's numbers to their own precision (the unit
    roundoff of their stored type, Float64 or Float32), the two evaluations' rounding and the point's location
    (_hand_in_location); with declared weights the statistic departs beyond its floor, without them a value departs
    beyond its own (the pointwise rule of the hand-in check)."""
    from core.declared_cells import Elements
    from tools import field_probe as FP
    from tools import result_audit as RA
    from tools.interface_stats import field_groups, field_mismatch, norm, pooled
    try:
        m, used, top = FP._read_mesh(Path(vtu))
    except Exception as exc:                                 # noqa: BLE001
        return {"why": f"{Path(vtu).name} could not be read ({str(exc)[:120]})"}
    if top != 3 or any(t != "hexahedron" for t, _d in used) or "displacement" not in m.point_data:
        return {"why": f"{Path(vtu).name} holds no displacement on hexahedra"}
    cells = [list(map(int, c)) for _t, d in used for c in d]
    X3 = np.asarray(m.points, float)
    Ud = np.asarray(m.point_data["displacement"])
    hu_d = 2.0 ** -24 if Ud.dtype == np.float32 else 2.0 ** -53       # the stored type's own unit roundoff
    Ud = Ud.astype(float).reshape(len(X3), -1)
    try:
        head_f, rows_f = CF.read_csv(Path(path))
    except Exception as exc:                                 # noqa: BLE001
        return {"why": CF.unread_said(f"{Path(path).name} cannot be read ({type(exc).__name__})", path)}
    if "x" not in head_f or "y" not in head_f:
        return {"why": CF.unread_said(f"{Path(path).name} carries no x, y columns", path)}
    groups = field_groups([h for h in head_f if h not in ("x", "y", "z")])
    disp = next((cols for _b, cols in groups.items() if len(cols) >= 2 and all(c[-1] in "xyz" for c in cols)), None)
    if disp is None:
        return {"why": f"{Path(path).name} carries no displacement components"}
    if "z" in head_f:
        P3 = rows_f[:, [head_f.index(c) for c in "xyz"]]
    else:
        P3 = np.column_stack([rows_f[:, [head_f.index("x"), head_f.index("y")]],
                              np.full(len(rows_f), float(X3[:, 2].min()))])
    V = rows_f[:, [head_f.index(c) for c in disp]]
    U = Ud[:, ["xyz".index(c[-1]) for c in disp]]
    E = Elements(X3, cells, 1, _digits_declared(side))
    Uh, cell, R = E.evaluate(U, P3, located=True)
    if np.any(cell < 0):
        return {"why": f"{int(np.sum(cell < 0))} of its {len(P3)} points lie in no cell of {Path(vtu).name}"}
    Ua, Xa, G = E.absolute_at(U, cell, R)
    conn, _nper = _cells_padded(cells)
    S_n = _node_sums(X3, conn)[cell]
    z = X3[:, 2]
    lo, hi = float(z.min()), float(z.max())
    if "z" not in head_f and hi - lo > E.ident and all(
            float(z[c].min()) - lo <= E.ident and hi - float(z[c].max()) <= E.ident for c in cells):
        # A ONE-LAYER SLAB, every hexahedron spanning it: the file of a plane problem is read across its thickness, at
        # its two faces (thickness_reading), each point's floor the larger of the two readings'
        Pt = P3.copy()
        Pt[:, 2] = hi
        Ut, cell_t, R_t = E.evaluate(U, Pt, located=True)
        if not np.any(cell_t < 0):
            Ua_t, Xa_t, G_t = E.absolute_at(U, cell_t, R_t)
            Uh, Ua, G = thickness_reading(V, np.stack([Uh, Ut], axis=1), np.stack([Ua, Ua_t], axis=1),
                                          np.stack([G, G_t], axis=1))
            Xa, S_n = np.maximum(Xa, Xa_t), np.maximum(S_n, _node_sums(X3, conn)[cell_t])
    terms, basis = 8, _basis_of(cells, 3, 1)
    hu_f = 0.5 * 10.0 ** (1 - file_print_digits(path, side.dir, side.cfg)[0])
    e_f, e_d = hu_f + _gamma(1), hu_d + _gamma(terms + basis + 1)
    fl = _hand_in_floor(V, Ua, Xa, G, P3, S_n, e_f, e_d, terms + basis, _hand_in_location(3))
    dep = np.abs(V - Uh)
    if not (np.all(np.isfinite(dep)) and np.all(np.isfinite(fl))):
        return {"why": "a value of the file or of the field there is not a finite number"}
    P2 = rows_f[:, [head_f.index(c) for c in ("x", "y", "z") if c in head_f]]
    W, _wwhy = RA.file_points_weights(P2, [path], kind, side.dir, RA.points_key_decimals([path], P2), side.cfg)
    pointwise = W is None
    W = np.ones(len(P3)) if pointwise else np.asarray(W, float)
    val = field_mismatch(V, Uh, W, field_norm=norm(U))
    S = pooled(V, Uh, w=W)
    floor = float(norm(fl, W) / S) if S > 0.0 else None
    ratio = _over_floor(dep, fl)
    i, c = np.unravel_index(int(np.argmax(ratio)), ratio.shape)
    departs = bool(np.any(dep > fl)) if pointwise else (val is not None and floor is not None and val > floor)
    return {"value": val, "floor": floor, "departs": departs, "pointwise": pointwise, "points": int(len(P3)),
            "worst": {"ratio": float(ratio[i, c]), "at": P2[i].tolist(), "column": disp[c],
                      "file_value": float(V[i, c]), "field_value": float(Uh[i, c])}}


def unowned_checks(sides: list, work: Path | None) -> list[C.Check]:
    """ONE OWNERSHIP RULE FOR THE FILES A RESULT HANDS IN (the math referee, 21 Nov 2026). Every per-level file of point
    values and every interface file under the result's folder is some side's: a result of one side owns them all; of
    several, a file that is a side's by owner_of (the predicate delivered_files reads), and the hand-in check
    compares it with that side's field. A file of a result of several sides that no side
    owns is compared with nothing; until this rule it was left out unsaid, and the result was labeled over it
    (measured on a complete planted result: side B's files under the tag "right", their values 1 % off, VERIFIED).
    It is said: one NOT_CHECKABLE hand-in check per such family (<kind>_level<k>[_<tag>].csv), which withholds the
    label. [] for one side and where every file is some side's. Measured on 67 recorded coupled results: no such
    file in any."""
    if len(sides) < 2:
        return []
    from tools import result_audit as RA
    roots = []
    for r in ([Path(work)] if work is not None else []) + [s.dir for s in sides]:
        try:
            r = r.resolve()
        except OSError:
            continue
        if r not in roots and not any(r.is_relative_to(x) for x in roots):
            roots.append(r)
    own = set()
    owners = _owners(sides)
    for s in sides:
        # A FILE LIES IN A SIDE'S FOLDER WHERE IT IS FOUND THERE, a link included (lies_in; measured on 32
        # known-correct coupled results laid out with links: each side's own files, found in its folder and resolved to
        # where they point, were said to be no side's, and the label was withheld from all 32); and a side's own
        # interface dump is that side's, judged by reported_trace and reported_flux (delivered_files leaves it out
        # the same way)
        for k in s.dumps:
            try:
                own.add(_interface_file(s, k).resolve())
            except OSError:
                continue
    fam: dict = {}
    for root in roots:
        for q, kind, k, tag in RA._level_files(root):
            if RA._is_backup(q) or RA._csv_role(q, kind) not in ("field", "interface"):
                continue
            if q.resolve() in own or owner_of(q, tag, owners) is not None:
                continue
            fam.setdefault((kind, tag), set()).add(k)
    names = ", ".join(sorted(s.name for s in sides))
    return [C.Check("hand_in", f"{kind}_level<k>{'_' + tag if tag else ''}.csv, no side's", C.NOT_CHECKABLE,
                    (f"its tag {tag!r} names no side of this result" if tag else "it carries no side's tag")
                    + f" (its sides: {names}) and it lies in no side's folder, so no side's field is compared with it "
                    f"(level{'s' if len(ks) > 1 else ''} {', '.join(map(str, sorted(ks)))}): a file of point values "
                    f"is named by its side, <kind>_level<k>_<side>.csv")
            for (kind, tag), ks in sorted(fam.items())]


# WHAT MENDS A FILE OF POINT VALUES WHOSE POINTS LIE IN NO CELL OF ITS SIDE (_in_no_cell)
_IN_NO_CELL_REMEDY = ("The side's values belong at points inside its own domain, where its own cells give the field: "
                      "the points the task prescribes. Write the file at those points, each value read from the side's "
                      "field by the cell that holds the point.")


def _in_no_cell(c: C.Check, recs: list) -> C.Check:
    """`c`, or in its place a FAILED hand-in check where a level's file lists points that lie in no cell of the level's
    dump, beyond their location floor of every cell (_hand_in_level's "outside", _beyond_every_cell): the field is not
    defined there, so a value given there is no value of the field, a finding and not a check that could not run (until
    then said as NOT_CHECKABLE, an informational note; measured: a one-code result whose points reached beyond its
    domain, x up to 1.89 on (0, 1.375), was handed in after that note). Said: how many of the file's points,
    the first, the extent of the dump's nodes, once for the levels where they agree, and the mend (_IN_NO_CELL_REMEDY).
    A level the check cannot read for another reason is said as before, beside it."""
    lv = [r for r in recs if r.get("outside")]
    if not lv:
        return c
    by: dict = {}
    for r in lv:
        o = r["outside"]                                     # each number as read, in its shortest exact form
        at = ", ".join(repr(float(x)) for x in o["first"])
        span = " and ".join(f"{'xyz'[i]} from {float(lo)!r} to {float(hi)!r}"
                            for i, (lo, hi) in enumerate(o["extent"]))
        by.setdefault((o["count"], o["points"], at, span), []).append(r["file"])
    said = []
    for (count, n, at, span), files in by.items():
        names = files[0] if len(files) == 1 else ", ".join(files[:-1]) + " and " + files[-1]
        said.append(f"{names}: {count} of its {n} points {'lies' if count == 1 else 'lie'} in no cell of the level's "
                    f"dump, beyond the location floor of every cell; the first at ({at}); the dump's nodes span {span}")
    other = [f"{r.get('file')} (level {r.get('level')}): {r['why']}" for r in recs
             if r.get("why") and not r.get("outside")]
    nums = dict(c.numbers or {})
    nums["outside"] = [{"level": r["level"], "file": r["file"], **r["outside"]} for r in lv]
    nums["remedy"] = _IN_NO_CELL_REMEDY
    return C.Check("hand_in", c.subject, C.FAIL, ("; ".join(said) + ": the field is not defined at those points, so "
                                                 "no value given there is the field's"
                                                 + ("; and " + "; ".join(other) if other else ""))[:1200], nums)


def hand_in_checks(side: Side, levels: list[int], work: Path | None, n_sides: int, sides=None,
                   own=None) -> list[C.Check]:
    """consistency.hand_in for each family of per-level files of point values the side hands in (delivered_files)
    and each field it carries, over every level a file of the family holds: the statistic and floor of each level
    (_hand_in_level), judged as reported_trace is judged, at the field's formal rate (_orders) with the levels' mesh
    sizes. Not judged where the side's problem or declaration is not determined (the one rule: undetermined_why) or
    where its dumps hold one point set at every level (same_points_why): NOT_CHECKABLE with the reason, and beside it
    what is determined of the files without a declaration, each file's own header reason (headers_why). Where a level's
    file lists points that lie in no cell of the level's dump, beyond their location floor of every cell, the family
    FAILS, saying so (_in_no_cell). A file that carries no field column (coordinates alone) is no file of the field's
    values and is left out. The interface files the side hands in (delivered_files, role "interface") are judged by the
    same construction and after the same preconditions (_interface_hand_in_why), their trace and flux against the
    side's own. [] where the side hands in no such file. `sides`: the result's sides, among which the ownership rule
    decides whose a file is (delivered_files). Where contradicted print digits alone withhold a family's check, a check
    of it that fails under every reading of them is said as failing (_hand_in_found, with_held). `own`: the side's own
    checks of its dump (side_checks), which decide whether a failing check's remedy reads values from the dump
    (_dump_fails); None reads them as passing (the remedy as it was)."""
    files = delivered_files(side, work, n_sides, "field", sides)
    ifiles = delivered_files(side, work, n_sides, "interface", sides)
    if not files and not ifiles:
        return []
    return with_held([_cut_fails(c) for c in _hand_in_checks(side, levels, work, files, ifiles, own)],
                     _hand_in_found(side, levels, work, n_sides, sides, files, ifiles, own))


def _hand_in_found(side: Side, levels: list[int], work: Path | None, n_sides: int, sides, files: dict, ifiles: dict,
                   own=None):
    """failing_under_every_reading for THE HAND-IN CHECKS OF A SIDE WHOSE PRINT DIGITS WITHHOLD ONE OF THEM, by the one
    rule of a contradicted print precision: the readings are the declared digits, those its dumps, step files and
    interface files carry where the side is not determined for them alone (digits_readings), and those each file it
    hands in carries where the file carries fewer than declared (_digits_short, carried_digits: the one-sided rule of
    the files handed in), every reading made on every hand-in check of the side. None where no print digits are
    contradicted, where more than them is undetermined, or where a file's digits are declared by another config.json
    than the side's (file_declaration: a reading of the side's digits is not that file's)."""
    if side.reading is not None:
        return None
    try:
        undetermined = undetermined_why(side, levels)
    except Exception:                                        # noqa: BLE001
        return None
    readings, said = digits_readings(side, levels)
    if undetermined and not readings:
        return None
    nd = declared_print_digits(side.cfg)
    short = []
    for by in list(files.values()) + list(ifiles.values()):
        for _k, q in sorted(by.items()):
            head = _digits_short(side, q)
            if not head:
                continue
            _cfg, folder = file_declaration(q, "print_digits", side.dir, side.cfg)
            if file_print_digits(q, side.dir, side.cfg)[0] != nd or (
                    folder is not None and _resolved(folder) != _resolved(side.dir)):
                return None
            short.append((q, head))
    if not readings and not short:
        return None
    carried = set(readings[1:]) | {d for q, _h in short for d in carried_digits(q, nd)}
    words = ([said] if said else []) + ([short[0][1] + (f" (and {len(short) - 1} more of the files it hands in alike)"
                                                        if len(short) > 1 else "")] if short else [])
    return failing_under_every_reading(
        [side], levels,
        lambda read: hand_in_checks(read[id(side)], levels, work, n_sides,
                                    [read[id(side)] if x is side else x for x in sides] if sides else None, own),
        readings=[([nd] + sorted(carried, reverse=True), "; and ".join(words))])


def _hand_in_checks(side: Side, levels: list[int], work: Path | None, files: dict, ifiles: dict,
                    own=None) -> list[C.Check]:
    """The hand-in checks of the side's families of files (hand_in_checks: `files` of point values, `ifiles` its
    interface files), each as it is judged or withheld with the side as it is declared; each failing check's remedy
    reads values from the dump only where the dump passes its own checks of the field (`own`, _dump_fails)."""
    out = []
    why_all = (undetermined_why(side, levels) or current_coordinates_why(side, levels) or unconverged_why(side, levels)
               or same_points_why(side, levels))
    for (kind, tag), by in sorted(files.items()):
        fam = f"{kind}_level<k>{'_' + tag if tag else ''}.csv"
        if why_all:
            heads = headers_why(side, by)               # what is determined of the files is said beside it
            out.append(C.Check("hand_in", f"side {side.name}, {fam}", C.NOT_CHECKABLE,
                               f"{why_all}; and {heads}" if heads else why_all))
            continue
        recs = [_hand_in_level(side, k, p, kind, work) for k, p in sorted(by.items())]
        recs = [r for r in recs if not r.get("skip")]
        if not recs:
            continue
        flds = []
        for r in recs:
            for f in (r.get("fields") or {}):
                if f not in flds:
                    flds.append(f)
        if not flds:                                  # every level's file not comparable: one check, its reasons
            out.append(_in_no_cell(C.hand_in(f"side {side.name}, {fam}", recs,
                                             remedy=_hand_in_remedy(side, work, _dump_fails(own, side.name))),
                                   recs))
            continue
        for f in flds:
            per = []
            for r in recs:
                if r.get("why"):
                    per.append(r)
                    continue
                fr = (r.get("fields") or {}).get(f)
                if fr is None:
                    per.append({"level": r["level"], "file": r["file"], "why": f"it carries no field {f}"})
                    continue
                per.append({"level": r["level"], "file": r["file"], "route": r.get("route"), **fr})
            ks = [r["level"] for r in per]
            c = _in_no_cell(C.hand_in(f"side {side.name}, {fam}, field {f}", per, rate=_orders(side, f),
                                      h=[side.h.get(k) for k in ks], rate_why=_orders_why(side, f),
                                      remedy=_hand_in_remedy(side, work, _dump_fails(own, side.name, f))), per)
            # THE DECLARED WEIGHTS THAT COULD NOT BE READ AT THE POINTS, said beside the verdict their statistic gave
            # with every point weighing the same (_hand_in_level)
            unread = next((str(r["weights_unread"]) for r in per if r.get("weights_unread") and not r.get("pointwise")),
                          "")
            if unread:
                c.reason += (f"; beside it, the weights declared for its points could not be read at them ({unread}), "
                             f"and every point weighs the same in its statistic")
            out.append(c)
    # THE INTERFACE FILES THE SIDE HANDS IN, BY THE SAME CONSTRUCTION (development round 4, 20 Nov 2026: C8 s3 handed in
    # a flux 1.54 and 40.9 relative off its sides' own, and no check read the file): each level's file, through the
    # preconditions of the files of point values (_interface_hand_in_why: its digits not contradicted, each point listed
    # once), against the side's own field at its points -- its u against the side's trace, its q against the side's
    # own-element outward conormal flux -- by the statistic reported_trace and reported_flux apply to the side's own
    # interface_level<k>.csv (_reported_on_cells: at the nodes of its interface cells, else at a point set with the
    # weights the side declares), with the side's own declarations wherever the file lies, judged as every hand-in is
    # (consistency.hand_in)
    for (kind, tag), by in sorted(ifiles.items()):
        fam = f"{kind}_level<k>{'_' + tag if tag else ''}.csv"
        if why_all:
            heads = headers_why(side, by, interface=True)
            out.append(C.Check("hand_in", f"side {side.name}, {fam}", C.NOT_CHECKABLE,
                               f"{why_all}; and {heads}" if heads else why_all))
            continue
        got_k = []                                    # (level, file name, {field: record} or None, why)
        for k, p in sorted(by.items()):
            if k not in side.dumps:
                got_k.append((k, p.name, None, _and_header(_no_dump_why(side, k), side, k, p, interface=True)))
                continue
            why = _interface_hand_in_why(side, k, p)
            if why:
                got_k.append((k, p.name, None, why))
                continue
            got, why = _reported_on_cells(side, k, p, hand_in=True)
            got_k.append((k, p.name, got, _of_it(why, p)))
        quantities = []                               # (field, "trace" | "flux"), in the files' order
        for _k, _n, got, _w in got_k:
            for f, rec in (got or {}).items():
                for q in ("trace", "flux"):
                    if q in rec and rec[q] != BEND and (f, q) not in quantities:
                        quantities.append((f, q))     # (a flux given once per node where two normals meet: none)
        if not quantities:                            # no level's file comparable: one check, its reasons
            out.append(C.hand_in(f"side {side.name}, {fam}",
                                 [{"level": k, "file": n, "why": w or _NO_FIELD_HELD} for k, n, _g, w in got_k],
                                 remedy=_interface_hand_in_remedy(side, work, _dump_fails(own, side.name))))
            continue
        for f, q in quantities:
            per = []
            for k, n, got, w in got_k:
                rec = (got or {}).get(f)
                if got is None or rec is None or q not in rec:
                    per.append({"level": k, "file": n, "why": w or f"it reports no {'' if q == 'trace' else 'flux of '}"
                                                                   f"field {f}"})
                    continue
                v = rec[q]
                if v == NO_OWN_FLUX:
                    per.append({"level": k, "file": n, "why": "the file reports a flux, and the outward conormal flux "
                                "of the side's own field is not computed: " + str(rec.get("why_flux") or "its "
                                "config.json states no coefficient")})
                elif v is None or isinstance(v, str):
                    per.append({"level": k, "file": n,
                                "why": str(rec.get(f"why_{q}") or "the statistic could not be computed")})
                else:
                    r = {"level": k, "file": n, "route": rec.get("route"), "value": v,
                         "floor": rec.get(f"precision_{q}"), "flipped": q == "flux" and bool(rec.get("flipped"))}
                    if slab_layers(side, k):
                        r["across"] = True                # a one-layer slab's, read across its thickness (_own_across)
                    if rec.get("pointwise"):
                        # NO WEIGHTS READ FOR ITS POINTS: the pointwise rule of the files of point values decides
                        # (consistency.hand_in), on each value's departure in units of its own floor
                        r.update({"pointwise": True, "worst": rec.get(f"worst_{q}"),
                                  **{x: rec.get(x) for x in ("weights_key", "weights_why", "weights_unread")}})
                    per.append(r)
            ks = [r["level"] for r in per]
            own_q = "flux" if q == "flux" else "trace"
            c = C.hand_in(f"side {side.name}, {fam}, " + ("field " if q == "trace" else "flux of ") + f, per,
                          rate=_orders(side, f, own_q), h=[side.h.get(k) for k in ks],
                          rate_why=_orders_why(side, f, own_q),
                          remedy=_interface_hand_in_remedy(side, work, _dump_fails(own, side.name, f)),
                          quantity=q)
            # THE SIGN THE RECORDS MEASURED IS SAID (the math referee, 20 Nov 2026: the reported-flux check's remedy says
            # OPPOSITE, the hand-in's failure did not; C8 s3's side B handed in the opposite sign at every level): the
            # levels whose flux has the sign opposite to the side's own (_reported_on_cells' "flipped": the inner product
            # of the two over the file's points is negative)
            flipped = [r["level"] for r in per if r.get("flipped")]
            if c.status == C.FAIL and flipped:
                c.reason += (f". Its fluxes are of the opposite sign to the outward conormal flux of the dump's field at "
                             f"level{'s' if len(flipped) > 1 else ''} {', '.join(str(x) for x in flipped)} (their inner "
                             f"product over the file's points is negative)")
                c.numbers["flipped"] = flipped
            out.append(c)
    return out


# ── per interface: the transmission conditions and the reported interface data ──────────────────────────

# a reported flux whose side states no coefficient: its own field's outward conormal flux cannot be computed
NO_OWN_FLUX = "no own flux"


# a reported flux given once per node where the side's interface cells of two declared pieces (legs, faces) meet
BEND = "bend"
_BEND_SAYS = ("the side's interface cells of two declared pieces of the interface (its legs or faces) share a node, "
              "where the outward normal, and with it the flux, takes two values; its interface_level<k>.csv gives "
              "one value per node, which is no flux field on those cells (its trace, single-valued there, is "
              "judged)")
_NOT_APPLICABLE_SAYS = {BEND: _BEND_SAYS}

# A POINT SET: an interface file whose rows are not the nodes of the side's interface cells (the points a task
# prescribes, e.g. Gauss points) is a quadrature, normed by the weights the side DECLARES for its points (decision
# D1); no weight is reconstructed from the points' positions
_NO_WEIGHTS_SAYS = ("the side's interface_level<k>.csv lists its values at points that are not the nodes of its "
                    "interface cells, and its config.json declares no \"interface_weights\" (" + CF.WEIGHTS_FILE_SAYS
                    + ": the weight of each of those points): a point set is judged with the weights the result "
                    "declares for it, never with weights read from where the points lie")


def _eps_of(path, terms: int = 0, side: Side | None = None, basis: int = 0, digits: int | None = None) -> float:
    """What a value computed from the numbers the file at `path` prints carries of itself: eps = 0.5 10^(1 - nd) by
    the printing, nd the print digits the side DECLARES, else FULL_PRECISION_DIGITS = 17, the full precision a side that
    declares none states (declared_print_digits, the one reader; the digits its files print are held to that statement
    by declaration_contradictions, never read in its place; a file with no side: its folder's config.json), plus, for
    a value summed in double precision from `terms` products of such numbers with computed basis values (a field or its
    gradient at a point from the nodal values of its cell), gamma_n of the sum of the terms' magnitudes,
    n = terms + basis + 1: the sum's terms, each product's own rounding and the reading, and `basis`, the roundings
    of one computed basis value (math review of b9b37cfc, M1: shape_roundings of the cell type, derived
    from the product form; a basis value is no exact input), gamma_n = n u / (1 - n u), u = 2^-53 the unit roundoff
    (Higham 2002, Accuracy and Stability of Numerical Algorithms, eq. 3.5 and Lemma 3.3). The derivative of a factor
    of degree k <= 2 takes no more roundings than the factor (k = 1: a constant; k = 2: ((t - a) + (t - b)) / den),
    so the same count holds for the basis gradients a flux is summed from. `digits`: the print digits the caller read
    for the file itself (file_print_digits, a file the side hands in), in place of the side's."""
    if digits is not None:
        nd = int(digits)                                     # declared for the file itself (file_print_digits)
    elif side is not None:
        nd = declared_print_digits(side.cfg)                 # the one reader
    else:                                                    # a file with no side: its folder's config.json
        try:
            nd = declared_print_digits(json.loads((Path(path).parent / "config.json").read_text() or "{}"))
        except (OSError, ValueError, TypeError):
            nd = FULL_PRECISION_DIGITS
    u = 2.0 ** -53
    n = int(terms) + int(basis) + 1                          # the products, the basis values and the reading
    return 0.5 * 10.0 ** (1 - (nd or FULL_PRECISION_DIGITS)) + n * u / (1.0 - n * u)


def _power_of_two(v: float) -> bool:
    """True for +-2^j (a product or a division by it is exact in binary floating point, short of over- or underflow)."""
    m, _e = math.frexp(abs(float(v)))
    return v != 0.0 and m == 0.5


def shape_roundings(key: tuple) -> int:
    """c: THE ROUNDINGS OF ONE COMPUTED BASIS VALUE of cell type `key` in the product form interface_stats.shape()
    evaluates (math review
    of b9b37cfc, M1, 16 Nov 2026: every floor took each computed basis value as exact). Higham 2002, Lemma 3.3: a value
    computed from exact inputs by c operations, each rounded once relative to its result, is the exact one times
    (1 + theta_c), |theta_c| <= gamma_c. Derived from shape()'s own form, not tabled:
      TENSOR-PRODUCT CELLS (dimension m, degree k): phi_a(r) = prod_d L_(i_d)(r_d), each 1-D factor
        L_j(t) = prod_(o != node j) (t - o) / den over the nodes o = l / k: a difference t - o is one rounding (none
        where o = 0), the k - 1 products one each, the division by den none where den is a power of two (every
        k <= 2) and one otherwise; the m factors' product m - 1 more. c = m max_j c_1(j) + m - 1: quad4 3, hex8 5,
        quad9 7, hex27 11.
      SIMPLICES (dimension m, degree k): lambda_0 = 1 - sum_j xi_j takes m roundings (m - 1 sums, one difference), the
        other lambda_i none; a factor (k lambda_i - l) / (l + 1) one for the difference where l >= 1, none for k
        lambda_i and the division where k and l + 1 are powers of two (k <= 2), and its lambda's own; the node's
        product of its factors one per factor but the first; c the largest over the nodes: tri3 2, tet4 3, tri6 6,
        tet10 8. WHERE A DIFFERENCE CANCELS (1 - sum_j xi_j near the face lambda_0 = 0, 2 lambda_i - 1 near
        lambda_i = 1/2) its rounding is relative to its operands, not to its result: an error epsilon of at most
        gamma_m (sum_j xi_j + lambda_0) in lambda_0 alone. On P1 it moves the value by epsilon u_h (a relative part,
        counted here) and by epsilon (U_0 - u_h(x)) = epsilon grad u_h . (X_0 - x), which the floors' location term
        bounds (|X_0,c - x_c| <= sum_a |X_a,c| + |x_c|); on P2 the quadratic factor adds one more term of that order,
        epsilon lambda_0 times the P1 interpolant of the vertex values -- a stated limit, below gamma_m times the
        cell's vertex values.
    A vertex (m = 0) carries none."""
    from tools import interface_stats as IS
    m, n = key
    if m == 0:
        return 0
    k = IS._DEGREE[key]
    if k is None:
        return 0
    ref = np.asarray(IS.REFERENCE_NODES[key], float)
    if key in IS._SIMPLEX:
        lam_cost = [m] + [0] * m                                              # lambda_0 = 1 - sum xi: m roundings
        worst = 0
        for a in range(n):
            alpha = np.rint(k * np.concatenate([[1.0 - ref[a].sum()], ref[a]])).astype(int)
            facs = []
            for i in range(m + 1):
                for l in range(alpha[i]):
                    facs.append(lam_cost[i] + (0 if _power_of_two(k) else 1) + (1 if l else 0)
                                + (0 if _power_of_two(l + 1) else 1))
            worst = max(worst, sum(facs) + max(len(facs) - 1, 0))
        return int(worst)
    nodes = np.arange(k + 1) / k
    per = []
    for j in range(k + 1):
        others = [nodes[l] for l in range(k + 1) if l != j]
        den = float(np.prod([nodes[j] - o for o in others])) if others else 1.0
        per.append(sum(1 for o in others if o != 0.0) + max(len(others) - 1, 0)
                   + (0 if _power_of_two(den) else 1))
    return int(m * max(per) + (m - 1))


def _keys_basis(keys) -> int:
    """The roundings of one computed basis value, the largest over cell types `keys` (an InterfaceCells' keys or fkeys:
    shape_roundings)."""
    return max([shape_roundings(tuple(k)) for k in set(map(tuple, keys or []))] or [0])


def _basis_of(cells, dim: int, degree) -> int:
    """The roundings of one computed basis value of the cells' types, the largest over them (interface_stats.
    shape_roundings; _eps_of's `basis`): 0 for degree-0 cells (a point takes its cell's value) and where none is
    declared."""
    from tools import interface_stats as IS
    if not degree or not cells:
        return 0
    worst = 0
    for n in {len(c) for c in cells}:
        try:
            worst = max(worst, shape_roundings(IS.cell_type(int(dim), int(n), degree)))
        except (ValueError, KeyError):
            continue
    return worst


def _coordinate_printing(side: Side, k: int, S, f: str, P, facets, normals=None, printed_points: bool = False,
                         at_reference: bool = False, code: bool = False, rows=None) -> tuple:
    """((q,) trace term, (q,) flux term or None): COORDINATE PRINTING, what printing coordinates to the side's digits
    alone moves its own trace and outward conormal flux at the points P of its interface cells by, to first order. A
    coordinate printed to the side's digits and read through its cell's map carries at most e = hu + gamma_n of itself
    (_eps_of: hu = 0.5 x 10^(1 - nd), nd the digits the side declares; gamma_n the rounding of the map's sum over the
    cell's nodes). Two mechanisms, each where it acts:
      THE POINT READ MOVES. The cell's map at a reference point moves by at most e sum_a |phi_a| |X_a,c| along axis c
      (its printed nodes X_a), and a point the side's file prints (`printed_points`: a point set) by e |x_c| more, so
      a quantity read at a printed or computed point moves by at most sum_c |d Q / d x_c| delta_c,
      delta_c = e (sum_a |phi_a| |X_a,c| + |x_c|) (conormal_flux.coordinate_slopes: the trace's slope from the field's
      gradient, the flux's from its second derivatives and the coefficient's forward difference). A printed point is
      moved onto its facet before it is read (interface_refinement.facets_at: its foot on the chord of the facet's
      printed vertices), and the own field is read at that foot's preimage in the printed cell: the foot's and the
      inversion's rounding, and the printed nodes between the facet's vertices, which bend the printed facet off that
      chord, put the point read beside the facet as well as along it, so THE TRACE'S WHOLE SLOPE COUNTS there too
      (measured on right files at the facets' 3-point Gauss points, the normal slope 300 times the trace: each value
      departed by the normal slope times at most 1.1e-16 at an interface at x = 3/4 at 17 digits, and on that
      interface tilted by 0.3 rad times up to 0.45 of the printing at 10 digits and 0.54 at 6; with the slope along
      the facet these files failed, 2.4e-14, 1.3e-8 and 1.4e-4 against floors of 1.4e-14, 3.9e-9 and 3.9e-5), AND THE
      FLUX'S WHOLE SLOPE (limit 44 of 26 Nov 2026: the same point read moves the flux by its whole derivative, which it
      took along the facet only). A computed point (the common refinement's) is read where it is, off a facet that its
      printed nodes moved, and the whole derivative counts.
      A PRINTED POINT, THE TERM UNDER THE PROJECTION. The point read is the foot Q of the printed point P = p + eps on
      the chord of the facet's printed vertices, V'_i = V_i + dV_i, and the field read there is the printed nodes'
      field. To first order, Q - p = (I - n n^T) eps + n n^T sum_i w_i dV_i (the projection keeps the part of the
      point's printing along the facet; the vertices move the chord normal to it; w the weights of Q in the chord's
      vertices), and the printed nodes move the field at a fixed point by grad u . dF, |dF_c| <= e sum_a |phi_a|
      |X_a,c|. So the quantity read moves by at most sum_c |D_c| e sum_a |phi_a| |X_a,c| (the whole slope) +
      sum_c |(D (I - n n^T))_c| e |x_c| (the tangential slope times the point's printing) + |D n| e sum_c |n_c|
      sum_i |w_i| |V_i,c| (the normal slope times the chord's normal shift), plus the whole slope times the distance the
      inversion reached. Until 28 Nov 2026 the point's printing moved the point along each axis by e |x_c| alone, but
      the projection onto a tilted facet turns the printing of one coordinate into a move along the facet with parts
      on every axis: measured on a right file of a pair tilted by 0.3 rad and shifted by 64 in x, at 6 digits and
      without weights, a value lay 2.84 times its own floor (the large x of every point printed to 5e-6 of itself and
      moved along the facet, whose y part met the trace's slope along y), and the check was NOT_CHECKABLE. On an
      axis-aligned facet the three terms are the two before (the tangent and the normal are axes). `at_reference`:
      the points are the images of fixed reference points of the printed cells (the Gauss points of the side's own
      interface cells, where its reported values are interpolated: _reported_on_cells_of). The own field is still read
      at a computed point: the image is rounded and may lie beside the facet (measured: a quarter of the points of an
      interface at x = 3/4 at x = 0.75 - 2.2e-16), and the trace then moves by the field's whole slope times that
      rounding, so THE TRACE KEEPS THIS TERM (one floor for the trace on both routes; without it a right interface file
      whose node values equal its dump's bit for bit failed at 1.8e-14 to 4.0e-14 against a floor of 5.9e-15, the
      normal slope 280 times the trace). There the printing of the coordinates moves no point read: the reported
      values are interpolated at the reference point and the own field is read at the preimage of its image on the
      same printed nodes, so THE TRACE'S TERM IS THE DISTANCE THE POINT READ CAN LIE FROM THE POINT REPORTED: the
      distance the inversion reached (interface_refinement._invert: the computed image of the preimage it stopped at,
      against the image) plus the rounding of the two images, gamma_n sum_a |phi_a| |X_a,c| each, along each axis c
      (limit 38 of 26 Nov 2026; measured on a right pair at a side's own nodes, the normal slope 300 times the trace,
      its trace scaled by 1 + delta: with the printing of the coordinates in this term's place the smallest delta that
      did not pass was 1e-12, 2e-7 and 2e-3 at 17, 10 and 6 digits, and 5e-11, 2e-5 and 0.2 on the domain shifted by
      64 in x; with this term 2e-12, 2e-9 and 2e-5, and 1e-10, 2e-9 and 2e-5, the right files passing throughout).
      For the flux at such points the field's part of the moved point is carried by the term of the gradient and the
      normal below; the coefficient is read at the physical point, which the map moves by e sum_a |phi_a| |X_a,c|,
      and its part stays.
      THE GRADIENT AND THE NORMAL AT A FIXED REFERENCE POINT (every route: the flux is computed from the printed
      nodes): grad u_h = J^-T sum_a u_a grad_xi phi_a and the facet's normal change with the printed nodes,
      |d(d_j u_i)| <= e sum_b |d_j phi_b| sum_c |d_c u_i| |X_b,c| through the conormal, and |A dn| with dn from the same
      dX (conormal_flux.printed_node_change, which states the derivation and what it leaves out): of size
      e |X| / h |grad u_h|, so it grows as the mesh is refined. Its e is the e above, and where the statistic compares
      with values the code computed from its own nodes (`code`: the reported routes) also the code's own rounding of
      its map, gamma_(n + d + c) as the values' e_c counts it (Higham 2002, eq. 3.5 and Lemma 3.3).
    The remainder is of second order in e. The values' own printing is _eps_of's term beside it. `rows`: another node
    layer's values aligned with the level's (slab_layers), read on the same cells."""
    from core import interface_refinement as IR
    head, rows0 = side.dumps[k]
    rows = rows0 if rows is None else rows
    P = np.asarray(P, float)
    facets = np.asarray(facets, int)
    n_map, basis = max(len(c) for c in S.cells) + S.d, _keys_basis(S.keys)
    e = _eps_of(_dump_file(side, k), n_map, side, basis=basis)
    where = _cell_points(S.X, S.cells, np.asarray(S.owner, int)[facets])
    spec = coefficients_at(side, f, P, where)
    dx = math.sqrt(np.finfo(float).eps) * (_extent(side) or 1.0)       # the boundary check's step for declared data
    shift = None
    if spec is not None:
        shift = []
        for c in range(P.shape[1]):
            Pc = P.copy()
            Pc[:, c] += dx
            shift.append(coefficients_at(side, f, Pc, where))
    coeff = {} if spec is None else {f: spec}
    # on every route the own field is read at a computed point, which may lie beside the facet: the whole slopes of the
    # trace and of the flux
    sl = CF.coordinate_slopes(S, head, rows, f, coeff, P, facets, normals, coeff_shift=shift, dx=dx)
    if sl["trace"] is None:
        return np.zeros(len(P)), None
    delta = e * sl["xb"]
    if at_reference:
        # the point read lies from the point reported by the distance the inversion reached and the two images' rounding
        trace = np.sum(sl["trace"] * (sl["reach"] + 2.0 * _gamma(n_map + basis + 1) * sl["xb"]), axis=1)
    elif printed_points:
        # the foot of a printed point on the chord of the facet's printed vertices: the point's printing moves it along
        # the facet, the vertices' printing moves the chord normal to it, the nodes move the field at a fixed point
        nrm = S.normal[facets] if normals is None else np.asarray(normals, float)
        chord = e * np.sum(np.abs(nrm) * IR.foot_vertices(S, P, facets), axis=1)
        trace = (np.sum(sl["trace"] * (delta + sl["reach"]), axis=1) + np.sum(sl["trace_t"] * e * np.abs(P), axis=1)
                 + sl["trace_n"] * chord)
    else:
        trace = np.sum(sl["trace"] * delta, axis=1)
    if sl["flux"] is None:
        return trace, None
    if printed_points:
        moved = (np.sum(sl["flux"] * (delta + sl["reach"]), axis=1) + np.sum(sl["flux_t"] * e * np.abs(P), axis=1)
                 + sl["flux_n"] * chord)
    else:
        moved = np.sum((sl["coefficient"] if at_reference else sl["flux"]) * delta, axis=1)
    nodes = CF.printed_node_change(S, head, rows, f, coeff, P, facets, normals)
    e_nodes = e + (_gamma(n_map + basis) if code else 0.0)
    return trace, moved + (0.0 if nodes is None else e_nodes * nodes)


def _dump_file(side: Side, k: int):
    """The file of the side's level-k dump (result_audit.level_dump: its folder, or its per-level folder)."""
    try:
        from tools.result_audit import level_dump
        return level_dump(side.dir, k)
    except Exception:                                        # noqa: BLE001
        q = side.dir / f"field_level{k}.csv"
        return q if q.is_file() else None


def _interface_file(side: Side, k: int) -> Path:
    """The side's level-k interface file, kept where its level-k dump is (every layout result_audit.level_dump reads):
    interface_level<k>.csv beside the dump; in a per-level folder (<root>/level_<k>/<side>/, a participant that
    numbers every run level 1) its one interface_level file. The name in the side's folder when there is none, so
    that reading it says which file is missing."""
    dump = _dump_file(side, k)
    folder = dump.parent if dump is not None else side.dir
    q = folder / f"interface_level{k}.csv"
    if q.is_file():
        return q
    try:
        from tools.result_audit import level_folders
        per_level = bool(level_folders(side.dir))
    except Exception:                                        # noqa: BLE001
        per_level = False
    if per_level:
        ones = sorted(folder.glob("interface_level*.csv"))
        if len(ones) == 1:
            return ones[0]
    return q


NO_GAMMA_SAYS = ("it declares no interface: config.json \"interface\" (in the format of \"boundary\": a chain of "
                 "vertices in 2-D, planar faces in 3-D), or the shorthand \"interface_legs\" or \"iface\"")


def _gamma_pieces(side: Side, k: int | None = None) -> tuple:
    """(pieces, None) or (None, why): THE INTERFACE THE SIDE DECLARES, and nothing else (decision 12.4: never read
    from where a file's points lie): config.json "interface" in the format of "boundary" (tools.boundary_omega.
    domain_of_boundary, its 2-D chains open: curved-interface decision D1), or a shorthand, "interface_legs" (straight
    2-D legs [axis, position, from, to]) or "iface" (a face of its box, or a coordinate with "iface_axis"). Given
    together, "interface" and a shorthand must describe the same Gamma, at the coordinate identity, once pieces that
    continue one line or circle are joined (decision D3); otherwise the declaration is refused with the reason. Without
    any, (None, NO_GAMMA_SAYS)."""
    memo = side.__dict__.setdefault("_gamma_memo", {})
    if "g" in memo:
        return memo["g"]
    d = 3 if side.dumps and _coords(*side.dumps[max(side.dumps)]).shape[1] == 3 else 2
    tol = _side_tol(side)
    cfg = side.cfg
    forms: dict = {}
    if cfg.get("interface") is not None:
        forms["interface"] = _declared_gamma(cfg["interface"], d, _digits_declared(side))
    legs = cfg.get("interface_legs")
    if isinstance(legs, list) and legs:
        if d != 2:
            forms["interface_legs"] = (None, "its config.json interface_legs are 2-D legs, and the side is 3-D")
        else:
            from core.quality_checks import _leg_endpoints
            try:
                ends = [_leg_endpoints(lg) for lg in legs]
                forms["interface_legs"] = ([{"kind": "segment", "p0": np.asarray(p0, float),
                                             "p1": np.asarray(p1, float)} for p0, p1 in ends], None)
            except (TypeError, ValueError) as exc:
                forms["interface_legs"] = (None, f"its config.json interface_legs are not legs [axis, position, from, "
                                                 f"to] ({exc})")
    if str(cfg.get("iface") or "").strip():
        forms["iface"] = _iface_pieces(side, d, tol)
    if not forms:
        memo["g"] = (None, NO_GAMMA_SAYS)
        return memo["g"]
    for name, (pcs, why) in forms.items():
        if pcs is None:
            memo["g"] = (None, why)
            return memo["g"]
    names = list(forms)
    if len(names) > 1:
        for other in names[1:]:
            diff = _gamma_difference(forms[names[0]][0], forms[other][0], tol)
            if diff:
                memo["g"] = (None, f"its config.json states \"{names[0]}\" and \"{other}\", and they describe "
                                   f"different interfaces ({diff}): one declaration of Gamma, in either form")
                return memo["g"]
    memo["g"] = (forms["interface"][0] if "interface" in forms else forms[names[0]][0], None)
    return memo["g"]


def _iface_pieces(side: Side, d: int, tol: float) -> tuple:
    """(pieces, None) or (None, why) of the shorthand "iface": the face of the side's box it names (left, right,
    bottom, top, back, front), or the face of its box at the coordinate it gives with "iface_axis"."""
    box = _box_of(side, d)
    if box is None:
        return None, "its config.json iface names a face of its box, and it states no box (x0, x1, y0, y1[, z0, z1])"
    iface = str(side.cfg.get("iface") or "").strip().lower()
    faces = {pc["name"]: pc for pc in _box_pieces(box)}
    if iface in faces:
        return [{k: v for k, v in faces[iface].items() if k != "name"}], None
    axis = str(side.cfg.get("iface_axis") or "").strip().lower()[:1]
    try:
        val = float(iface)
    except ValueError:
        return None, f"its config.json iface {iface!r} is no face of its box and no coordinate"
    if axis not in ("x", "y", "z")[:d]:
        return None, "its config.json iface gives a coordinate without iface_axis (x, y or z)"
    ax = "xyz".index(axis)
    hit = [{k: v for k, v in pc.items() if k != "name"} for nm, a_, end in _faces(d) for pc in [faces[nm]]
           if a_ == ax and abs(val - box[ax][end]) <= tol]
    if not hit:
        return None, f"its config.json iface {axis} = {val:g} is no face of its box"
    return hit, None


def _piece_signature(pc: dict) -> tuple:
    """(kind class, key points) of a piece, for comparing two declarations of one Gamma."""
    from core.interface_refinement import _corners
    kind = pc["kind"]
    if kind == "segment":
        return "line", np.asarray([pc["p0"], pc["p1"]], float)
    if kind == "arc":
        th = float(pc["t0"]) + 0.5 * float(pc["dl"])
        mid = np.asarray(pc["c"], float) + float(pc["R"]) * np.array([np.cos(th), np.sin(th)])
        return "arc", np.asarray([pc["p0"], pc["p1"], mid, pc["c"]], float)
    if kind == "group":
        return "flat", np.vstack([_corners(m) for m in pc["members"]])
    return "flat", _corners(pc)


def _gamma_difference(A: list, B: list, tol: float) -> str:
    """'' when two declarations describe the same Gamma at the coordinate identity (each piece of one, once pieces that
    continue one line or circle are joined, has a piece of the other of its kind with the same ends, corners or arc),
    else a short account of the first piece that has no counterpart."""
    from core.interface_refinement import join_smooth
    JA, JB = join_smooth(list(A), tol), join_smooth(list(B), tol)

    def same(p, q):
        ka, Pa = _piece_signature(p)
        kb, Pb = _piece_signature(q)
        if ka != kb:
            return False
        if ka == "arc":
            ends_a, ends_b = Pa[:2], Pb[:2]
            return (np.max(np.abs(Pa[2:] - Pb[2:])) <= tol and
                    all(np.min(np.max(np.abs(ends_b - e), axis=1)) <= tol for e in ends_a))
        return (all(np.min(np.max(np.abs(Pb - e), axis=1)) <= tol for e in Pa) and
                all(np.min(np.max(np.abs(Pa - e), axis=1)) <= tol for e in Pb))
    for X, Y, wx in ((JA, JB, "the first"), (JB, JA, "the second")):
        for p in X:
            if not any(same(p, q) for q in Y):
                kind, pts = _piece_signature(p)
                return (f"{wx} has a {'segment' if kind == 'line' else kind} through "
                        + ", ".join("(" + ", ".join(f"{float(c):.6g}" for c in pt) + ")" for pt in pts[:2])
                        + " that the other does not")
    if len(JA) != len(JB):
        return f"one has {len(JA)} pieces, the other {len(JB)}"
    return ""


def _declared_gamma(decl, d: int, digits=None) -> tuple:
    """(pieces, None) or (None, why): Gamma as config.json "interface" declares it, in the format of the outer
    "boundary" and read by its reader (tools.boundary_omega.domain_of_boundary, its 2-D chains open): in 2-D chains of
    segments and circular arcs, in 3-D planar convex faces of any orientation (core.interface_refinement.
    pieces_of_domain), at the coordinate identity of the side's declared `digits`."""
    from tools.boundary_omega import domain_of_boundary
    from core import interface_refinement as IR
    dom, why = domain_of_boundary(decl, d, digits=digits, closed=False)
    if dom is None:
        return None, f"its config.json interface cannot be read: {why}"
    return IR.pieces_of_domain(dom), None


def _piece_midpoint(pc: dict) -> np.ndarray:
    """A point inside a declared piece (a segment's midpoint, an arc's middle, a face's centroid)."""
    kind = pc["kind"]
    if kind == "segment":
        return 0.5 * (np.asarray(pc["p0"], float) + np.asarray(pc["p1"], float))
    if kind == "arc":
        th = float(pc["t0"]) + 0.5 * float(pc["dl"])
        return np.asarray(pc["c"], float) + float(pc["R"]) * np.array([np.cos(th), np.sin(th)])
    if kind == "group":
        return _piece_midpoint(pc["members"][0])
    from core.interface_refinement import _corners
    return _corners(pc).mean(axis=0)


def _declared_pair(a: Side, b: Side) -> bool:
    """Whether two sides' DECLARED interfaces meet: both declare one, and a piece of either has a point inside it on a
    piece of the other, at the coarser of their coordinate identities."""
    from core.interface_refinement import _on_piece
    ga, gb = _gamma_pieces(a)[0], _gamma_pieces(b)[0]
    if ga is None or gb is None:
        return False
    tol = max(_side_tol(a), _side_tol(b))
    for X, Y in ((ga, gb), (gb, ga)):
        for p in X:
            m = _piece_midpoint(p)[None, :]
            if any(bool(_on_piece(m, q, tol)[0]) for q in Y):
                return True
    return False


def interface_cells_of(side: Side, k: int) -> tuple:
    """(core.interface_refinement.InterfaceCells, None) or (None, why): the side's interface cells at level k, the
    boundary facets of the cells the level DECLARES that lie on the interface it declares (_gamma_pieces), at its
    coordinate identity."""
    memo = side.__dict__.setdefault("_iface_cells", {})
    if k in memo:
        return memo[k]
    from core.declared_cells import CellsUndeclared
    from core import interface_refinement as IR
    try:
        cells, degree = level_cells(side, k)
    except CellsUndeclared as exc:
        memo[k] = (None, f"side {side.name}: {exc}")
        return memo[k]
    if degree == 0:
        from core.declared_cells import P0_SAYS
        memo[k] = (None, f"side {side.name}: its level {k} is of degree 0, and {P0_SAYS}")
        return memo[k]
    pieces, why = _gamma_pieces(side, k)
    S = None
    if pieces is not None:
        head, rows = side.dumps[k]
        X = _coords(head, rows)
        ext = _extent(side) or float(np.ptp(X, axis=0).max()) or 1.0
        try:
            S, why = IR.interface_cells(X, cells, degree, pieces, _coord_tol(_files_digits(side, k), ext, X),
                                        name=side.name)
        except ValueError as exc:
            S, why = None, str(exc)
    memo[k] = (S, None) if S is not None else (None, f"side {side.name}: {why}")
    return memo[k]


def _uncovered(a: Side, b: Side, Sa, Sb, ref) -> str:
    """'' when the two sides' interface cells cover the measure of their declared Gamma, at the coordinate identity
    (in 2-D each end of a piece may sit the identity off, so 2 x the pieces x the identity; in 3-D the identity times
    the perimeter of the pieces); else the account of the part neither covers."""
    from core.interface_refinement import join_smooth, piece_measure
    meas, slack = [], []
    for s, S in ((a, Sa), (b, Sb)):
        pcs = join_smooth(list(S.pieces or []), S.tol)
        m = [piece_measure(p) for p in pcs]
        if not pcs or any(x is None for x in m):
            return ""
        meas.append(float(sum(m)))
        if S.d == 2:
            slack.append(2.0 * len(pcs) * S.tol)
        else:
            per = 0.0
            for p in pcs:
                C_ = _piece_ends(p)
                per += float(np.sum(np.linalg.norm(C_ - np.roll(C_, -1, axis=0), axis=1)))
            slack.append(S.tol * per)
    declared = max(meas)
    if ref.measure >= declared - max(slack):
        return ""
    return (f"the two sides' interface cells cover {ref.measure:.6g} of the declared interface's {declared:.6g}: the "
            f"part neither covers ({declared - ref.measure:.3g}) is not judged, and a statistic over part of the "
            f"interface is not the interface's")


def _own(side: Side, k: int, S, f: str, P, facets, normals=None, rows=None) -> dict:
    """The side's own trace and flux of field f at points P of its interface cells (conormal_flux.own_quantities;
    `normals` where a facet's own normal is not the one at the point, core.interface_refinement.at). `rows`: another
    node layer's values aligned with the level's (slab_layers), read on the same cells."""
    head, rows0 = side.dumps[k]
    rows = rows0 if rows is None else rows
    P = np.asarray(P, float)
    # THE ONE READER: the coefficient the side declares at each point, its region decided by a point inside the cell
    # that holds the point (an interface point may lie on a region's edge)
    where = _cell_points(S.X, S.cells, np.asarray(S.owner, int)[np.asarray(facets, int)])
    spec = coefficients_at(side, f, P, where)
    return CF.own_quantities(S, head, rows, f, {} if spec is None else {f: spec}, P, facets, normals)


def _own_across(side: Side, k: int, S, f: str, P, facets, normals, tr, fl, **printing) -> tuple:
    """(own, trace printing term, flux printing term) of field f at the points P of the side's interface cells: its own
    trace and flux there (_own) and what printing coordinates moves them by (_coordinate_printing, its keywords
    `printing`). A ONE-LAYER SLAB whose layers are on disk (slab_layers) is read across its thickness, as its files of
    point values are (thickness_reading): its trace and its flux there nearest the reported `tr` and `fl` (each
    component; None: the bottom face's), their rounding factors (vb, fb) and the printing terms the Lebesgue constant
    times the largest over the layers; the bottom face alone otherwise."""
    layers = slab_layers(side, k)
    if not layers:
        return (_own(side, k, S, f, P, facets, normals),) + tuple(
            _coordinate_printing(side, k, S, f, P, facets, normals, **printing))
    owns = [_own(side, k, S, f, P, facets, normals, rows=q) for q in layers]
    prs = [_coordinate_printing(side, k, S, f, P, facets, normals, rows=q, **printing) for q in layers]
    lam = _THICKNESS_LEBESGUE[len(layers)]
    own = dict(owns[0])
    n = len(np.asarray(P))
    for key, rep, bound in (("trace", tr, "vb"), ("flux", fl, "fb")):
        vals = [o.get(key) for o in owns]
        if rep is None or any(v is None for v in vals):
            continue
        Rv = np.stack([np.asarray(v, float).reshape(n, -1) for v in vals], axis=1)
        Vr = np.asarray(rep, float).reshape(n, -1)
        if Vr.shape[1] != Rv.shape[2]:
            continue                                  # the component counts differ: said as they are by the caller
        own[key] = thickness_reading(Vr, Rv)[0].reshape(np.shape(vals[0]))
        bs = [o.get(bound) for o in owns]
        if all(b is not None for b in bs):
            own[bound] = lam * np.max(np.abs(np.stack([np.asarray(b, float) for b in bs])), axis=0)
    ct = lam * np.max(np.stack([np.abs(np.asarray(p_[0], float)) for p_ in prs]), axis=0)
    cq = (None if any(p_[1] is None for p_ in prs) else
          lam * np.max(np.stack([np.abs(np.asarray(p_[1], float)) for p_ in prs]), axis=0))
    return own, ct, cq


def _no_flux_why(side: Side, f: str, own: dict) -> str:
    return own.get("why") or (f"side {side.name} states no coefficient for field {f} in its config.json (k for a "
                              f"scalar field; lam and mu, or E and nu, for a displacement), so the outward conormal "
                              f"flux of its own field cannot be computed")


def pair_statistics(a: Side, b: Side, k: int) -> tuple:
    """({field: statistics}, None) or (None, why): the transmission statistics of two sides at level k (decision D2),
    for every field both dumps hold: the trace jump ||u_A - u_B|| / S(u_A, u_B) and the flux mismatch
    ||q_A + q_B|| / S(q_A, q_B) of the two sides' OWN fields (conormal_flux.own_quantities: each side's field by its
    own element's shape functions, its own-element outward conormal flux), as exact L2(Gamma) integrals over the
    common refinement of the two sides' interface cells (core.interface_refinement.refinement: the (k+2)-point Gauss
    rule of each sub-cell, k the larger of the two degrees); the zero floor against the larger of the two sides'
    domain norms (_pair_norms). Per field: "trace_jump", "flux_mismatch" (None where undefined, "why_trace" /
    "why_flux" saying why), "norms" and "flux_norms" (the two traces' and fluxes' norms: the iteration allowances),
    "inner" (the integral of q_A . q_B: positive when the two fluxes carry one sign), "n" (Gauss points), "n_sub"
    (sub-cells),
    "precision_trace" / "precision_flux" (what the dumps' printing and the evaluation in double precision alone can
    move the statistic by: each side's eps, _eps_of, times the norm of its own quantity's rounding factor,
    conormal_flux.own_quantities, over the pooled norm). None with the reason when a side declares no cells or no
    interface, or the two interfaces do not cover each other."""
    try:
        return _pair_statistics(a, b, k)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, f"the interface cells cannot be evaluated: {exc}"


def _pair_statistics(a: Side, b: Side, k: int) -> tuple:
    from core import interface_refinement as IR
    from tools.interface_stats import field_mismatch, flux_mismatch, norm, pooled, why_undefined
    Sa, wa = interface_cells_of(a, k)
    Sb, wb = interface_cells_of(b, k)
    if Sa is None or Sb is None:
        return None, "; ".join(w for w in (wa, wb) if w)
    ref, why = IR.refinement(Sa, Sb, max(Sa.degree, Sb.degree), names=(f"side {a.name}", f"side {b.name}"))
    if ref is None:
        return None, why
    # THE PART OF THE DECLARED GAMMA THAT NEITHER SIDE COVERS IS NAMED (curved-interface decision D6): the statistics
    # are integrals over the whole declared interface, so a part both sides' cells leave out is not judged
    gap = _uncovered(a, b, Sa, Sb, ref)
    if gap:
        return None, gap
    W = ref.W
    # each side's value and gradient at a point: a sum over the nodes of its cell, the gradient's d more products
    ea, eb = (_eps_of(_dump_file(s, k), max(len(c) for c in S.cells) + S.d, s, basis=_keys_basis(S.keys))
              for s, S in ((a, Sa), (b, Sb)))
    out = {}
    for f in sorted(set(CF.fields_of(a.dumps[k][0])) & set(CF.fields_of(b.dumps[k][0]))):
        oa, ob = _own(a, k, Sa, f, *IR.at(ref, "a")), _own(b, k, Sb, f, *IR.at(ref, "b"))
        un, qn = _pair_norms(a, b, k, f)
        rec = {"n": len(W), "n_sub": ref.n_sub, "trace_jump": None, "flux_mismatch": None}
        out[f] = rec
        TA, TB = (np.asarray(o["trace"], float).reshape(len(W), -1) for o in (oa, ob))
        if TA.shape != TB.shape:
            rec["why_trace"] = rec["why_flux"] = (f"field {f} has {TA.shape[1]} component(s) on side {a.name} and "
                                                  f"{TB.shape[1]} on side {b.name}")
            continue
        rec["trace_jump"] = field_mismatch(TA, TB, W, field_norm=un)
        su = pooled(TA, TB, w=W)
        if rec["trace_jump"] is None:
            rec["why_trace"] = why_undefined(f"the trace jump of {f}", su, un)
        rec["norms"] = (norm(TA, W), norm(TB, W))
        # EACH SIDE'S PRINTED NODES: its own field at a point of the common refinement is read on its printed cells,
        # its flux through their Jacobian and normal (_coordinate_printing; the points themselves are computed, not
        # printed)
        (cta, cqa), (ctb, cqb) = (_coordinate_printing(s, k, S_, f, *IR.at(ref, w)) for s, S_, w in
                                  ((a, Sa, "a"), (b, Sb, "b")))
        if su > 0.0:
            rec["precision_trace"] = (ea * norm(oa["vb"], W) + eb * norm(ob["vb"], W) + norm(cta, W)
                                      + norm(ctb, W)) / su
        if oa["flux"] is None or ob["flux"] is None:
            rec["why_flux"] = "; ".join(_no_flux_why(s, f, o) for s, o in ((a, oa), (b, ob)) if o["flux"] is None)
            continue
        QA, QB = (np.asarray(o["flux"], float).reshape(len(W), -1) for o in (oa, ob))
        rec["flux_mismatch"] = flux_mismatch(QA, QB, W, field_norm=qn)
        sq = pooled(QA, QB, w=W)
        if rec["flux_mismatch"] is None:
            rec["why_flux"] = why_undefined(f"the flux mismatch of {f}", sq, qn)
        rec["inner"] = float(np.sum(W[:, None] * QA * QB))
        rec["flux_norms"] = (norm(QA, W), norm(QB, W))                # the flux mismatch's iteration allowance
        if sq > 0.0:
            rec["precision_flux"] = (ea * norm(oa["fb"], W) + eb * norm(ob["fb"], W)
                                     + sum(0.0 if c_ is None else norm(c_, W) for c_ in (cqa, cqb))) / sq
    if not out:
        return None, "the two sides' dumps hold no field in common"
    return out, None


def _own_level_change(side: Side, fine: int, coarse: int, f: str) -> dict:
    """{"trace": change, "flux": change} of the side's own trace and own flux of field f between two levels: the
    level change ||x_fine - x_coarse|| / S(x_fine, x_coarse) (interface_stats.level_change), integrated exactly over
    the common refinement of the two levels' interface cells; a quantity that cannot be read is left out."""
    from core import interface_refinement as IR
    from tools.interface_stats import level_change
    Sf, _w1 = interface_cells_of(side, fine)
    Sc, _w2 = interface_cells_of(side, coarse)
    if Sf is None or Sc is None:
        return {}
    memo = side.__dict__.setdefault("_level_refinement", {})
    try:
        if (fine, coarse) not in memo:
            memo[(fine, coarse)] = IR.refinement(Sf, Sc, max(Sf.degree, Sc.degree),
                                                 names=(f"level {fine}", f"level {coarse}"))[0]
        ref = memo[(fine, coarse)]
        if ref is None:
            return {}
        of, oc = _own(side, fine, Sf, f, *IR.at(ref, "a")), _own(side, coarse, Sc, f, *IR.at(ref, "b"))
    except (ValueError, np.linalg.LinAlgError):
        return {}
    un, qn = domain_norms(side, fine, f)
    out = {}
    for key, fn in (("trace", un), ("flux", qn)):
        if of[key] is not None and oc[key] is not None:
            m = level_change(np.asarray(of[key], float).reshape(len(ref.W), -1),
                             np.asarray(oc[key], float).reshape(len(ref.W), -1), ref.W, field_norm=fn)
            if m is not None:
                out[key] = float(m)
    return out


def _interface_identity(side: Side, k: int) -> float:
    """THE COORDINATE IDENTITY AT WHICH AN INTERFACE FILE'S POINTS ARE READ at level k (_reported_on_cells: matched to
    the nodes of the side's interface cells, or located on them): the larger of the interface cells' own identity
    (interface_cells_of) and the side's declared one (_side_tol); the side's alone where its interface cells cannot
    be formed. One definition for the statistic and for the repeated rows of a handed-in file (_interface_hand_in_why)."""
    S, _why = interface_cells_of(side, k)
    return max(S.tol, _side_tol(side)) if S is not None else _side_tol(side)


def _reported_on_cells(side: Side, k: int, path: Path | None = None, hand_in: bool = False) -> tuple:
    """({field: record}, None) or (None, why): what the side REPORTS in its interface_level<k>.csv against its own
    field. Where the file gives its values at the nodes of the side's own interface cells (its rows are those nodes,
    each once, at the coordinate identity), the reported trace and flux are fields on those cells (each facet's shape
    functions times its nodes' values), and each statistic, ||r - u|| / S(r, u) with u the side's own trace or
    own-element flux, is integrated exactly by the (k+2)-point Gauss rule of each cell. Where its rows are a point set
    (the points a task prescribes), the statistic is the discrete L2 norm with the weights the side declares for them
    (_reported_at_points). A record: "trace" and, where the file reports a flux, "flux" (the statistic; None where
    undefined, "why_trace" / "why_flux" saying why; NO_OWN_FLUX where the side states no coefficient; BEND, for the
    flux, where cells of two declared pieces of the interface with different normals share a node), "flipped" (the
    reported flux has the sign opposite to its own), "precision_trace" / "precision_flux" (what the two files'
    printing and the evaluation in double precision alone can move the statistic by). `path`: another interface file
    of the side's at level k, a file it hands in (hand_in_checks; development round 4), read the same way. The weights
    of its points are read in the one order of file_declaration (_declared_point_weights: the side's folders first,
    wherever the file lies). `hand_in`: a file the side hands in, whose printed values are read with the print digits
    declared for the file itself in that order (file_print_digits; the side's own file and its dump with the side's), and
    whose points, where no weights are read for them, are judged by the pointwise rule (_reported_at_points)."""
    try:
        return _reported_on_cells_of(side, k, path, hand_in)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, f"the interface cells cannot be evaluated: {exc}"


def _reported_on_cells_of(side: Side, k: int, path: Path | None = None, hand_in: bool = False) -> tuple:
    from scipy.spatial import cKDTree
    from core import interface_refinement as IR
    from tools.interface_stats import field_mismatch, norm, pooled, why_undefined
    path = _interface_file(side, k) if path is None else Path(path)
    head, rows = side.dumps[k]
    d = _coords(head, rows).shape[1]
    P, rep, rwhy = CF.reported_rows(path, d)
    if P is None:
        return None, rwhy
    own_fields = CF.fields_of(head)
    fields = [f for f in rep if f in own_fields]
    S, swhy = interface_cells_of(side, k)
    if S is None:
        return {f: {"trace": None, "why_trace": swhy, **({"flux": None, "why_flux": swhy}
                                                       if rep[f][1] is not None else {})} for f in fields}, None
    nodes = np.unique(np.concatenate(S.facets))
    tol = _interface_identity(side, k)
    dist, j = cKDTree(S.X[nodes]).query(P)
    if len(P) != len(nodes) or np.any(dist > tol) or len(np.unique(j)) != len(j):
        return _reported_at_points(side, k, S, path, P, rep, fields, tol, hand_in), None
    if "on_cells" not in S.memo:
        S.memo["on_cells"] = IR.on_own_cells(S)
    ref, PHI = S.memo["on_cells"]
    # a node of cells on two declared pieces of the interface whose outward normals differ (a bend): two normals there
    at_node: dict = {}
    for f, nf in enumerate(S.facets):
        for i in nf:
            at_node.setdefault(int(i), []).append(f)
    bend = any(S.piece[f] != S.piece[g] and 1.0 - float(IR.piece_normal(S, f, S.X[i]) @ IR.piece_normal(S, g, S.X[i]))
               > _REL_FLOOR for i, fs in at_node.items() for f in fs for g in fs)
    W = ref.W
    e_if = _eps_of(path, max(len(c) for c in S.facets), side, basis=_keys_basis(S.fkeys),
                   digits=file_print_digits(path, side.dir, side.cfg)[0] if hand_in else None)  # a facet's values
    e_d = _eps_of(_dump_file(side, k), max(len(c) for c in S.cells) + S.d, side,
                  basis=_keys_basis(S.keys))                                     # the own field's cell
    # THE FLOOR OF THIS ROUTE IS THE POINT-SET ROUTE'S (_reported_at_points), one floor for one quantity: the file's
    # printing, this check's evaluation of the own field and the code's own (gamma_code, e_c), and the printing of the
    # cells' nodes (_coordinate_printing). Both the reported and the own quantity are read at the reference Gauss
    # points of the side's interface cells (`at_reference`): the trace keeps its moved-point term, since the point the
    # own field is read at is computed and rounded; for the flux the nodes act on the own flux through the
    # Jacobian and the facet's normal, a term of size e |X| / h |grad u_h| (measured on the scikit-fem elastic
    # contract's own interface file of a right side at print_digits 10, five levels: the statistic doubles with each
    # level, 1.1e-09 to 1.5e-08, as that term does, and is flat at the printing of the values alone, 2e-10 to 4e-10,
    # where the dump's node coordinates are exact).
    e_c = e_d + _gamma(max(len(c) for c in S.cells) + S.d + _keys_basis(S.keys))
    out = {}
    for f in fields:
        tr, fl = rep[f]
        R = np.zeros((len(S.X), tr.shape[1]))
        R[nodes[j]] = tr
        rt = IR.nodal_on_facets(PHI, R)
        Rq = None
        if fl is not None:
            Rq = np.zeros((len(S.X), fl.shape[1]))
            Rq[nodes[j]] = fl
        # the own trace and flux (a one-layer slab's across its thickness, nearest the reported: _own_across)
        own, ct, cq = _own_across(side, k, S, f, *IR.at(ref, "a"), rt,
                                  None if Rq is None else IR.nodal_on_facets(PHI, Rq), at_reference=True, code=True)
        un, qn = domain_norms(side, k, f)
        rec: dict = {"route": "the interface cells' own nodes"}
        out[f] = rec
        ot = np.asarray(own["trace"], float).reshape(len(W), -1)
        if rt.shape != ot.shape:
            rec["trace"], rec["why_trace"] = None, (f"the file reports {rt.shape[1]} component(s) of field {f}, the "
                                                    f"dump holds {ot.shape[1]}")
        else:
            rec["trace"] = field_mismatch(rt, ot, W, field_norm=un)
            st = pooled(rt, ot, w=W)
            if rec["trace"] is None:
                rec["why_trace"] = why_undefined("the reported-trace statistic", st, un)
            if st > 0.0:
                rec["precision_trace"] = (e_if * norm(IR.nodal_on_facets(PHI, R, absolute=True), W)
                                          + e_c * norm(own["vb"], W) + norm(ct, W)) / st
        if fl is None:
            continue
        if bend:
            rec["flux"] = BEND
            continue
        if own["flux"] is None:
            rec["flux"] = NO_OWN_FLUX                    # the side reports a flux; its own field's cannot be computed
            if own.get("why"):
                rec["why_flux"] = own["why"]             # its declared model's traction is not computed, and why
            continue
        rq, oq = IR.nodal_on_facets(PHI, Rq), np.asarray(own["flux"], float).reshape(len(W), -1)
        if rq.shape != oq.shape:
            rec["flux"], rec["why_flux"] = None, (f"the file reports {rq.shape[1]} flux component(s) of field {f}, "
                                                  f"its own flux has {oq.shape[1]}")
            continue
        rec["flux"] = field_mismatch(rq, oq, W, field_norm=qn)
        sq = pooled(rq, oq, w=W)
        if rec["flux"] is None:
            rec["why_flux"] = why_undefined("the reported-flux statistic", sq, qn)
        rec["flipped"] = float(np.sum(W[:, None] * rq * oq)) < 0.0      # reported against its own: opposite sign
        if sq > 0.0:
            rec["precision_flux"] = (e_if * norm(IR.nodal_on_facets(PHI, Rq, absolute=True), W)
                                     + e_c * norm(own["fb"], W) + (0.0 if cq is None else norm(cq, W))) / sq
    return out, None


def _declared_point_weights(side: Side, path: Path, P) -> tuple:
    """(weights aligned with the points P of the side's interface file at `path`, None) or (None, why): the weights
    declared for them, by the one reader of the weights of a file's points (result_audit.file_points_weights: the CSV
    file "interface_weights" names, rows x, y(, z), w, the weights of the quadrature its points belong to, e.g. the
    Gauss weights times the cell's length or area; in the config.json that declares it for the file in the one order of
    file_declaration, the side's folders first, wherever the file lies; each row matched to its point at the file's
    coordinate identity). No weight is reconstructed from where the points lie; _NO_WEIGHTS_SAYS where none are
    declared."""
    from tools import result_audit as RA
    W, why = RA.file_points_weights(P, [path], "interface", side.dir, RA.points_key_decimals([path], P), side.cfg)
    if W is None and RA.WEIGHTS_NOT_DECLARED in str(why):
        return None, _NO_WEIGHTS_SAYS
    return W, why


def _reported_at_points(side: Side, k: int, S, path: Path, P, rep: dict, fields: list, tol: float,
                        hand_in: bool = False) -> dict:
    """{field: record} of a side's interface file whose rows are a point set (not the nodes of its interface cells),
    the record of _reported_on_cells: each statistic ||r - u|| / S(r, u) is the discrete L2 norm with the weights
    the side DECLARES for its points (_declared_point_weights; decision D1), r what the file reports at a point and u
    its own trace or own-element outward conormal flux there, read from the cell of its interface cell that holds the
    point by that cell's own shape functions (core.interface_refinement.facets_at, conormal_flux.own_quantities).
    With a point on none of its interface cells each statistic is None and says why. Without weights read for its
    points -- the side's own file or one it hands in (`hand_in`) alike -- THE POINTWISE RULE of the files of point
    values (consistency.hand_in; _hand_in_level's point-set route, one rule for every family): each record carries
    "pointwise", the weights' key and why none were read ("weights_why"; "weights_unread" where a declared table
    could not be read at the points), the statistic with uniform weights as information, and per quantity its value
    farthest beyond its own floor ("worst_trace", "worst_flux": _worst_over_floor of the per-point terms the floor's
    norms are taken of, |r - u| against e_F |r| + (e_D + gamma_code) vb + |c| at each point). THE FLOOR, one with the
    files of point values' (_hand_in_floor): the file's printing e_F |r|, the two evaluations of the value from the
    nodal values of the cell that holds the point -- this check's, e_D (the dump's printing and its rounding), and the
    code's own, gamma_code -- times what rounding the nodal values moves it by (vb, fb), and the points' and nodes'
    printing (|c|, _coordinate_printing)."""
    from core import interface_refinement as IR
    from tools.interface_stats import field_mismatch, norm, pooled, why_undefined

    def _none(why):
        return {f: {"trace": None, "why_trace": why, **({"flux": None, "why_flux": why}
                                                      if rep[f][1] is not None else {})} for f in fields}
    W, wwhy = _declared_point_weights(side, path, P)
    pointwise = W is None                          # its points carry no weights read: the pointwise rule decides
    at, awhy = IR.facets_at(S, P, tol)
    if at is None:
        return _none(awhy)
    face, Q = at
    head, rows = side.dumps[k]
    if pointwise:
        W = np.ones(len(P))                        # the uniform weights only form the information the record carries
    e_if = _eps_of(path, 0, side, digits=file_print_digits(path, side.dir, side.cfg)[0] if hand_in else None)
    # (a value the file prints at a point: a handed-in file's own declared digits, file_print_digits)
    e_d = _eps_of(_dump_file(side, k), max(len(c) for c in S.cells) + S.d, side,
                  basis=_keys_basis(S.keys))                                     # the own field's cell
    # THE CODE'S OWN EVALUATION OF THE VALUE IT PRINTED at the point, from its nodal values in the same cell: the same
    # sum without the reading, gamma_(n + d + c) (_hand_in_floor's gamma_code; the math referee, 20 Nov 2026: one floor
    # for one quantity, where this floor counted the checker's evaluation alone)
    e_c = e_d + _gamma(max(len(c) for c in S.cells) + S.d + _keys_basis(S.keys))
    out = {}
    for f in fields:
        tr, fl = rep[f]
        # the own trace and flux (a one-layer slab's across its thickness, nearest the reported: _own_across); THE
        # PRINTED POINTS AND NODES: the file prints each point, the dump its nodes, and the own field is read at the
        # printed point on the printed cells, its flux through their Jacobian and normal (_coordinate_printing)
        mine, ct, cq = _own_across(side, k, S, f, Q, face, None, tr, fl, printed_points=True, code=True)
        un, qn = domain_norms(side, k, f)
        rec: dict = {"route": "a point set, every value within its own floor" if pointwise else
                              "a point set, with its declared weights"}
        if pointwise:
            rec.update({"pointwise": True, "weights_key": "interface_weights", "weights_why": wwhy,
                        "weights_unread": "" if wwhy == _NO_WEIGHTS_SAYS else str(wwhy)})
        out[f] = rec
        rt, ot = np.asarray(tr, float).reshape(len(W), -1), np.asarray(mine["trace"], float).reshape(len(W), -1)
        if rt.shape != ot.shape:
            rec["trace"], rec["why_trace"] = None, (f"the file reports {rt.shape[1]} component(s) of field {f}, the "
                                                    f"dump holds {ot.shape[1]}")
        else:
            rec["trace"] = field_mismatch(rt, ot, W, field_norm=un)
            st = pooled(rt, ot, w=W)
            if rec["trace"] is None:
                rec["why_trace"] = why_undefined("the reported-trace statistic", st, un)
            if st > 0.0:
                rec["precision_trace"] = (e_if * norm(rt, W) + e_c * norm(mine["vb"], W) + norm(ct, W)) / st
            if pointwise:
                rec["worst_trace"] = _worst_over_floor(rt - ot, e_if * np.linalg.norm(rt, axis=1)
                                                       + e_c * np.abs(mine["vb"]) + np.abs(ct), P)
        if fl is None:
            continue
        if mine["flux"] is None:
            rec["flux"] = NO_OWN_FLUX                    # the side reports a flux; its own field's cannot be computed
            if mine.get("why"):
                rec["why_flux"] = mine["why"]            # its declared model's traction is not computed, and why
            continue
        rq, oq = np.asarray(fl, float).reshape(len(W), -1), np.asarray(mine["flux"], float).reshape(len(W), -1)
        if rq.shape != oq.shape:
            rec["flux"], rec["why_flux"] = None, (f"the file reports {rq.shape[1]} flux component(s) of field {f}, "
                                                  f"its own flux has {oq.shape[1]}")
            continue
        rec["flux"] = field_mismatch(rq, oq, W, field_norm=qn)
        sq = pooled(rq, oq, w=W)
        if rec["flux"] is None:
            rec["why_flux"] = why_undefined("the reported-flux statistic", sq, qn)
        rec["flipped"] = float(np.sum(W[:, None] * rq * oq)) < 0.0      # reported against its own: opposite sign
        if sq > 0.0:
            rec["precision_flux"] = (e_if * norm(rq, W) + e_c * norm(mine["fb"], W)
                                     + (0.0 if cq is None else norm(cq, W))) / sq
        if pointwise:
            rec["worst_flux"] = _worst_over_floor(rq - oq, e_if * np.linalg.norm(rq, axis=1)
                                                  + e_c * np.abs(mine["fb"]) + (0.0 if cq is None else np.abs(cq)), P)
    return out


def _extent(side: Side) -> float | None:
    """The extent of the side's DECLARED domain (its box's largest side; a disk's diameter; the regions' or the declared
    boundary's bounding box), the scale of every coordinate identity; the nodes' spread only where it declares none."""
    d = 3 if side.dumps and _coords(*side.dumps[max(side.dumps)]).shape[1] == 3 else 2
    cfg = side.cfg
    try:
        if cfg.get("radius") is not None and cfg.get("center") is not None:
            return 2.0 * float(cfg["radius"]) or None
        if isinstance(cfg.get("regions"), list) and cfg["regions"]:
            keys = ["x", "y", "z"][:d]
            return max(max(float(r[f"{a}1"]) for r in cfg["regions"]) - min(float(r[f"{a}0"]) for r in cfg["regions"])
                       for a in keys) or None
        b = cfg.get("boundary")
        if b is not None:
            V = np.asarray(b["vertices"], float) if isinstance(b, dict) else np.asarray(
                [v for loop in (b if (b and isinstance(b[0], list) and b[0] and not isinstance(b[0][0], (int, float)))
                                else [b]) for v in loop if not isinstance(v, dict)], float)
            return float(np.ptp(V, axis=0).max()) or None
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    box = _box_of(side, d)
    if box is not None:
        return max(hi - lo for lo, hi in box) or None
    if side.dumps:
        return float(np.ptp(_coords(*side.dumps[max(side.dumps)]), axis=0).max()) or None
    return None


def _magnitude(side: Side) -> float:
    """The largest |coordinate| of the side's DECLARED domain (the declarations _extent reads; the nodes' only where it
    declares none): with _extent, the scale of the coordinate identity (interface_stats.coord_tol)."""
    d = 3 if side.dumps and _coords(*side.dumps[max(side.dumps)]).shape[1] == 3 else 2
    cfg = side.cfg
    keys = ["x", "y", "z"][:d]
    try:
        if cfg.get("radius") is not None and cfg.get("center") is not None:
            return max(abs(float(c)) for c in cfg["center"]) + abs(float(cfg["radius"]))
        if isinstance(cfg.get("regions"), list) and cfg["regions"]:
            return max(abs(float(r[f"{a}{e}"])) for r in cfg["regions"] for a in keys for e in "01")
        b = cfg.get("boundary")
        if b is not None:
            V = np.asarray(b["vertices"], float) if isinstance(b, dict) else np.asarray(
                [v for loop in (b if (b and isinstance(b[0], list) and b[0] and not isinstance(b[0][0], (int, float)))
                                else [b]) for v in loop if not isinstance(v, dict)], float)
            return float(np.abs(V).max())
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    box = _box_of(side, d)
    if box is not None:
        return max(max(abs(lo), abs(hi)) for lo, hi in box)
    if side.dumps:
        return float(np.abs(_coords(*side.dumps[max(side.dumps)])).max())
    return 0.0


def _pair_norms(a: Side, b: Side, k: int, f: str) -> tuple:
    """(field norm, flux norm) of field f at level k for the zero floor of a statistic of the pair: the larger of
    the two sides' domain norms (domain_norms); a flux norm None when neither side states its coefficient."""
    na, nb = domain_norms(a, k, f), domain_norms(b, k, f)
    un = max([x for x in (na[0], nb[0]) if x is not None], default=None)
    qn = max([x for x in (na[1], nb[1]) if x is not None], default=None)
    return un, qn


def interface_checks(a: Side, b: Side, levels: list[int], tol: float | None, tol_why: str = "") -> list[C.Check]:
    """The interface checks of one pair of sides over the levels, in two or three dimensions (decision D2): the
    transmission conditions on the two OWN fields, integrated exactly over the common refinement of the two sides'
    interface cells (pair_statistics: trace_jump, flux_mismatch), and each side's reported trace and flux against its
    own field's (_reported_on_cells: reported_trace, reported_flux; at the nodes of its own interface cells, or at the
    points of its file with the weights it declares for them). No fixed probe point enters the transmission
    statistics. The floor of each level is its own (core.consistency.rate_rule): the iteration allowance of the trace
    jump and of the flux mismatch, the coupling tolerance `tol` in the stop test's norm (core.consistency.
    iteration_allowance, from that level's two traces' or fluxes' norms), and the files' printing precision at that
    level. `tol_why`: why `tol` is None where the sides state it but it is not determined (declared_coupling_tol)."""
    pair = f"interface {a.name}|{b.name}"
    series: dict = {}                # (field, statistic) -> {level: value}
    whys: dict = {}                  # (field, statistic) -> {level: why the value is undefined}
    level_why: dict = {}             # level -> why no statistic of the pair could be computed there
    npts: dict = {}                  # field -> Gauss points at the finest level
    nsub: dict = {}                  # field -> sub-cells of the common refinement at the finest level
    adds: dict = {}                  # field -> the two own fluxes carry one sign (their sum exceeds their difference)
    tnorms: dict = {}                # (field, statistic) -> {level: the two quantities' norms} (its allowance)
    prec: dict = {}                  # (field, statistic) -> {level: the dumps' printing precision}
    rep: dict = {}                   # (side, field, statistic) -> {level: value, None, BEND or NO_OWN_FLUX}
    rep_why: dict = {}               # (side, field, statistic) -> {level: why}
    rep_prec: dict = {}              # (side, field, statistic) -> {level: the files' printing precision}
    rep_pw: dict = {}                # (side, field, statistic) -> {level: the pointwise rule's record}
    unread: dict = {}                # (side, level) -> why its interface file cannot be compared at that level
    flipped: dict = {}               # (side, field) -> its reported flux has the opposite sign of its own field's
    fin = levels[-1]
    for k in levels:
        # THE TRANSMISSION CONDITIONS on the two sides' own fields, over the common refinement of their interface
        # cells
        st, why = pair_statistics(a, b, k)
        if st is None:
            level_why[k] = why
            for f in sorted(set(CF.fields_of(a.dumps[k][0])) & set(CF.fields_of(b.dumps[k][0]))):
                for stat in ("trace_jump", "flux_mismatch"):
                    series.setdefault((f, stat), {})[k] = None
        else:
            for f, r in st.items():
                for stat, wk in (("trace_jump", "why_trace"), ("flux_mismatch", "why_flux")):
                    series.setdefault((f, stat), {})[k] = r.get(stat)
                    if r.get(wk):
                        whys.setdefault((f, stat), {})[k] = r[wk]
                # THE FLOOR OF EACH LEVEL: its own traces' and fluxes' norms (the iteration allowance) and its own
                # printing
                tnorms.setdefault((f, "trace_jump"), {})[k] = r.get("norms")
                tnorms.setdefault((f, "flux_mismatch"), {})[k] = r.get("flux_norms")
                prec.setdefault((f, "trace_jump"), {})[k] = r.get("precision_trace")
                prec.setdefault((f, "flux_mismatch"), {})[k] = r.get("precision_flux")
                if k == fin:
                    adds[f] = r.get("inner") is not None and r["inner"] > 0.0
                    npts[f], nsub[f] = r["n"], r["n_sub"]
        # PROVENANCE: what each side reports at the nodes of its own interface cells against its own field
        for s in (a, b):
            got, rwhy = _reported_on_cells(s, k)
            if got is None:
                unread[(s.name, k)] = rwhy
                continue
            for f, rec in got.items():
                for stat, key in (("reported_trace", "trace"), ("reported_flux", "flux")):
                    if key not in rec:
                        continue             # the side reports no flux column: nothing to compare
                    rep.setdefault((s.name, f, stat), {})[k] = rec[key]
                    if rec.get(f"why_{key}"):
                        rep_why.setdefault((s.name, f, stat), {})[k] = rec[f"why_{key}"]
                    rep_prec.setdefault((s.name, f, stat), {})[k] = rec.get(f"precision_{key}")
                    if rec.get("pointwise"):         # no weights read for its points (_reported_at_points)
                        rep_pw.setdefault((s.name, f, stat), {})[k] = {
                            "level": k, "file": _interface_file(s, k).name, "pointwise": True,
                            "worst": rec.get(f"worst_{key}"), "value": rec[key], "floor": rec.get(f"precision_{key}"),
                            **{x: rec.get(x) for x in ("weights_key", "weights_why", "weights_unread")}}
                if k == fin:
                    flipped[(s.name, f)] = bool(rec.get("flipped"))

    def _said(per_level: dict, at: list) -> str:
        """Each level's reason, once, with the levels it holds at."""
        by: dict = {}
        for k in at:
            by.setdefault(per_level.get(k) or "the statistic could not be computed", []).append(str(k))
        return "; ".join(f"{w} (level {', '.join(ls)})" for w, ls in by.items())[:900]

    out = []
    if not series:
        out.append(C.Check("interface", pair, C.NOT_CHECKABLE, "the interface statistics cannot be computed: "
                           + (_said(level_why, sorted(level_why)) if level_why else
                              "the two sides' dumps hold no field in common")))
    # THE LEVEL CHANGE OF EACH STATISTIC'S OWN QUANTITY AT THE INTERFACE: each side's own trace, and its own flux,
    # between the two finest levels, over the common refinement of the two levels' interface cells; the larger of
    # the two sides' (reported with the check)
    change: dict = {}                # (field, "trace" | "flux") -> level change
    if len(levels) >= 2:
        for f in sorted({f for f, _s in series} | {f for _n, f, _s in rep}):
            got = [_own_level_change(s, levels[-1], levels[-2], f) for s in (a, b)]
            for key in ("trace", "flux"):
                if all(key in g for g in got):
                    change[(f, key)] = max(g[key] for g in got)
    hs = [a.h.get(k) for k in levels]
    for (f, stat), by in sorted(series.items()):
        vals = [by.get(k) for k in levels]
        own = "flux" if stat == "flux_mismatch" else "trace"
        subj = f"{pair}, field {f}, {stat}"
        if any(v is None for v in vals):
            at = [k for k, v in zip(levels, vals) if v is None]
            out.append(C.Check("interface", subj, C.NOT_CHECKABLE,
                               _said({**level_why, **whys.get((f, stat), {})}, at)))
            continue
        pa, pb = _orders(a, f, own), _orders(b, f, own)
        # THE ITERATION ALLOWANCE of the trace jump and of the flux mismatch at each level: the coupling tolerance in
        # the stop test's norm, from that level's own two traces or fluxes (its numbers at the finest level reported)
        al, al_nums = (([C.iteration_allowance(tol, tnorms.get((f, stat), {}).get(k), tol_why)[0] for k in levels],
                        C.iteration_allowance(tol, tnorms.get((f, stat), {}).get(fin), tol_why)[1])
                       if stat in C.ITERATED else (None, None))
        # THE PRECISION THE DUMPS STATE: each printed nodal value carries at most eps = 0.5 10^(1 - nd) of itself,
        # and evaluating the field at a point in double precision adds gamma_n of the sum of its terms (_eps_of), which
        # moves the trace at a point by at most eps sum_a |phi_a| |u_a| and the flux by at most eps |A|
        # sum_a |grad phi_a| |u_a| (conormal_flux.own_quantities); both sides', over the pooled norm
        c = C.interface(subj, stat, vals, tol,
                        rate=None if pa is None or pb is None else min(pa, pb), n_points=npts.get(f, 1), h=hs,
                        level_change=change.get((f, own)), allowance=al, allowance_numbers=al_nums,
                        precision=[prec.get((f, stat), {}).get(k) for k in levels],
                        rate_why="; ".join(f"side {sd_.name}: {_orders_why(sd_, f, own)}"
                                           for sd_, p_ in ((a, pa), (b, pb)) if p_ is None))
        c.numbers["subcells"] = nsub.get(f)
        if c.status == C.FAIL:
            c.numbers["remedy"] = (_TRACE_REMEDY if stat == "trace_jump" else
                                   _FLUX_ADDS_REMEDY if adds.get(f) else _FLUX_REMEDY)
        out.append(c)
    for (sname, f, stat), by in sorted(rep.items()):
        vals = [by.get(k) for k in levels]
        subj = f"side {sname}, field {f}, {stat}"
        na = [v for v in vals if isinstance(v, str) and v in _NOT_APPLICABLE_SAYS]
        if len(na) == len(vals) and len(set(na)) == 1:
            out.append(C.Check("interface", subj, C.NOT_APPLICABLE, _NOT_APPLICABLE_SAYS[na[0]]))
            continue
        if any(v == NO_OWN_FLUX for v in vals):
            # where the side states its coefficient and its declared model's traction is not computed (a viscoelastic
            # side, a finite-strain declaration the traction cannot take: _flux_kinematics), the reason is that one
            at = [k for k, v in zip(levels, vals) if v == NO_OWN_FLUX]
            said = {k: w for k, w in rep_why.get((sname, f, stat), {}).items() if k in at}
            out.append(C.Check("interface", subj, C.NOT_CHECKABLE,
                               ("the side reports a flux, and the outward conormal flux of its own field is not "
                                "computed: " + _said(said, at)) if said else
                               "the side reports a flux, and the outward conormal flux of its own field needs its "
                               "coefficient in its config.json"))
            continue
        if any(v is None or isinstance(v, str) for v in vals):
            at = [k for k, v in zip(levels, vals) if v is None or isinstance(v, str)]
            per = {k: (_NOT_APPLICABLE_SAYS[by[k]] if by.get(k) in _NOT_APPLICABLE_SAYS else
                       (rep_why.get((sname, f, stat), {}).get(k) or unread.get((sname, k)) or
                        f"its interface_level{k}.csv reports no such value")) for k in at}
            out.append(C.Check("interface", subj, C.NOT_CHECKABLE, _said(per, at)))
            continue
        pw = rep_pw.get((sname, f, stat), {})
        if pw:
            # NO WEIGHTS READ FOR ITS POINTS: THE POINTWISE RULE, the one implementation of the files of point values and
            # the interface files handed in (consistency.hand_in, on the records of _reported_at_points): PASS where
            # every value of every level lies within its own floor, which bounds the weighted statistic for any
            # weights; else NOT_CHECKABLE naming the key (the coordinator's decision of 20 Nov 2026: one rule for one
            # quantity, the side's own file and the file it hands in)
            h_ = C.hand_in(subj, [pw.get(k) or {"level": k, "file": _interface_file(a if sname == a.name else b, k).name,
                                                "value": v, "floor": rep_prec.get((sname, f, stat), {}).get(k)}
                                  for k, v in zip(levels, vals)])
            out.append(C.Check("interface", subj, h_.status, h_.reason, {**h_.numbers, "statistic": stat}))
            continue
        own = "flux" if stat == "reported_flux" else "trace"
        sd = a if sname == a.name else b
        # the two files' printing and the evaluation: the reported values by eps_if of themselves through the cells'
        # shape functions, the own field's by eps_dump (conormal_flux.own_quantities, _eps_of), over the pooled norm
        c = C.interface(subj, stat, vals, tol, rate=_orders(sd, f, own), n_points=npts.get(f, 1), h=hs,
                        level_change=change.get((f, own)),
                        precision=[rep_prec.get((sname, f, stat), {}).get(k) for k in levels],
                        rate_why=_orders_why(sd, f, own))
        if c.status == C.FAIL:
            c.numbers["remedy"] = ((_REPORTED_FLIPPED_REMEDY if flipped.get((sname, f)) else
                                    _REPORTED_FLUX_REMEDY + " " + _REPORTED_REMEDY)
                                   if stat == "reported_flux" else _REPORTED_REMEDY)
        out.append(c)
    return out


# WHAT A FAILED INTERFACE STATISTIC POINTS AT: the guidance of the rules the interface check replaced (the exports'
# continuity, the own-field flux balance, the side signatures, the exports against the field), said beside the check
# that now decides (numbers["remedy"])
_TRACE_REMEDY = ("A partitioned scheme is converged when the two SIDES agree at the seam, and an iterate residual that "
                 "fell to your tolerance is NOT the same statement. If it will not fall, the two sides are enforcing "
                 "different transmission conditions: check the Dirichlet value one side APPLIES is exactly the trace "
                 "the other side EXPORTED (same points, same sign), not a stale or re-sampled copy.")
_FLUX_ADDS_REMEDY = ("The outward fluxes of the two sides' own fields carry the SAME sign (their sum is larger than "
                     "their difference), so one side's field answers a flux of the opposite sign to the one its "
                     "partner sent. That is a flux APPLIED with the wrong sign, and it is fixed in the solve, not in "
                     "the number written out.")
_FLUX_REMEDY = ("On a right coupling the two cancel up to the discretisation error of each side's flux, which falls "
                "with every refinement; here one side's flux is not the flux its partner's carries. Both are read "
                "from the sides' own fields: each side's outward conormal flux -A(grad u) . n in its own elements, "
                "with the coefficient its config.json states, over the whole interface.")
_REPORTED_REMEDY = ("The interface values and fluxes this side exports are read through its interface list; the field "
                    "dump is read from the mesh's own nodes. Where they differ, what the partner received is not what "
                    "this side's field is at the interface, and the coupling's own test cannot see it: it compares "
                    "the exports with each other.")
_REPORTED_FLUX_REMEDY = "The flux this side exports does not follow from its own field: its export is the one to read."
_REPORTED_FLIPPED_REMEDY = ("This side exports its flux with the sign OPPOSITE to the outward flux its own field "
                            "carries, so what it writes out is wrong while its field may be right: fix the sign of "
                            "that export. A partner that applies it applies the opposite of what this field carries, "
                            "and the coupling still converges, to a field that is wrong at every level. The statistic "
                            "measures the sign, not its cause: measured, a Kratos side whose tetrahedra all have "
                            "negative volume returns the right field for the data it holds and its reaction with the "
                            "sign flipped, printing nothing, and a flux written with the inward normal reads the same.")


# ── the coupled result ───────────────────────────────────────────────────────────────────────────────────

def declared_coupling_tol(sides) -> tuple:
    """THE COUPLING TOLERANCE OF A RESULT, THE ONE READER OF THE DATUM (batch 10Q item 29, 13 Nov 2026: one reader per
    datum, for the coupling tools, the hand-in audit and every path of the catalogue): the "coupling_tol" the sides'
    config.json declare, the number the stop test ends the iteration at and the interface checks take their iteration
    allowance from. `sides`: (name, folder) of each side. (tol, "") where the sides that state it state one number:
    one stated value is the tolerance, and a side that states none adds nothing. (None, "") where no side states it.
    (None, why) where it is not determined, `why` naming a value that is no positive number (its side, its file, the
    value) or the sides that state different values (each with its value and its file). Until then three readers: the
    tools refused on a disagreement, the audit took the smallest value, the catalogue the number its caller passed."""
    stated, bad = {}, []
    for name, folder in sides:
        f = Path(str(folder)) / "config.json"
        try:
            cfg = json.loads(f.read_text() or "{}")
        except (OSError, ValueError):
            continue
        v = cfg.get("coupling_tol") if isinstance(cfg, dict) else None
        if v is None or (isinstance(v, str) and not v.strip()):
            continue
        try:
            t = float(v)
            if isinstance(v, bool) or not (math.isfinite(t) and t > 0.0):
                raise ValueError
        except (TypeError, ValueError):
            bad.append(f"{name}'s config.json ({f}) states \"coupling_tol\" = {json.dumps(v)}, which is no positive "
                       f"number")
            continue
        stated[name] = (t, f)
    if bad:
        return None, "; ".join(bad)
    if not stated:
        return None, ""
    if len({t for t, _f in stated.values()}) > 1:
        return None, ("the sides declare different coupling tolerances ("
                      + ", ".join(f"{n} {t!r} in {f}" for n, (t, f) in stated.items())
                      + "); the stop test takes one: state the same \"coupling_tol\" in every side's config.json")
    return next(iter(stated.values()))[0], ""


def history_result(path: Path, tol: float, why: str = "") -> dict:
    """{"converged", "residual"} of one level from its coupling history file (one row per iteration; the residual
    column by its header, else the last column): converged when the last finite residual is below `tol`, the
    driver's stop test. {"converged": None} when the file cannot be read, and when `tol` is None, with `why` (the
    reader's reason, declared_coupling_tol) or that none is stated."""
    try:
        head, rows = CF.read_csv(Path(path))
    except Exception:                                        # noqa: BLE001
        return {"converged": None, "residual": None}
    low = [h.lower() for h in head]
    col = next((i for i, h in enumerate(low) if "resid" in h), len(head) - 1)
    vals = [float(v) for v in rows[:, col] if math.isfinite(float(v))] if len(rows) else []
    if not vals:
        return {"converged": None, "residual": None}
    if tol is None:
        return {"converged": None, "residual": vals[-1], "history": vals,
                "error": (why or "no coupling tolerance is stated") + ", so the history is not judged"}
    return {"converged": vals[-1] < tol, "residual": vals[-1], "history": vals,
            "error": "" if vals[-1] < tol else f"its history ends at {vals[-1]:.2e}"}


def coupled_result(work, side_dirs, *, level_results: dict | None = None, since=None,
                   review_on_record: bool = False, history: tuple | None = None, run_logs=None) -> dict:
    """Every catalogue check of a result read from its side folders, and its label: n >= 2 sides of a multi-code
    result, or one side, a single-code result that writes its problem file and field dumps as a side does.

    `level_results`: {level: {"converged": bool, "residual": float, "error": str}} from the coupling runs of this
    result (couple_levels' per-level couple() replies). A level the sides' dumps hold without an entry is read from
    its coupling history when `history` = (directory, file pattern with {k}) names it, and otherwise gets a coupling
    check that cannot run. The coupling tolerance is the sides' own declaration (declared_coupling_tol, the one
    reader; batch 10Q item 29: until then the number the caller passed). `run_logs`: the facts of the run logs the
    caller read for each side (run_log_checks). Returns {"levels", "checks" (core.consistency.Check), "fields",
    "verified", "why_not", "notes"}."""
    sides = read_sides(Path(work), side_dirs, since=since)
    # WHETHER THE RESULT IS COUPLED IS DECLARED, NEVER INFERRED FROM HOW MANY SIDES LEFT DUMPS (declared_coupling: the
    # audit's one reader of the sides a result has). A side of a coupled result whose partner left no dump was read as
    # the result's only code: its interface counted as held outer boundary (the boundary check named the departure of
    # its field from the outer data there), and the label asked for no interface and no coupling check.
    declared = declared_coupling(Path(work))
    if len(sides) == 1 and not declared.get("coupled") and not (sides[0].dir / "imports.json").is_file():
        sides[0].alone = True            # one code: no partner, no interface (a side that imported data has one)
    return result(sides, level_results=level_results, history=history, review_on_record=review_on_record,
                  work=Path(work), run_logs=run_logs, declared=declared)


def declared_coupling(work) -> dict:
    """{"coupled": bool, "by": str} WHAT THE RESULT IN `work` DECLARES of its sides (tools.result_audit.declared_sides:
    the problem files supplied at the session's start, else the problem files and the sides' config.json on disk): it
    is coupled where a declaration states an interface or more than one side is declared, `by` saying which
    declarations decide it. {} where nothing is declared, or the declarations cannot be read."""
    try:
        from tools.result_audit import declared_sides
        d = declared_sides(Path(work))
    except Exception:                                        # noqa: BLE001
        return {}
    return {"coupled": bool(d.get("coupled")), "by": str(d.get("by") or "")} if d.get("n") else {}


def run_log_checks(sides: list, run_logs) -> list:
    """THE RUN-LOG CHECK OF EACH SIDE (core.consistency.run_log; n = 1 and n >= 2 alike), from the facts of the run logs
    the caller read (`run_logs`: one entry per side, {"side", "home", "declared", "how", "logs"}: the hand-in audit's
    run logs, tools.result_audit.run_log_groups; the consoles couple_levels kept, run_log_facts): one check per entry,
    and a side no entry names (by its folder, else its name) has no run log read that holds a code's own lines."""
    from tools.result_audit import CODE_NAMES
    out, homes, names = [], set(), set()
    for g in run_logs or []:
        side = str(g.get("side") or "")
        out.append(C.run_log(f"side {side}", side, dict(g.get("logs") or {}), str(g.get("declared") or ""),
                             str(g.get("how") or ""), names=CODE_NAMES))
        try:
            homes.add(str(Path(g["home"]).resolve()))
        except (KeyError, TypeError, OSError):
            pass
        names.add(side.lower())
    for s in sides:
        try:
            home = str(Path(s.dir).resolve())
        except OSError:
            home = str(s.dir)
        if home not in homes and str(s.name).lower() not in names:
            out.append(C.run_log(f"side {s.name}", s.name, {}, "", "", names=CODE_NAMES))
    return out


# THE CAUSE A SIDE PRINTED WHERE ITS LEVEL WROTE NO DUMP, said beside the reason. A served contract whose dump stops
# prints one line, "[<its code> per-level dump] level <k> dump failed: <the exception>", writes exports.json all the
# same and exits 0, so the coupling goes on with no file of the side's field (development round 22: a 4C side's three
# converged levels, each console saying why, and a reply that said only that its folder held no dump). The line is read
# from the consoles couple keeps beside each side's exports.json, participant_output_level<k>.log.
_DUMP_FAILED = re.compile(r"^[^\n]*\bdump failed: [^\n]*$", re.M)


def dump_failure_said(text: str) -> list:
    """The lines of a console that say a level's dump failed, each once, in their order."""
    return list(dict.fromkeys(m.group(0).strip() for m in _DUMP_FAILED.finditer(text or "")))


def _dump_failure_why(folder) -> str:
    """'' where no console of the side says its dump failed, else '; its console says why (<console>): <line>', the
    first such line, and the levels whose consoles say the same of their own level."""
    found = []
    for log in Path(folder).glob("participant_output_level*.log"):
        m = re.fullmatch(r"participant_output_level(\d+)\.log", log.name)
        try:
            lines = dump_failure_said(log.read_text(errors="replace")) if m else []
        except OSError:
            lines = []
        found += [(int(m.group(1)), log.name, ln) for ln in lines]
    if not found:
        return ""
    found.sort()
    k, name, first = found[0]
    same = lambda ln: re.sub(r"\blevel \S+ dump failed", "", ln) == re.sub(r"\blevel \S+ dump failed", "", first)
    alike = sorted({j for j, _n, ln in found[1:] if j != k and same(ln)})
    return (f"; its console says why ({name}): {first}"
            + (f" (and the console of level{'s' if len(alike) > 1 else ''} {', '.join(map(str, alike))} the same of "
               f"its own)" if alike else ""))


def result(sides: list, *, level_results: dict | None = None, history: tuple | None = None,
           review_on_record: bool = False, work: Path | None = None, run_logs=None,
           declared: dict | None = None) -> dict:
    """The catalogue checks of a result of n >= 1 sides, and its label (core.consistency.label): per side the run-log
    check of the run logs the caller read for it (run_log_checks, `run_logs`), the solve, convergence, weak-form and
    boundary checks over the levels every side holds, and the hand-in check of each family of per-level files of point
    values the side hands in (hand_in_checks); for n >= 2 also the coupling check of each level and the interface
    checks of each pair of sides that share an interface. n = 1 is the same with no partner: no coupling and no
    interface. A result is coupled where two sides or more are read, and where its declarations say so (`declared`:
    declared_coupling's reading, from coupled_result): one side read of a coupled result is no result of one code, and
    its interface check says that its partner's field was not read. Returns {"levels", "checks", "fields",
    "verified", "why_not", "notes",
    "label_note" (what the label line says with VERIFIED: "at the stated regularity r (side s)" where a side's problem
    states one, else ""), "stated_regularity" ({side: r})}."""
    work = Path(work) if work is not None else (sides[0].dir if sides else Path("."))
    common = sorted(set.intersection(*[set(s.dumps) for s in sides])) if sides else []
    checks: list = []
    fields: list = []
    notes = [f"side {s.name}: {n}" for s in sides for n in s.notes + s.said]
    # THE SIDES WHOSE PROBLEM OR DECLARATION IS NOT DETERMINED (their config.json and their problem file differ, or a
    # declaration is contradicted): no check judges their fields against either statement (side_checks; the interface)
    undetermined = [(s, undetermined_why(s, common)) for s in sides]
    undetermined = [(s, w) for s, w in undetermined if w]
    # THE RESULT'S DATA ARE ZERO when every side declares every datum and each is zero: its exact solution is zero (not
    # established where a side's problem is not determined)
    zero = bool(sides) and bool(common) and not undetermined and all(declared_data_zero(s, common) for s in sides)
    # WHOSE RESULT IT IS, FIRST: the run logs of each side against the code it is declared for
    checks += _isolated("run_log", "the sides' run logs", run_log_checks, sides, run_logs)
    for s in sides:
        cs, subj = side_checks(s, common, work, data_zero=zero)
        checks += cs
        fields += subj
        # THE HAND-IN (hand_in_checks): each per-level file of point values the side hands in, against its own field
        checks += _isolated("hand_in", f"side {s.name}", hand_in_checks, s, common, work, len(sides), sides,
                            own=cs)
        if not common:
            # A SIDE WHOSE FIELD CANNOT BE READ IS SAID, NOT SKIPPED: with no level every side's dumps hold, no
            # check of any side can run, and the result rests on no level its checks could read
            checks.append(C.Check("solve", f"side {s.name}", C.NOT_CHECKABLE,
                                  (f"its field cannot be read: {'; '.join(s.notes)}" if s.notes else
                                   "its folder holds no field_level<k>.csv dump written by this result's runs, so "
                                   "its field cannot be read") + _dump_failure_why(s.dir) if not s.dumps else
                                  f"its field_level<k>.csv dumps (level {', '.join(map(str, sorted(s.dumps)))}) "
                                  f"share no level with the other sides' dumps"))
    # THE FILES NO SIDE OWNS (unowned_checks): said, and the result is not labeled over them
    checks += _isolated("hand_in", "the files no side owns", unowned_checks, sides, work)
    coupled = len(sides) >= 2 or bool((declared or {}).get("coupled"))
    # THE COUPLING TOLERANCE, the sides' own declaration (declared_coupling_tol, the one reader; batch 10Q item 29):
    # where sides state different values it is not determined, and the history and the interface statistics that need
    # it are not judged, the sides and their values named
    tol, tol_why = declared_coupling_tol([(s.name, s.dir) for s in sides]) if coupled else (None, "")
    results: dict = {}
    if coupled:
        results = dict(level_results or {})
        for k in common:
            if k in results and results[k].get("history"):
                continue
            if history and history[1] and "{k}" in str(history[1]):
                got = history_result(Path(history[0]) / str(history[1]).replace("{k}", str(k)), tol, tol_why)
                if k in results:
                    results[k] = {**got, **{a: b for a, b in results[k].items() if b is not None}}
                else:
                    results[k] = got
            elif k not in results:
                results[k] = {"converged": None, "residual": None}
    # (and through a side's dump at the deformed coordinates no check judges its field: current_coordinates_why; nor
    # its levels as one where a coupling that did not converge wrote one level's files: unconverged_why)
    unread = undetermined + [(s, w) for s in sides if id(s) not in {id(u) for u, _w in undetermined}
                             for w in [current_coordinates_why(s, common) or unconverged_why(s, common)] if w]
    def _pairs(sides_: list) -> list:
        # THE PAIRS OF SIDES BY THEIR DECLARED INTERFACES (curved-interface decision D5): two sides are paired where
        # their declared Gammas meet; nothing is read from where their files' points lie. A side that declares none is
        # named with the key.
        got = []
        undeclared = [f"side {s.name}: {_gamma_pieces(s)[1]}" for s in sides_ if _gamma_pieces(s)[0] is None]
        paired = False
        for i in range(len(sides_)):
            for j in range(i + 1, len(sides_)):
                a, b = sides_[i], sides_[j]
                if _declared_pair(a, b):
                    got += _isolated("interface", f"sides {a.name} and {b.name}", interface_checks, a, b, common,
                                     tol, tol_why)
                    paired = True
        if not paired:
            got.append(C.Check("interface", "the sides' interfaces", C.NOT_CHECKABLE,
                               (_one_side_read_why(sides_, declared) if len(sides_) < 2 else
                                "; ".join(undeclared) if undeclared else
                                "no two sides' declared interfaces meet")[:600]))
        return got
    if coupled and common and unread:
        # THE TRANSMISSION CONDITIONS read each side's problem (its interface, the coefficients of its flux) and its
        # declarations (its element's rates, its files' printing): not judged where a side's are not determined; but
        # for an interface check that fails under every reading of the print digits that alone are contradicted
        # (failing_under_every_reading: every side that is not read is so for its print digits alone, the pairs' checks
        # made with each combination of their readings)
        def _under(read: dict) -> list:
            sides_ = [read.get(id(s), s) for s in sides]
            if any(undetermined_why(x, common) or current_coordinates_why(x, common) or unconverged_why(x, common)
                   for x in sides_):
                return []                                    # (a side that is not read under this reading: none judged)
            return _pairs(sides_)
        checks += with_held(
            [C.Check("interface", "the sides' interfaces", C.NOT_CHECKABLE,
                     "; ".join(f"side {s.name}: {w}" for s, w in unread)[:900])],
            failing_under_every_reading([s for s, _w in unread], common, _under, named=True)
            if len(unread) == len(undetermined) else None,
            covers=lambda t, c: c.name == "interface")
    elif coupled and common:
        checks += _pairs(sides)
    if coupled:
        for k, r in sorted(results.items()):
            if common and k not in common:
                continue                 # a level coupled in this call whose dumps no side holds is said by the solve
            checks += _isolated("coupling", f"level {k}", C.coupling, f"level {k}", r.get("converged"),
                                r.get("residual"), tol, why_not=str(r.get("error") or "")[:300])
    ok, why = C.label(checks, len(common), review_on_record, fields, coupled=coupled)
    # A STATED REGULARITY IS SAID WITH THE LABEL (the referee's third pass, D1): where a side's problem states one (its
    # problem file, which config.json states unchanged; config.json where no problem file lies), the result is judged
    # at that regularity's orders, not the element's, and the label says so: "VERIFIED at the stated regularity r"
    regs = [(s.name, s.cfg.get("regularity")) for s in sides if s.cfg.get("regularity") not in (None, "")]
    note = ("at the stated regularit" + ("ies " if len(regs) > 1 else "y ")
            + " and ".join(f"{_json_said(r)} (side {n})" for n, r in regs)) if regs else ""
    return {"levels": common, "checks": checks, "fields": fields, "verified": ok, "why_not": why, "notes": notes,
            "label_note": note, "stated_regularity": {n: r for n, r in regs},
            "cells_read": {s.name: dict(s.cells_read) for s in sides if s.cells_read}}


def _one_side_read_why(sides: list, declared: dict | None) -> str:
    """Why no interface is judged where one side of a coupled result was read: the declaration that makes the result
    coupled, the side whose dumps were read, and what the interface checks read."""
    by = str((declared or {}).get("by") or "").strip()
    return ("the result is coupled" + (f" ({by})" if by else "") + f", and side {sides[0].name} is the one side whose "
            "field_level<k>.csv dumps were read: an interface is judged across the fields of the sides that share "
            "it, and its partner left no dump")


def level_solve_checks(work, side_dirs, level, since=None) -> list:
    """The solve checks of one coupled solve: every field of every side at `level` (None: each side's newest dump
    newer than `since`), as couple() reports them for the one level it ran."""
    out = []
    sides = read_sides(work, side_dirs, since=since)
    at = {}
    for s in sides:
        k = level if level in s.dumps else (max(s.dumps) if (level is None and s.dumps) else None)
        if k is not None:
            at[s.name] = k
    zero = (bool(at) and len(at) == len(sides) and not any(undetermined_why(s, [at[s.name]]) for s in sides)
            and all(declared_data_zero(s, [at[s.name]]) for s in sides))
    for s in sides:
        k = at.get(s.name)
        if k is None:
            continue
        head, rows = s.dumps[k]
        for fld, cols in CF.fields_of(head).items():
            vals = _field_values(head, rows, cols)
            out.append(_solve(s, f"{_subject(s.name, fld)}, level {k}", vals.tolist(),
                              vals[_inside(head, rows)].tolist(), fld=fld, X=_coords(head, rows), data_zero=zero,
                              level=k))
    return out


def level_boundary_checks(work, side_dirs, level, since=None) -> list:
    """The boundary checks of one coupled solve: every field of every side at `level` (None: each side's newest dump
    newer than `since`). One level decides a field that holds its data at its boundary nodes, to the precision its
    file states (PASS); a departure above that precision is open at one level (NOT_CHECKABLE, its statistic in
    `numbers`): whether it falls like a trace takes the levels."""
    out = []
    for s in read_sides(work, side_dirs, since=since):
        k = level if level in s.dumps else (max(s.dumps) if (level is None and s.dumps) else None)
        if k is None:
            continue
        why = undetermined_why(s, [k])
        for fld, cols in CF.fields_of(s.dumps[k][0]).items():
            c = (C.Check("boundary", _subject(s.name, fld), C.NOT_CHECKABLE, why) if why else
                 boundary_check(s, [k], fld, cols))
            c.subject = f"{c.subject}, level {k}"
            out.append(c)
    return out


def open_at_one_level(c) -> bool:
    """A check whose statistic was measured on its one level and lies above its bound: open, not passed."""
    vals = [v for v in (c.numbers or {}).get("values") or [] if v is not None]
    return c.status == C.NOT_CHECKABLE and bool(vals) and vals[-1] > float((c.numbers or {}).get("bound", math.inf))


# ── one solve of one code, read from the solver's own output files (run_simulation, run_with_generator) ──────────

def solve_checks_of_files(result_files) -> list:
    """The catalogue's solve check of each field a solver's output files hold (a vector by its components, as the
    dumps group them), over every value it saved (a time series: all of its steps), its interior judged on the last
    file: the same check one level of a coupling applies to each side's field. Files the reader cannot open are not
    judged here (their integrity is the run tools' evidence check). A component the files do not carry (non-finite at
    every saved point while the field's other components are finite: quality_checks.components_not_carried, 4C's z
    displacement of a 2-D structure) is no value of the field: it is left out of the check, which says so, as the run
    gate's finiteness scan names it in a note (8 Nov 2026, batch 10H item 3; until then the solve check failed such a
    field as "not finite")."""
    from core.mesh_independence import read_nodal_mesh
    from core.quality_checks import components_not_carried
    try:
        from core.attestation import is_solution_field
    except Exception:                                        # noqa: BLE001
        is_solution_field = (lambda name: True)
    groups: dict = {}                                        # field -> [values per file]
    last: dict = {}                                          # field -> (nodes, values) of the last file
    for f in list(result_files):
        try:
            pts, _cells, pdata = read_nodal_mesh(f)
        except BaseException:                                # noqa: BLE001
            continue
        P = np.asarray(pts, float)
        names = [n for n in (pdata or {}) if is_solution_field(n)]
        cols, arrays = [], []
        for n in names:
            a = np.asarray(pdata[n], float).reshape(len(P), -1)
            if a.shape[1] == 1:
                cols.append(n)
                arrays.append(a)
            else:
                cols.append(n)                               # a vector array is one field
                arrays.append(a)
        by = CF.fields_of(cols)                              # ux, uy, uz written as scalars -> one field u
        for fld, idx in by.items():
            V = np.column_stack([arrays[i] for i in idx])
            groups.setdefault(fld, []).append(V)
            last[fld] = (P, V)
    out = []
    for fld, per in groups.items():
        P, V = last[fld]
        d = 3 if (P.shape[1] > 2 and float(np.ptp(P[:, 2])) > 0) else 2
        X = P[:, :d]
        lo, hi = X.min(axis=0), X.max(axis=0)
        tol = _coord_tol(None, float(np.max(hi - lo) or 1.0), X)
        inside = np.all((X > lo + tol) & (X < hi - tol), axis=1)
        vals = np.vstack(per)
        gone = components_not_carried(vals)
        keep = [j for j in range(vals.shape[1]) if j not in gone]
        c = C.solve(f"field {fld}", True, vals[:, keep].tolist(), interior=V[inside][:, keep].tolist())
        if gone:
            c.reason += (f" (component{'s' if len(gone) > 1 else ''} {', '.join(str(j + 1) for j in gone)} of "
                         f"{vals.shape[1]} non-finite at every saved point while the field's other components are "
                         f"finite: the files do not carry {'them' if len(gone) > 1 else 'it'}, and the check leaves "
                         f"{'them' if len(gone) > 1 else 'it'} out)")
        out.append(c)
    return out
