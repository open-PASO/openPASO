"""openPASO-side 4C deck lint: names the defects of a deck the AGENT wrote, from the deck text and 4C's
own console log. A verification gate, not a generator: it never writes or completes a deck.

The same defect classes ride inside the served coupling contracts as text the participant runs at
exit (why_4c_did_not_finish); this copy lets the ladder read a side directory and put 4C's own
error line and the named defects into the next step's brief, so a worker that must repair a deck
starts from the defect and not from the whole job. Every class here was measured on a worker deck.

It reads 4C decks and the consoles a 4C run wrote (is_fourc_console), nothing else: what a participant of any code
leaves (its consoles, its Python stop) is read by participant_console. Where the caller hands the config.json beside the
deck, the data the deck states that the problem declares (its materials' elastic constants, its domain load or source)
are judged against the problem's, at one zero (THE DATA A DECK STATES AGAINST THE PROBLEM'S, below).
"""
from __future__ import annotations

import bisect
import difflib
import functools
import json
import math
import os
from collections import Counter
import re
import subprocess
from pathlib import Path

from tools.interface_stats import coord_tol     # the one coordinate identity


# THE LEVELS OF A DECK'S COORDINATES, held in this module (until 25 Nov 2026 imported from febio_deck_lint, the FEBio
# deck checker, which keeps the same two functions): the 4C deck checks import nothing from the FEBio deck checker, so
# that module is read for FEBio decks alone.
def _levels(values, tol: float) -> list:
    """The levels `values` take at the coordinate identity `tol`: the sorted values split wherever two neighbours
    differ by more than tol, each level as [lowest, highest]."""
    out: list = []
    for v in sorted(values):
        if out and v - out[-1][1] <= tol:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def _level_of(v: float, levels: list) -> int:
    """The index of the level (from _levels) that holds v."""
    return max(0, bisect.bisect_right([lo for lo, _hi in levels], v) - 1)


_TOPO_WORDS = ("DNODE", "DLINE", "DSURFACE", "DVOL")
_E_IS_A_DESIGN_ID = (' -- E is the DESIGN-ENTITY id of the topology section (the number after DNODE/DLINE/DSURFACE/DVOL), never a node number: a node joins entity E through a topology line `NODE <n> DNODE <E>`, so a condition on E 9 needs a `"NODE 9 DNODE 9"`-style entry, not a node 9')
_TOPOLOGY_PAIRS = ('the pairs are section `DNODE-NODE TOPOLOGY` with entries `NODE <n> DNODE <id>`, `DLINE-NODE TOPOLOGY` with `DLINE`, `DSURF-NODE TOPOLOGY` with entries `NODE <n> DSURFACE <id>` (section word DSURF, entry word DSURFACE), `DVOL-NODE TOPOLOGY` with `DVOL`')
_VALID_CACHE: dict[str, set] = {}


def _declared_digits(cfg) -> int | None:
    """The print_digits the run's config.json declares (a positive integer), else None."""
    try:
        v = (cfg or {}).get("print_digits")
        return int(v) if v not in (None, "", True, False) and int(v) > 0 else None
    except (TypeError, ValueError, AttributeError):
        return None


def _identity(X, digits=None) -> float:
    """THE DECK'S COORDINATE IDENTITY: tools.interface_stats.coord_tol (the one definition) of the points X, the extent
    their largest coordinate range; two coordinates are one when they differ by at most it. digits: the print_digits the
    run's config.json declares, else None, since the deck's numbers are what 4C reads, given exactly (full precision)."""
    X = [tuple(p) for p in X]
    return coord_tol(digits, max((max(c) - min(c) for c in zip(*X)), default=0.0), X)


def _signed_area(p) -> float:
    """The signed (shoelace) area of the polygon p, its vertices taken relative to the first: the same area, with the
    round-off of terms of the polygon's size instead of its coordinates' size."""
    q = [(a[0] - p[0][0], a[1] - p[0][1]) for a in p]
    return 0.5 * sum(q[k][0] * q[(k + 1) % len(q)][1] - q[(k + 1) % len(q)][0] * q[k][1] for k in range(len(q)))


def _area_identity(p, tol: float) -> float:
    """The zero of the polygon p's area at the coordinate identity tol: moving every vertex by at most tol in each
    coordinate changes the area by at most tol x the sum over its edges of |dx| + |dy|, to first order (the area's
    gradient at a vertex is half the vector between its two neighbours, turned by a right angle)."""
    return tol * sum(abs(p[(k + 1) % len(p)][0] - p[k][0]) + abs(p[(k + 1) % len(p)][1] - p[k][1])
                     for k in range(len(p)))


def grammar(bin_path, ld: str | None = None) -> dict:
    """The INSTALLED binary's own grammar (`4C -p`, read once per binary): the section names it accepts
    (`sections:` plus the legacy string sections -- elements, coordinates, topology) and its element
    TYPE names (`legacy_element_specs:`). Empty when the binary is not there (then nothing is judged)."""
    key = str(bin_path or "")
    if key in _VALID_CACHE:
        return _VALID_CACHE[key]
    g = {"sections": set(), "elements": set(), "materials": {}}
    try:
        if key and Path(key).is_file():
            env = dict(os.environ)
            if ld:
                env["LD_LIBRARY_PATH"] = f"{ld}:{env.get('LD_LIBRARY_PATH', '')}"
            # SETTING (a timeout; decides only whether the grammar is read): a `4C -p` dump that takes longer than
            # 180 s leaves the grammar empty, and the section, element and material checks then do not run.
            # `4C -p` RUNS IN THE SANDBOX (core.sandbox, security rule 1): the binary and its library path can come
            # from a side's config.json ("fourc_bin", "fourc_ld"), which the model writes; a binary the sandbox does
            # not show leaves the grammar empty, as a missing one does.
            import tempfile
            from core import sandbox as _sandbox
            with tempfile.TemporaryDirectory(prefix="openpaso-grammar-") as _wd:
                dump = _sandbox.run([key, "-p"], capture_output=True, text=True, timeout=180, env=env,
                                    stdin=subprocess.DEVNULL, work_dir=_wd, solvers=("fourc",),
                                    purpose="4C -p (its input grammar)").stdout
            g["sections"] = set(re.findall(r"^    - name: (.+?)\s*$", dump, re.M)) | set(
                re.findall(r"^  - ([A-Z][A-Z0-9 _/.:-]*?)\s*$", dump.split("legacy_string_sections:", 1)[-1], re.M)) | {"TITLE"}
            g["elements"] = set(re.findall(r"^  ([A-Z][A-Z0-9_]*):\s*$",
                                           dump.split("legacy_element_specs:", 1)[-1].split("legacy_particle_specs:", 1)[0], re.M))
            g["materials"] = _material_specs(dump)
    except Exception:                                   # noqa: BLE001
        g = {"sections": set(), "elements": set(), "materials": {}}
    _VALID_CACHE[key] = g
    return g


def _material_specs(dump: str) -> dict:
    """{material name: {parameter: required?}} from the grammar dump: every `- name: MAT_*` group and the
    parameter names nested under it (measured need: a worker's MAT_Struct_ThermoStVenantK without
    YOUNGNUM stopped 4C with "Parameter 'YOUNGNUM' not found in container")."""
    specs: dict = {}
    lines = dump.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)- name: (MAT_[A-Za-z0-9_]+)\s*$", lines[i])
        if m and i + 2 < len(lines) and "type: group" in lines[i + 1] + lines[i + 2]:
            ind, name, params, cur, depth0 = len(m.group(1)), m.group(2), {}, None, None
            j = i + 1
            while j < len(lines):
                ln = lines[j]
                if ln.strip() and len(ln) - len(ln.lstrip()) <= ind:
                    break
                pm = re.match(r"^(\s*)- name: ([A-Za-z0-9_]+)\s*$", ln)
                if pm and len(pm.group(1)) > ind:
                    # the material's own parameters sit at ONE depth; deeper names are the alternatives of a
                    # nested one_of (MAT_Fourier's CONDUCT: constant | from_file | ...), not parameters
                    if depth0 is None:
                        depth0 = len(pm.group(1))
                    if len(pm.group(1)) == depth0:
                        cur = pm.group(2)
                        params[cur] = {"required": True, "type": ""}
                    else:
                        cur = None
                elif cur and depth0 is not None and len(ln) - len(ln.lstrip()) == depth0 + 2:
                    if re.match(r"^\s*required: (true|false)\s*$", ln):
                        params[cur]["required"] = ln.strip().endswith("true")
                    elif re.match(r"^\s*type: \S+\s*$", ln) and not params[cur]["type"]:
                        params[cur]["type"] = ln.split(":", 1)[1].strip()
                j += 1
            specs.setdefault(name, {}).update(params)
            i = j
        else:
            i += 1
    return specs


# A MATERIAL A DECK REACHES FOR BY WHAT IT DOES, and the one this binary has that does it. The closest
# names by spelling were no help: for MAT_Struct_LinearElastic they named PlasticGTN, SuperElastSMA and
# PlasticLinElast (three cells of a fluid-structure round). Measured on this install: a plane-strain
# WALL QUAD4 block with MAT_Struct_StVenantKirchhoff and KINEM linear under an edge traction
# reproduced the plane-strain Hooke solution to 2e-16.
_MATERIAL_MEANT = (
    (r"lin(?:ear)?_?elast|hooke",
     "MAT_Struct_StVenantKirchhoff (YOUNG, NUE, DENS) with KINEM linear on the element is linear elasticity "
     "(measured on this install: it reproduced the plane-strain Hooke solution to 2e-16)"),
)


def material_defects(text: str, mats: dict) -> list[str]:
    """The deck's MATERIALS entries against the binary's material grammar: an unknown material name (with
    the closest known), a missing required parameter, a parameter the material does not have."""
    if not mats:
        return []
    blk = re.search(r"^MATERIALS:\s*$(.*?)(?=^[A-Z][A-Z0-9 _/.:-]*?:\s*$|\Z)", text, re.M | re.S)
    if not blk:
        return []
    body = blk.group(1)
    out = []
    for m in re.finditer(r"^(\s+)(MAT_[A-Za-z0-9_]+):\s*$", body, re.M):
        ind, name = len(m.group(1)), m.group(2)
        keys = []
        for ln in body[m.end():].splitlines()[1:]:
            if not ln.strip():
                continue
            if len(ln) - len(ln.lstrip()) <= ind:
                break
            km = re.match(r"^\s+([A-Za-z0-9_]+):", ln)
            if km and len(ln) - len(ln.lstrip()) == ind + 2:
                keys.append(km.group(1))
        if name not in mats:
            meant = next((what for pat, what in _MATERIAL_MEANT if re.search(pat, name, re.I)
                          and what.split()[0] in mats), "")
            # SETTING (decides only which names the finding suggests): at most 3 known names at difflib ratio >= 0.6
            close = difflib.get_close_matches(name, sorted(mats), n=3, cutoff=0.6)
            out.append(f"material '{name}' is not in the binary's grammar (`4C -p`)"
                       + (f"; {meant}" if meant else
                          f"; closest known: {', '.join(close)}" if close else ""))
            continue
        spec = mats[name]
        missing = [p for p, s in spec.items() if s["required"] and p not in keys]
        unknown = [k for k in keys if k not in spec]
        if missing:
            out.append(f"{name} is missing required parameter(s) {', '.join(missing)}; its parameters are "
                       f"{', '.join(spec)} (4C stops with \"Parameter '{missing[0]}' not found in container\")")
        if unknown:
            out.append(f"{name} has parameter(s) its grammar does not know: {', '.join(unknown)}; known: {', '.join(spec)}")
        # a vector-typed parameter written as a bare number (measured: YOUNG: 787.5 for a `type: vector`
        # parameter -- 4C says only 'Could not match this input' and prints the block)
        for k, val in re.findall(r"^\s+([A-Za-z0-9_]+):\s*(\S.*)$", body[m.end():].split("\n  - MAT:", 1)[0], re.M):
            if k in spec and spec[k]["type"] == "vector" and not val.strip().startswith("["):
                out.append(f"{name}.{k} is a vector in the grammar (`type: vector`) and must be written as a list, "
                           f"[{val.strip()}], not the bare value {val.strip()}")
    return out


def sized_list_defects(text: str) -> list[str]:
    """Every list of the deck that holds another number of entries than the count beside it states, where 4C takes the
    list's length from that count (tools.fourc_vector_sizes, written from 4C's own source: `4C -p` prints a list's size
    only where it is a fixed number, and 4C stops such a deck with "Failed to match specification", measured on a
    material whose YOUNGNUM held the modulus). A list of an entry of a named group (a material, under its name) is read
    by that group's statement; any other by the statement of the count beside it in the same mapping, where exactly one
    stated count stands there. A count that is no integer is the grammar's other defect and is not read here. The deck
    is read as 4C's reader types its scalars (the participant library's read_deck)."""
    from tools.fourc_vector_sizes import SIZED_BY
    try:
        from participant_lib.openpaso_fourc_deck import read_deck
        doc = read_deck(text)
    except Exception:                                    # noqa: BLE001 -- a deck that cannot be read: no list is
        return []                                        # judged here (the binary's own reader names it)
    out: list[str] = []

    def walk(node, owner: str, path: str):
        if isinstance(node, dict):
            stated = SIZED_BY.get(owner) if owner else None
            for name, val in node.items():
                counts = (stated if stated is not None else SIZED_BY.get("", {})).get(name) or {}
                here = [c for c in counts if c in node]
                if not isinstance(val, list) or len(here) != 1:
                    continue
                count, where = here[0], counts[here[0]]
                n = node[count]
                if isinstance(n, int) and not isinstance(n, bool) and len(val) != n:
                    out.append(f"{path}: {name} holds {len(val)} entr{'y' if len(val) == 1 else 'ies'}, and 4C takes "
                               f"its length from {count} ({n}): {count} is the number of entries of {name} ({where}), "
                               f"and 4C stops a deck whose list holds another number (\"Failed to match "
                               f"specification\")")
            for name, val in node.items():
                walk(val, str(name), f"{path}/{name}" if path else str(name))
        elif isinstance(node, list):
            for i, x in enumerate(node, 1):
                walk(x, owner, f"{path}[{i}]")

    walk(doc, "", "")
    return out


# ── THE DATA A DECK STATES AGAINST THE PROBLEM'S ──────────────────────────────────────────────────────────────────────
# ONE RULE: a datum the deck states that config.json declares for the problem is the problem's datum (the rule
# febio_deck_lint holds for FEBio decks; each deck checker is its own code's and imports nothing from the other). Two
# data of a 4C deck are read: the elastic constants of the materials its elements use (material_against_the_problem)
# and the body load or source its domain condition applies (source_against_the_problem). Each is read as 4C reads it, the
# problem from the config.json beside the deck (the callers hand it: config_beside), and the two are compared at one
# zero (THE ZERO, below); where they part, one sentence names the two values and where each was read, and writes no
# corrected deck. Where any part of a reading is uncertain, nothing is said: the check never names a datum it cannot read.
#
# THE ZERO, derived, of every comparison (the deck's value against the problem's): (1) and (2) for a load, (3) and
# (2) for a material's constant.
# (1) ROUNDING. Each evaluation, the deck's and the problem's, carries a running error bound (Higham 2002, sec. 3.3):
#     beside each value of its tree, a bound on its distance from the exact value of that tree, from the bounds of its
#     operands and one rounding of the result, u |v| with u = 2^-53, for +, -, *, / (a sum's bound is the sum of its
#     terms' bounds and their roundings, so where terms cancel the bound keeps their size while the value is small); for a
#     library function, its slope over the operand's interval times the operand's bound and _FN_ULP units in the last
#     place of the result; a printed number's conversion to a double, u |v| unless the double is the decimal; a
#     coordinate or a time, exact. Where the operand's interval holds a jump (heaviside, atan2's cut), a pole or a
#     domain's edge, the bound is infinite and nothing is said at that point.
# (2) PRINTING. A number the deck prints with a decimal point or an exponent stands for any value printing gives it:
#     rounded, within half a unit of its last printed digit; cut, up to one unit nearer zero. So the value lies between
#     half a unit nearer zero and one unit farther from zero than the number printed (a printed zero: one unit either
#     way). The datum's change is bounded on each side by the sum of its one-sided changes, each number moved to either end
#     of its interval in turn (a first-order bound, exact where the datum is linear in each number, as a coefficient's
#     term is). An integer of a load (the integers of a rational coefficient, an exponent, a VAL written as an integer)
#     is exact; a material constant written as an integer is printed to its units digit. A WALL element's THICK, which
#     divides its load, is applied as written (the problem states none) and is not widened.
# The load the deck applies, widened on each side by its printing and its bound, is named where the problem's source,
# widened by its own bound, lies wholly outside it.
# (3) A MATERIAL'S CONSTANT is the double some arithmetic made of the problem's constants, and the deck does not show
#     that arithmetic: (1) cannot bound it. The catalogue's rule for two forms of one datum does, and the check calls it
#     (core.catalogue_inputs._forms_agree): |stated - computed| <= ((1 + kappa) u + gamma_2n) |computed|, the stated
#     number's own rounding, the rounding u of the numbers it was converted from, carried by the conversion's relative
#     condition numbers (kappa = sum_x |x df/dx / f|), and the conversion's n operations, evaluated by its writer and
#     here. Each of lam, mu, E and nu follows from two of the other three, so a constant of the deck has three
#     conversions (_CONVERSIONS; under plane stress _CONVERSIONS_PLANE_STRESS): from lam and mu, under the
#     three-dimensional law with the condition numbers and the count the catalogue's _inverse_forms_agree takes, and
#     from the deck's other constant with mu or with lam. A number that is itself a conversion's result (the other
#     constant, from lam and mu; lam and mu, where the problem states E and nu) carries that conversion's bound in
#     place of u. kappa is the derivative of the conversion's text and n the count of its operators (_conversion): no
#     number is written by hand. The constant is named where no value its printed number stands for (2) agrees with
#     the problem's under any of its conversions. THE BOUND IS TAKEN IN ABSOLUTE FORM, continuous through zero
#     (_forms_agree_carried, limit 39 of 26 Nov 2026): kappa |computed| is sum_x |df/dx| b_x, each number's bound b_x
#     carried by the derivative itself, which stays where the conversion's value is 0 (a nu of E / (2 mu) - 1 at lam = 0
#     lies one or two units of roundoff from 0, and the relative room there is 0).
#
# WHAT THE ZERO MEANS FOR THE READER (stated limits): a number is judged to the digits it is printed with (NUE 0.4 passes
# for 0.49952: near nu = 1/2 a printed nu bounds lambda only to about 1/(1 - 2 nu) times its unit; VAL 1.0 stands for
# 0.95 to 1.1); the loads are compared at the 3-point Gauss-Legendre points of the problem's box per coordinate (and of
# a slab's thickness, where a function reads z) and at the deck's step times, so an error that vanishes there passes; a
# problem stated by regions is not judged. A material's constant is judged to the rounding of its worst-conditioned
# conversion: nu to about 15 (1 + nu) / nu unit roundoffs of itself (nu = E / (2 mu) - 1, a difference of numbers of
# size 1 + nu), E to about 7 / (1 - 2 nu) near nu = 1/2 (E from nu and lam); where the problem's constant is 0, to the
# rounding its conversions carry there (about 15 unit roundoffs for a nu of 0 from E / (2 mu) - 1), and E = 0, at which
# no conversion from lam and mu is defined, is not judged.
_U = 2.0 ** -53
# A LIBRARY FUNCTION rounds its result within a few units in the last place: glibc's table of known maximum errors lists
# at most a few for each function 4C's expressions read; measured here, numpy's exp, log, log10, sin, cos, tan, sinh,
# cosh, arctan, sqrt and power equal the C library's bit for bit on 200,000 points, and against 120-bit values exp and
# sin lie within 0.51, log10 within 1.6 and numpy's own tanh within 1.2 units in the last place. _FN_ULP bounds them
# all, one unit in the last place of v being at most 2 u |v|.
_FN_ULP = 8
_FN_REL = 2.0 * _FN_ULP * _U


class _NotRead(Exception):
    """A part of the deck, or of an expression, that this check does not read as 4C does: it says nothing."""


def _np():
    import numpy as np
    return np


def _add_err(a, ea, b, eb, sign: float = 1.0):
    """(a + sign b, its bound) from a, b and their bounds: the operands' bounds and one rounding."""
    np = _np()
    v = np.add(a, b) if sign > 0 else np.subtract(a, b)
    return v, ea + eb + _U * np.abs(v)


def _mul_err(a, ea, b, eb):
    np = _np()
    v = np.multiply(a, b)
    return v, np.abs(a) * eb + np.abs(b) * ea + ea * eb + _U * np.abs(v)


def _div_err(a, ea, b, eb):
    """a / b: |a/b - a'/b'| <= (|a - a'| + |a'/b'| |b - b'|) / |b| <= (ea + |v| eb) / (|b'| - eb); infinite where b's
    interval reaches zero."""
    np = _np()
    v = np.divide(a, b)
    den = np.abs(b) - eb
    ok = den > 0
    e = np.where(ok, (ea + np.abs(v) * eb) / np.where(ok, den, 1.0), np.inf) + _U * np.abs(v)
    return v, e


def _pow_err(a, ea, b, eb):
    """a ^ b as the C library's pow: the slope over a's interval times ea, for an exact integer b; otherwise a must keep
    its sign positive over its interval, and b's slope v ln a enters with eb."""
    np = _np()
    a = np.asarray(a, float)
    ea = np.asarray(ea, float)
    v = np.power(a, b)
    lo = np.abs(a) - ea
    if np.ndim(b) == 0 and float(np.max(eb)) == 0.0 and float(b).is_integer():
        n = float(b)
        if n == 0:
            e = np.zeros_like(a)
        elif n > 0:
            e = abs(n) * np.power(np.abs(a) + ea, n - 1) * ea
        else:
            e = np.where(lo > 0, abs(n) * np.power(np.where(lo > 0, lo, 1.0), n - 1) * ea, np.inf)
    else:
        # a real power: a's interval must stay positive; over a in [a - ea, a + ea] and beta in [b - eb, b + eb], a^beta
        # is monotone in each, so its slopes are largest at the corners
        b = np.asarray(b, float)
        amin, amax = a - ea, a + ea
        pos = amin > 0
        sa, sb = np.where(pos, amin, 1.0), np.where(pos, amax, 1.0)
        corners = [(s_, b_) for s_ in (sa, sb) for b_ in (b - eb, b + eb)]
        slope_a = (np.abs(b) + eb) * np.maximum.reduce([np.power(s_, b_ - 1) for s_, b_ in corners])
        slope_b = np.maximum.reduce([np.power(s_, b_) for s_, b_ in corners]) * np.maximum(np.abs(np.log(sa)),
                                                                                         np.abs(np.log(sb)))
        e = np.where(pos, slope_a * ea + slope_b * eb, np.inf)
    return v, e + _FN_REL * np.abs(v)


def _f1_err(name: str, x, ex):
    """(value, bound) of a one-argument function at x with bound ex, by name: 4C's (4C_utils_symbolic_expression_details:
    acos, asin, atan, cos, sin, tan, cosh, sinh, tanh, exp, log the natural logarithm, log10, sqrt, heaviside(x) = 1 for
    x > 0 else 0, fabs) and those Python's source text calls (ln for log)."""
    np = _np()
    x = np.asarray(x, float)
    ex = np.asarray(ex, float)
    lo, hi = x - ex, x + ex
    if name == "heaviside":
        return np.where(x > 0, 1.0, 0.0), np.where((lo <= 0) & (hi > 0) & (ex > 0), 1.0, 0.0)
    if name in ("fabs", "abs"):
        return np.abs(x), ex
    m = np.maximum(np.abs(lo), np.abs(hi))
    with np.errstate(all="ignore"):
        if name in ("sin", "cos"):
            v, slope = (np.sin(x) if name == "sin" else np.cos(x)), np.ones_like(x)
        elif name in ("atan", "tanh"):
            v, slope = (np.arctan(x) if name == "atan" else np.tanh(x)), np.ones_like(x)
        elif name == "tan":
            v = np.tan(x)
            same = np.floor((lo - np.pi / 2) / np.pi) == np.floor((hi - np.pi / 2) / np.pi)
            slope = np.where(same, 1.0 + np.maximum(np.tan(lo) ** 2, np.tan(hi) ** 2), np.inf)
        elif name in ("acos", "asin"):
            v = np.arccos(x) if name == "acos" else np.arcsin(x)
            slope = np.where(m < 1, 1.0 / np.sqrt(np.where(m < 1, 1.0 - m * m, 1.0)), np.inf)
        elif name in ("cosh", "sinh"):
            v, slope = (np.cosh(x) if name == "cosh" else np.sinh(x)), np.cosh(m)
        elif name in ("ln", "log10"):
            v = np.log(x) if name == "ln" else np.log10(x)
            slope = np.where(lo > 0, 1.0 / np.where(lo > 0, lo, 1.0), np.inf) / (1.0 if name == "ln" else math.log(10))
        elif name == "exp":
            v, slope = np.exp(x), np.exp(hi)
        elif name == "sqrt":
            v = np.sqrt(x)
            # |sqrt(a) - sqrt(b)| <= sqrt(|a - b|), and <= |a - b| / (2 sqrt(lo)) where lo > 0
            e = np.where(lo > 0, np.minimum(ex / (2.0 * np.sqrt(np.where(lo > 0, lo, 1.0))), np.sqrt(ex)), np.sqrt(ex))
            return v, e + _U * np.abs(v)
        else:
            raise _NotRead
        e = np.where(ex > 0, slope * ex, 0.0)
    return v, e + _FN_REL * np.abs(v)


def _atan2_err(a, ea, b, eb):
    """atan2(a, b) (C's, 4C's binary function): the slope over the operands' box; infinite where it holds the origin or
    reaches the cut along the negative b axis."""
    np = _np()
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(all="ignore"):
        v = np.arctan2(a, b)
        r, d = np.hypot(a, b), np.hypot(ea, eb)
        cut = (a - ea <= 0) & (a + ea >= 0) & (b - eb < 0) & ((ea > 0) | (eb > 0))
        ok = (r > d) & ~cut
        e = np.where(ok, ((np.abs(b) + eb) * ea + (np.abs(a) + ea) * eb) / np.where(ok, (r - d) ** 2, 1.0), np.inf)
    return v, e + _FN_REL * np.abs(v)


def _printed_unit(tok: str):
    """One unit in the last digit a number is printed with, 10^(its exponent - the digits after its decimal point), or
    None for an integer."""
    mant, _e, ex = tok.strip().lstrip("+-").lower().partition("e")
    if "." not in mant and not _e:
        return None
    return 10.0 ** ((int(ex) if ex else 0) - len(mant.partition(".")[2]))


def _printed_offsets(tok: str, integer_unit: bool = False):
    """(lo, hi, conv) of a number as printed: the value it stands for lies in [v + lo, v + hi] (THE ZERO (2): half a unit
    of its last printed digit nearer zero, one unit farther; a printed zero one unit either way), conv the conversion
    of the decimal to a double (u |v|, 0 where the double is the decimal). An integer is exact, or with integer_unit
    (a material constant) printed to its units digit."""
    from decimal import Decimal, InvalidOperation
    s = tok.strip()
    v = float(s)
    try:
        conv = 0.0 if Decimal(s) == Decimal(v) else _U * abs(v)
    except InvalidOperation:
        conv = _U * abs(v)
    unit = _printed_unit(s)
    if unit is None:
        if not integer_unit:
            return 0.0, 0.0, conv
        unit = 1.0
    if v > 0:
        return -unit / 2.0, unit, conv
    if v < 0:
        return -unit, unit / 2.0, conv
    return -unit, unit, conv


# THE CONVERSIONS OF THE ELASTIC CONSTANTS (THE ZERO (3)), as Python reads them: E and nu each from lam and mu, from
# the other one with mu, and from the other one with lam; lam and mu from E and nu. A deck's YOUNG and NUE are the E and
# nu of the law its elements state (THE LAW THE ELEMENTS STATE, below): the three-dimensional one, or under plane stress
# the pair with E / (2 (1 + nu)) = mu and E nu / (1 - nu^2) = lam.
# MEASURED on this install, in both deck checks alike: 16 textbook forms of the two constants, each printed by repr and
# with 17 to 12 digits, on 4500 materials (nu 0.4995 to 0.4999, nu 0.2 to 0.35, lam 300 to 800 with mu 150 to 2400): no
# constant named. On 30,000 materials of these kinds nu = E / (2 mu) - 1 lay up to 56 u nu from lam / (2 (lam + mu)),
# where the conversion from lam and mu alone has room for at most 9, and E = 3 K (1 - 2 nu) up to 4996 u E from E. On
# 264 materials with nu from 0.001 to 0.49999, the running error bound (1) of each form, with that of the check's own
# evaluation, takes at most 0.64 of the room (0.70 under plane stress). One constant 1e-3, 1e-6 or 1e-9 of itself off,
# written by repr, is named in each of 2000 decks; 1e-12 off, every nu, and every E but that of a nu above 0.4996.
_CONVERSIONS = {"E": ("mu*(3*lam + 2*mu)/(lam + mu)", "2*mu*(1 + nu)", "lam*(1 + nu)*(1 - 2*nu)/nu"),
                "nu": ("lam/(2*(lam + mu))", "E/(2*mu) - 1", "2*lam/(E + lam + sqrt(E**2 + 2*E*lam + 9*lam**2))"),
                "lam": ("E*nu/((1 + nu)*(1 - 2*nu))",), "mu": ("E/(2*(1 + nu))",)}
_CONVERSIONS_PLANE_STRESS = {"E": ("4*mu*(lam + mu)/(lam + 2*mu)", "2*mu*(1 + nu)", "lam*(1 - nu)*(1 + nu)/nu"),
                             "nu": ("lam/(lam + 2*mu)", "E/(2*mu) - 1", "2*lam/(E + sqrt(E**2 + 4*lam**2))")}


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


def _outside(got, lo, hi, mu_got, want, mu_want) -> bool:
    """THE ZERO's verdict on a load: the deck's value `got` (its printing room lo <= 0 <= hi, its bound mu_got) against
    the problem's `want` (bound mu_want): True where want lies wholly outside the deck's interval."""
    np = _np()
    got, lo, hi, mu_got, want, mu_want = (np.asarray(v, float) for v in (got, lo, hi, mu_got, want, mu_want))
    fin = np.isfinite(got) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(mu_got) & np.isfinite(want) & np.isfinite(
        mu_want)
    return fin & ((want + mu_want < got + lo - mu_got) | (want - mu_want > got + hi + mu_got))


# THE PROBLEM'S DATA, WITH THEIR BOUND. The catalogue evaluates a datum given as text as Python evaluates it
# (pde_consistency._eval_expr: ^ read as **, numpy for x, y, z, a float t). _py_eval walks the same tree with the same
# operations and carries THE ZERO (1)'s bound beside each value: Python integers exact (their +, -, * and ** with a
# non-negative exponent stay integers), a float literal's conversion, pi and e as the doubles near them. Any other node
# (a name or a function the reader does not hold, a comparison, an attribute) is not read.
_PY_F1 = {"sin": "sin", "cos": "cos", "exp": "exp", "log": "ln", "sqrt": "sqrt", "tan": "tan", "tanh": "tanh",
          "sinh": "sinh", "cosh": "cosh", "abs": "abs", "Abs": "abs"}


def _py_eval(text: str, env: dict):
    import ast
    from decimal import Decimal
    np = _np()
    src = str(text).replace("^", "**")
    tree = ast.parse(src, mode="eval")

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if isinstance(n.value, int):
                return n.value, 0.0
            seg = ast.get_source_segment(src, n) or repr(n.value)
            try:
                exact = Decimal(seg) == Decimal(n.value)
            except Exception:                           # noqa: BLE001
                exact = False
            return n.value, 0.0 if exact else _U * abs(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id], 0.0
            if n.id in ("pi", "e"):
                v = math.pi if n.id == "pi" else math.e
                return v, _U * abs(v)
            raise _NotRead
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v, e = ev(n.operand)
            return (-v if isinstance(n.op, ast.USub) else +v), e
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            a, ea = ev(n.left)
            b, eb = ev(n.right)
            if isinstance(n.op, ast.Pow) and isinstance(a, int) and isinstance(b, int) and abs(b) > 10_000 \
                    and a not in (0, 1, -1):
                raise _NotRead                          # a power no deck needs and no server should compute
            if isinstance(a, int) and isinstance(b, int) and not isinstance(n.op, ast.Div) and not (
                    isinstance(n.op, ast.Pow) and b < 0):
                v = a ** b if isinstance(n.op, ast.Pow) else {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(n.op)]
                return v, 0.0
            ea = ea + (_U * abs(a) if isinstance(a, int) and abs(a) > 2 ** 53 else 0.0)
            eb = eb + (_U * abs(b) if isinstance(b, int) and abs(b) > 2 ** 53 else 0.0)
            if isinstance(n.op, (ast.Add, ast.Sub)):
                v = a + b if isinstance(n.op, ast.Add) else a - b
                return v, ea + eb + _U * np.abs(v)
            if isinstance(n.op, ast.Mult):
                v = a * b
                return v, np.abs(a) * eb + np.abs(b) * ea + ea * eb + _U * np.abs(v)
            if isinstance(n.op, ast.Div):
                return a / b, _div_err(a, ea, b, eb)[1]
            return a ** b, _pow_err(a, ea, b, eb)[1]
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _PY_F1 and len(n.args) == 1
                and not n.keywords):
            x, ex = ev(n.args[0])
            fn = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "tan": np.tan,
                  "tanh": np.tanh, "sinh": np.sinh, "cosh": np.cosh, "abs": np.abs, "Abs": np.abs}[n.func.id]
            return fn(x), _f1_err(_PY_F1[n.func.id], x, ex)[1]
        raise _NotRead
    return ev(tree.body)


# ── THE MATERIAL AGAINST THE PROBLEM'S ELASTIC CONSTANTS ────────────────────────────────────────────────────────────
# MEASURED on a recorded deck: its script wrote YOUNG = mu * 3 * (1 - 2 * nu) / (1 + nu) where E is 2 mu (1 + nu): a
# solid softer by 2 (1 + nu)^2 / (3 (1 - 2 nu)), three orders of magnitude at its nu near 1/2, which was the size of the
# result's error (a wrong result), and no check compared a deck's material with the problem. Where a material the deck's
# elements use states YOUNG and NUE as numbers (in this binary's grammar, `4C -p`: MAT_Struct_StVenantKirchhoff,
# MAT_Struct_ThermoStVenantK and MAT_Struct_Robinson with YOUNG a list, one number of it being a constant modulus,
# ELAST_CoupNeoHooke and the plastic and damage materials) and the config.json beside the deck states the problem's lam
# and mu, or E and nu (each datum under its one name, core.catalogue_inputs.PROBLEM_KEYS; lam and mu first where it
# states both, as result_audit.operator_of reads them), YOUNG is compared with E and NUE with nu, each constant that
# departs named with both values, at THE ZERO (3).
# THE LAW THE ELEMENTS STATE (4C_w1_input.cpp, 4C_w1_mat.cpp): a WALL element reads STRESS_STRAIN plane_strain, the
# three-dimensional law with u_z = 0, whose constants are E = mu (3 lam + 2 mu) / (lam + mu) and nu = lam / (2 (lam + mu))
# (those of the solid elements too), or plane_stress, sigma = 2 mu* eps + lam* tr(eps) I with mu* = E / (2 (1 + nu)) and
# lam* = E nu / (1 - nu^2); the problem's two-dimensional law (lam and mu) is then E* = 4 mu (lam + mu) / (lam + 2 mu),
# nu* = lam / (lam + 2 mu) (from E and nu: E / (1 - nu^2), nu / (1 - nu)), a pair that exists only where lam < 2 mu. A
# material whose elements state both laws is not judged.
def _materials_of(text: str) -> tuple:
    """([(MAT id, material name, {parameter: its text as written, or the list of them})], the deck outside its
    MATERIALS section); ([], ...) where the section is missing or PyYAML cannot read it."""
    blk = re.search(r"^MATERIALS:\s*$(.*?)(?=^[A-Z][A-Z0-9 _/.:-]*?:\s*$|\Z)", text, re.M | re.S)
    if not blk:
        return [], text
    outside = text[:blk.start()] + text[blk.end():]
    try:
        import yaml  # noqa: PLC0415
        from yaml.nodes import MappingNode, ScalarNode, SequenceNode  # noqa: PLC0415
        root = yaml.compose("MATERIALS:" + blk.group(1), Loader=yaml.SafeLoader)
    except Exception:                                   # noqa: BLE001
        return [], outside
    if not isinstance(root, MappingNode) or not root.value or not isinstance(root.value[0][1], SequenceNode):
        return [], outside
    out = []
    for item in root.value[0][1].value:
        mid = name = params = None
        for k, v in (item.value if isinstance(item, MappingNode) else []):
            if not isinstance(k, ScalarNode):
                continue
            if k.value == "MAT" and isinstance(v, ScalarNode):
                mid = v.value
            elif isinstance(v, MappingNode):
                name, params = k.value, {}
                for pk, pv in v.value:
                    if isinstance(pk, ScalarNode) and isinstance(pv, ScalarNode):
                        params[pk.value] = pv.value
                    elif isinstance(pk, ScalarNode) and isinstance(pv, SequenceNode):
                        params[pk.value] = [x.value if isinstance(x, ScalarNode) else None for x in pv.value]
        if mid is not None and name is not None:
            out.append((mid, name, params))
    return out, outside


def _ints(vals) -> set:
    out = set()
    for v in vals:
        try:
            out.add(int(str(v).strip()))
        except (TypeError, ValueError):
            pass
    return out


def _used_materials(mats: list, outside: str) -> set:
    """The MAT ids the deck's elements use: 'MAT <n>' in an element row, 'MAT: <n>' in a domain's element block (outside
    the MATERIALS section), and the MATIDS those materials list (MAT_ElastHyper's summands)."""
    used = _ints(re.findall(r"\bMAT\s+(\d+)\b", outside)) | _ints(
        re.findall(r"^\s*(?:-\s*)?MAT:\s*(\d+)\s*$", outside, re.M))
    by_id = {i: p for m, _n, p in mats for i in _ints([m])}
    grow = list(used)
    while grow:
        p = by_id.get(grow.pop()) or {}
        ids = p.get("MATIDS")
        for i in _ints(ids if isinstance(ids, list) else [ids] if ids is not None else []):
            if i not in used:
                used.add(i)
                grow.append(i)
    return used


def _laws_of(mats: list, outside: str) -> dict:
    """{MAT id: the laws its elements state}: 'plane_stress' or 'plane_strain' where an element row or a domain's element
    block states STRESS_STRAIN beside the MAT, '3-D' where it names the MAT and states none; a MATIDS summand takes the
    laws of the materials that list it."""
    laws: dict = {}
    for row in re.findall(r'"\s*\d+\s+\w+\s+\w+\s+[^"]*\bMAT\s+\d+[^"]*"', outside):
        m = re.search(r"\bMAT\s+(\d+)\b", row)
        s = re.search(r"\bSTRESS_STRAIN\s+(\w+)", row)
        laws.setdefault(int(m.group(1)), set()).add(s.group(1) if s else "3-D")
    for blk in re.finditer(r"^(\s*)MAT:\s*(\d+)\s*$", outside, re.M):
        ind = len(blk.group(1))
        lines = outside[:blk.start()].splitlines()[-12:] + outside[blk.end():].splitlines()[:12]
        s = [re.match(r"^\s*STRESS_STRAIN:\s*[\"']?(\w+)", ln) for ln in lines if len(ln) - len(ln.lstrip()) == ind]
        found = [x.group(1) for x in s if x]
        laws.setdefault(int(blk.group(2)), set()).add(found[0] if len(found) == 1 else "3-D" if not found else "?")
    by_id = {i: p for m, _n, p in mats for i in _ints([m])}
    for mid in list(laws):
        grow = [mid]
        while grow:
            p = by_id.get(grow.pop()) or {}
            ids = p.get("MATIDS")
            for i in _ints(ids if isinstance(ids, list) else [ids] if ids is not None else []):
                if not laws[mid] <= laws.get(i, set()):
                    laws.setdefault(i, set()).update(laws[mid])
                    grow.append(i)
    return laws


def _elastic_constants(cfg: dict, plane_stress: bool):
    """{"YOUNG": (value, its conversions for THE ZERO (3), how config.json gives it), "NUE": ...}: the problem's
    three-dimensional pair, or under plane stress the pair that gives its two-dimensional law (above); None where
    config.json states neither lam and mu nor E and nu as numbers a material can have."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    law = _CONVERSIONS_PLANE_STRESS if plane_stress else _CONVERSIONS
    if num(cfg.get("lam")) and num(cfg.get("mu")) and cfg["lam"] + cfg["mu"] != 0:
        env = {"lam": float(cfg["lam"]), "mu": float(cfg["mu"])}
        of = f"the lam {cfg['lam']!r} and mu {cfg['mu']!r} of config.json give"
        if plane_stress:
            pairs = (("YOUNG", law["E"][0], "under plane stress E* = 4 mu (lam + mu) / (lam + 2 mu)"),
                     ("NUE", law["nu"][0], "under plane stress nu* = lam / (lam + 2 mu)"))
        else:
            pairs = (("YOUNG", law["E"][0], "E = mu (3 lam + 2 mu) / (lam + mu)"),
                     ("NUE", law["nu"][0], "nu = lam / (2 (lam + mu))"))
    elif num(cfg.get("E")) and num(cfg.get("nu")):
        env = {"E": float(cfg["E"]), "nu": float(cfg["nu"])}
        of = f"the E {cfg['E']!r} and nu {cfg['nu']!r} of config.json give"
        pairs = (("YOUNG", "E/(1 - nu**2)", "under plane stress E* = E / (1 - nu^2)"),
                 ("NUE", "nu/(1 - nu)", "under plane stress nu* = nu / (1 - nu)")) if plane_stress else ()
    else:
        return None
    forms = _conversions_of(law, env)
    if not forms:
        return None
    if not pairs:                                       # the problem states the three-dimensional pair itself
        return {"YOUNG": (env["E"], forms["E"], f"config.json states E = {env['E']!r}"),
                "NUE": (env["nu"], forms["nu"], f"config.json states nu = {env['nu']!r}")}
    out = {}
    for (key, expr, said), c in zip(pairs, ("E", "nu")):
        v = float(_py_eval(expr, env)[0])
        out[key] = (v, forms[c], f"{of} {said} = {v!r}")
    return out


def material_against_the_problem(text: str, cfg: dict | None) -> list[str]:
    """Each YOUNG or NUE of a material the deck's elements use that departs from the elastic constants the config.json
    beside the deck states (above), named with both values; [] where the config states none, states regions, or no used
    material states both as numbers."""
    cfg = cfg if isinstance(cfg, dict) else {}
    if cfg.get("regions") is not None:
        return []
    mats, outside = _materials_of(text)
    elastic = [m for m in mats if "YOUNG" in m[2] and "NUE" in m[2]]
    if not elastic or _elastic_constants(cfg, False) is None:
        return []
    used = _used_materials(mats, outside)
    laws = _laws_of(mats, outside)
    stated = "STRESS_STRAIN" in outside
    # where no element row or domain block names a material, the deck's one elastic material is the one it solves with
    judged = [m for m in elastic if str(m[0]).strip().isdigit() and int(m[0]) in used] if used else (
        elastic if len(elastic) == 1 else [])
    out = []
    for mid, name, p in judged:
        law = laws.get(int(str(mid).strip()), set()) if str(mid).strip().isdigit() else set()
        if len(law) > 1 or "?" in law or (not law and stated):
            continue                                    # two laws, or a law this reader did not place
        plane_stress = law == {"plane_stress"}
        want = _elastic_constants(cfg, plane_stress)
        if want is None:
            continue                                    # no pair of this law at the problem's constants
        for key in ("YOUNG", "NUE"):
            raw = p[key]
            if isinstance(raw, list):
                if len(raw) != 1 or raw[0] is None:
                    continue                            # a modulus that varies (a polynomial in the temperature)
                raw = raw[0]
            try:
                got = float(raw)
                lo, hi, _conv = _printed_offsets(str(raw), integer_unit=True)     # its own rounding: _forms_agree's
            except (TypeError, ValueError, ArithmeticError):                      # no number, or none a double holds
                continue
            w, forms, said = want[key]
            if not _departs(got, lo, hi, 0.0, w, forms):
                continue
            where = " on elements under STRESS_STRAIN plane_stress" if plane_stress else ""
            out.append(f"MAT {mid} ({name}) states {key} {str(raw).strip()}{where}, and {said}")
    return out


# ── THE BODY LOAD OR SOURCE AGAINST THE PROBLEM'S ─────────────────────────────────────────────────────────────────────
# WHAT 4C APPLIES, read from its source (4C 2026.2.0-dev, 89519cfe, the source this install's binary is built from) and
# measured on this install (below): a domain condition's load is VAL[i] times FUNCT[i] at the point and time, for each
# dof i whose ONOFF is 1 (a FUNCT of 0 or none: VAL[i] alone), per unit of the reference volume or area.
#   Structure (Discret::Elements::evaluate_neumann, the solid elements): DESIGN VOL NEUMANN CONDITIONS, at the reference
#     coordinates (x, y, z) and the step's total time, component i of the function (its only one where it has one).
#     A WALL element (Wall1::evaluate_neumann, DIM 2) takes DESIGN SURF NEUMANN CONDITIONS per unit area at (x, y, 0),
#     while its stiffness carries THICK: the load per unit volume is VAL FUNCT / THICK.
#   Scalar transport (ScaTraEleCalc::body_force, a pure Scalar_Transport problem): DESIGN VOL or SURF TRANSPORT NEUMANN
#     CONDITIONS (DIM 3 or 2), copied to the generic families, so DESIGN VOL or SURF NEUMANN CONDITIONS act alike; at the
#     element's nodes and the step's time. Its equation is d(phi)/dt - div(D grad phi) = f with a unit capacity
#     (MAT_scatra states a diffusivity alone): the problem's rhoc du/dt - div(k grad u) = f is, in 4C's form, a source
#     f / rhoc, against which a transient deck's is compared.
#   Thermo (Thermo::TimInt::apply_force_external, a pure Thermo problem): DESIGN VOL or SURF NEUMANN CONDITIONS; its
#     equation CAPA dT/dt - div(CONDUCT grad T) = Q, Q compared with the problem's source.
#   Thermo_Structure_Interaction: the structure takes DESIGN VOL NEUMANN CONDITIONS; the thermo field, cloned from it,
#     takes DESIGN VOL THERMO NEUMANN CONDITIONS (tsi_utils' conditions_to_copy), compared with source_T.
# The problem's datum: source_ux, source_uy (, source_uz) of the structure; source_expr of the scalar equation, source_T
# of the thermo-elastic one's temperature; by pde_consistency.datum_at, the one reader of a declared datum. Read only:
# one domain condition per field, on an entity that holds every node of the deck (its legacy NODE ... DVOL / DSURFACE
# rows, or a box mesh's VOLUME row); its functions SYMBOLIC_FUNCTION_OF_SPACE_TIME alone (no VARIABLE), in the names x,
# y, z, t and the functions above; ONOFF of 0 and 1; a WALL load where every element states one THICK. Not read: a
# deck that also loads a node inside the box (its domain load is then not its whole load there; a load on the box's
# boundary is boundary data, not compared here), a transient deck for a steady problem or the reverse, a problem stated
# by regions, any other problem type.
# MEASURED on this install (each a 4C run): the reader's value of a function of x, y and t that holds -x^2, 2^3^2,
# 2^-y, heaviside at 0, log, log10, atan2, pow, fabs, sqrt, exp, sin, cos, pi, '- -2*t' and '3*-y^2' equals 4C's at the
# 64 nodes of a scalar field it holds, at two step times, bit for bit; a HEX8 cube held on its boundary under DESIGN VOL
# NEUMANN VAL [2.5, -1.5, 0] times FUNCT1 = 1 + x + 2*y carries 6.25 and -1.5 (4C's reaction monitor, the integral of
# VAL FUNCT over the reference volume) and its free interior node moves by +x and -y; a plane-strain WALL square under
# DESIGN SURF NEUMANN moves 1.99999999999975 times as far at THICK 1 as at THICK 2; a scalar transport field with no
# Dirichlet condition and a source 3 in DESIGN SURF TRANSPORT NEUMANN, or in DESIGN SURF NEUMANN, reaches 1.5 at t =
# 0.5 and 3 at t = 1 (a unit capacity), and with both 4C stops ('More than one Neumann condition on one node'); a Thermo
# field of CAPA 2 under DESIGN SURF NEUMANN 3 reaches 0.75 and 1.5, under DESIGN SURF THERMO NEUMANN stays 0 (not
# applied: no domain condition is read there); a thermo-structural slab under DESIGN VOL THERMO NEUMANN Q and a body
# force in DESIGN VOL NEUMANN holds T = Q x (1 - x) / (2 k) at its nodes to 8e-17.
_STRUCT, _SCATRA, _THERMO = "structure", "scalar transport", "thermo"
_4C_UNARY = frozenset(("acos", "asin", "atan", "cos", "sin", "tan", "cosh", "sinh", "tanh", "exp", "log", "log10",
                       "sqrt", "heaviside", "fabs"))
_4C_BINARY = frozenset(("add", "sub", "mul", "div", "atan2", "pow"))


def _fn_tokens(text: str) -> list:
    """The tokens 4C's Lexer reads (Core::Utils::SymbolicExpressionDetails::Lexer::advance): spaces and tabs skipped, a
    number digits [. digits] [E|e [+|-] digits] (a number starts with a digit, a '.' needs digits after it), a name
    [alpha_][alnum_]*, the characters + - * / ^ ( ) ,. _NotRead for anything else: a newline, a comparison or logical
    operator (not read here), any other character."""
    out, i, n = [], 0, len(text or "")
    s = text or ""
    while i < n:
        ch = s[i]
        if ch in " \t":
            i += 1
        elif ch.isdigit():
            j = i
            while j < n and s[j].isdigit():
                j += 1
            if j < n and s[j] == ".":
                j += 1
                if not (j < n and s[j].isdigit()):
                    raise _NotRead                      # 4C: "No digits after decimal."
                while j < n and s[j].isdigit():
                    j += 1
            if j < n and s[j] in "eE":
                j += 1
                if j < n and s[j] in "+-":
                    j += 1
                if not (j < n and s[j].isdigit()):
                    raise _NotRead                      # 4C: "No digits in exponent."
                while j < n and s[j].isdigit():
                    j += 1
            out.append(("num", s[i:j]))
            i = j
        elif ch.isalpha() and ch.isascii() or ch == "_":
            j = i
            while j < n and ((s[j].isalnum() and s[j].isascii()) or s[j] == "_"):
                j += 1
            out.append(("name", s[i:j]))
            i = j
        elif ch in "+-*/^(),":
            out.append((ch, None))
            i += 1
        else:
            raise _NotRead
    return out + [("end", None)]


class _FnReader:
    """4C's recursive descent (Parser::parse_term, parse_factor, parse_pow, parse_primary) over one expression: + and -
    from the left, then * and /, then ^ from the left; a primary is (expr), a number, -pow (a number negated in place,
    else -1 times it), pi, a unary function (expr), a binary function (expr, expr) or a variable. The tree's numbers
    index `lits` [(value, lo, hi, conv)] so that it can be read again with a number changed."""

    def __init__(self, text: str, names: tuple, lits: list):
        self.toks, self.k, self.names, self.lits = _fn_tokens(text), 0, names, lits
        self.used = set()

    def _peek(self):
        return self.toks[min(self.k, len(self.toks) - 1)]

    def _take(self, kind):
        if self._peek()[0] == kind:
            self.k += 1
            return True
        return False

    def tree(self):
        node = self._term()
        if self._peek()[0] != "end":
            raise _NotRead                              # 4C: "The remaining string ... is not parsed."
        return node

    def _term(self):
        node = self._factor()
        while self._peek()[0] in ("+", "-"):
            op = self.toks[self.k][0]
            self.k += 1
            node = (op, node, self._factor())
        return node

    def _factor(self):
        node = self._pow()
        while self._peek()[0] in ("*", "/"):
            op = self.toks[self.k][0]
            self.k += 1
            node = (op, node, self._pow())
        return node

    def _pow(self):
        node = self._primary()
        while self._take("^"):
            node = ("^", node, self._primary())
        return node

    def _primary(self):
        kind, val = self._peek()
        if self._take("("):
            node = self._term()
            if not self._take(")"):
                raise _NotRead
            return node
        if kind == "num":
            self.k += 1
            self.lits.append((float(val),) + _printed_offsets(val))
            return ("num", len(self.lits) - 1, 1.0)
        if self._take("-"):
            rhs = self._pow()
            if rhs[0] == "num":                         # a number negated in place
                return ("num", rhs[1], -rhs[2])
            return ("*", ("const", -1.0), rhs)
        if kind == "name":
            self.k += 1
            if val == "pi":
                return ("const", math.pi)
            if val in _4C_UNARY:
                if not self._take("("):
                    raise _NotRead
                node = ("f1", val, self._term())
                if not self._take(")"):
                    raise _NotRead
                return node
            if val in _4C_BINARY:
                if not self._take("("):
                    raise _NotRead
                a = self._term()
                if not self._take(","):
                    raise _NotRead
                b = self._term()
                if not self._take(")"):
                    raise _NotRead
                return ("f2", val, a, b)
            if val in self.names:
                self.used.add(val)
                return ("var", val)
        raise _NotRead


def _fn_eval(node, env: dict, lits: list, changed: dict):
    """(value, bound) of a 4C expression tree at the points of env, by the same double operations as 4C's byte code
    (its constant folding computes the same operations), the bound by THE ZERO (1)."""
    kind = node[0]
    if kind == "num":
        i, sign = node[1], node[2]
        v, e = ((changed[i], _U * abs(changed[i])) if i in changed else (lits[i][0], lits[i][3]))
        return sign * v, e
    if kind == "const":
        return node[1], (0.0 if node[1] == -1.0 else _U * abs(node[1]))
    if kind == "var":
        return env[node[1]], 0.0
    if kind in ("+", "-", "*", "/", "^"):
        a, ea = _fn_eval(node[1], env, lits, changed)
        b, eb = _fn_eval(node[2], env, lits, changed)
        if kind in ("+", "-"):
            return _add_err(a, ea, b, eb, 1.0 if kind == "+" else -1.0)
        return {"*": _mul_err, "/": _div_err, "^": _pow_err}[kind](a, ea, b, eb)
    if kind == "f1":
        x, ex = _fn_eval(node[2], env, lits, changed)
        return _f1_err({"log": "ln"}.get(node[1], node[1]), x, ex)
    a, ea = _fn_eval(node[2], env, lits, changed)
    b, eb = _fn_eval(node[3], env, lits, changed)
    if node[1] in ("add", "sub"):
        return _add_err(a, ea, b, eb, 1.0 if node[1] == "add" else -1.0)
    return {"mul": _mul_err, "div": _div_err, "atan2": _atan2_err, "pow": _pow_err}[node[1]](a, ea, b, eb)


def _sections(text: str) -> dict:
    """{top-level section name: its body text} of the deck."""
    out = {}
    heads = list(re.finditer(r"^([A-Z][A-Z0-9 _/.:<>-]*?):[ \t]*(.*)$", text, re.M))
    for k, m in enumerate(heads):
        end = heads[k + 1].start() if k + 1 < len(heads) else len(text)
        out[m.group(1).strip()] = (m.group(2), text[m.end():end])
    return out


def _yaml_section(secs: dict, name: str):
    """The section `name` as PyYAML composes it (its node), or None."""
    if name not in secs:
        return None
    import yaml  # noqa: PLC0415
    inline, body = secs[name]
    node = yaml.compose(f"{name}: {inline}\n{body}" if inline.strip() else f"{name}:\n{body}", Loader=yaml.SafeLoader)
    return node.value[0][1] if node is not None and node.value else None


def _scalar(node) -> str | None:
    from yaml.nodes import ScalarNode  # noqa: PLC0415
    return node.value if isinstance(node, ScalarNode) else None


def _mapping(node) -> dict:
    """{key: node} of a mapping node (raises _NotRead for another node)."""
    from yaml.nodes import MappingNode, ScalarNode  # noqa: PLC0415
    if not isinstance(node, MappingNode):
        raise _NotRead
    return {k.value: v for k, v in node.value if isinstance(k, ScalarNode)}


def _seq(node) -> list:
    from yaml.nodes import SequenceNode  # noqa: PLC0415
    if not isinstance(node, SequenceNode):
        raise _NotRead
    return list(node.value)


# THE ONE READER OF A SECTION'S ENTRIES AND LISTS. YAML writes a list `[1, 1, 0]` or one item a line (`ONOFF:` with
# `- 1` below it, as yaml.dump writes it), and 4C reads both alike. The text rules of this lint read the first by
# pattern, and took each `- 1` of the second for an entry of its own or read no list at all. Measured on the decks of
# recorded runs: six decks that write their lists one item a line, of runs whose results were right, were told that
# "3 entries in DESIGN LINE DIRICH CONDITIONS" have no `E: <id>` and that FUNCT1 and FUNCT2 are listed by no entry.
# Every rule that reads a condition entry or a list reads it here, the reader _dirichlet_pins_every_node had for its
# own (made the module's): PyYAML composes the section (libyaml's loader where PyYAML has it: one entry per node of a
# slab is thousands of entries), and each scalar keeps the text it is written with (`1e-3`, `null`), as the rules read
# it before.
def _as_read(node):
    """A composed YAML node as text: a mapping as a dict, a sequence as a tuple, a scalar as its own text."""
    from yaml.nodes import MappingNode, SequenceNode  # noqa: PLC0415
    if isinstance(node, MappingNode):
        return {str(k.value): _as_read(v) for k, v in node.value}
    if isinstance(node, SequenceNode):
        return tuple(_as_read(v) for v in node.value)
    return str(node.value).strip() if node is not None else ""


@functools.lru_cache(maxsize=64)
def _section_as_read(name: str, inline: str, body: str):
    """The value of one top-level section as a YAML reader reads it (_as_read), a list in either style; _NotRead where
    YAML cannot read it. Cached, since several rules of one lint read the same section: the value is shared, and no
    reader changes it."""
    try:
        import yaml  # noqa: PLC0415
        node = yaml.compose(f"{name}: {inline}\n{body}" if inline.strip() else f"{name}:\n{body}",
                            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except Exception as e:                                # noqa: BLE001
        raise _NotRead from e
    if node is None or not getattr(node, "value", None):
        return ""
    return _as_read(node.value[0][1])


_ENTRY_START = re.compile(r"^[ \t]*-[ \t]+(?=[A-Za-z_]\w*[ \t]*:)", re.M)
_KEY_LINE = re.compile(r"^[ \t]*(?:-[ \t]+)?([A-Za-z_]\w*)[ \t]*:[ \t]*(.*)$")


def _entries_by_pattern(body: str) -> tuple:
    """The entries of a section YAML cannot read, by pattern: an entry starts at a `- <key>:` line (a `- 1` below a
    list's key is an item of that list), and a list is the flow `[..]` on its key's line or the `- <item>` lines below
    a key that has no value."""
    out = []
    starts = [m.start() for m in _ENTRY_START.finditer(body)]
    for k, s in enumerate(starts):
        lines = body[s:starts[k + 1] if k + 1 < len(starts) else len(body)].split("\n")
        ent: dict = {}
        for i, ln in enumerate(lines):
            m = _KEY_LINE.match(ln)
            if not m:
                continue
            key, val = m.group(1), m.group(2).split(" #")[0].strip()
            if val.startswith("["):
                ent[key] = tuple(x.strip().strip("\"'") for x in val.strip("[]").split(",") if x.strip())
            elif val:
                ent[key] = val.strip("\"'")
            else:
                items = []
                for nxt in lines[i + 1:]:
                    mm = re.match(r"^[ \t]*-[ \t]+(.*)$", nxt)
                    if not mm or _KEY_LINE.match(nxt):
                        break
                    items.append(mm.group(1).strip().strip("\"'"))
                ent[key] = tuple(items)
        out.append(ent)
    return tuple(out)


def _entries_as_read(name: str, inline: str, body: str) -> tuple:
    """The entries of one condition section, in the deck's order: each a dict {key: its text, or a tuple of its items'
    texts for a list}, a list in either YAML style; an item that is no mapping is kept as its text. Read by YAML
    (_section_as_read), by pattern where YAML cannot read the section (_entries_by_pattern)."""
    try:
        v = _section_as_read(name, inline, body)
    except _NotRead:
        return _entries_by_pattern(body)
    return v if isinstance(v, tuple) else ()


def _condition_sections(text: str):
    """(name, its entries as read) of every top-level section of the deck whose name ends with CONDITIONS and names a
    geometry (POINT, LINE, SURF, VOL), each one as often as the deck writes it, in the deck's order (the sections as
    _sections reads them; _entries_as_read)."""
    heads = list(re.finditer(r"^([A-Z][A-Z0-9 _/.:<>-]*?):[ \t]*(.*)$", text, re.M))
    for k, m in enumerate(heads):
        name = m.group(1).strip()
        if name.endswith("CONDITIONS") and re.search(r"\b(POINT|LINE|SURF|VOL)\b", name):
            yield name, _entries_as_read(name, m.group(2), text[m.end():heads[k + 1].start() if k + 1 < len(heads)
                                                                 else len(text)])


def _entry_id(entry) -> str:
    """The `E` id of an entry, as its text, where it is a whole number; '' where it is none."""
    e = entry.get("E", "") if isinstance(entry, dict) else ""
    return e if isinstance(e, str) and e.isdigit() else ""


def _items(entry, key: str) -> list:
    """The items of the list `key` of an entry, as texts (one item where it is written as a scalar); [] where the
    entry has no such key."""
    v = entry.get(key) if isinstance(entry, dict) else None
    if v is None:
        return []
    return [x if isinstance(x, str) else str(x) for x in (v if isinstance(v, tuple) else (v,))]


def _param(secs: dict, section: str, key: str):
    """The scalar text of `key` in `section`, or None."""
    node = _yaml_section(secs, section)
    if node is None:
        return None
    try:
        return _scalar(_mapping(node).get(key))
    except _NotRead:
        return None


def _function(secs: dict, n: int, names: tuple, lits: list):
    """[(tree, the names it reads)] of FUNCT<n>, one per COMPONENT 0, 1, ... in order: SYMBOLIC_FUNCTION_OF_SPACE_TIME
    entries alone (try_create_symbolic_function_of_space_time); _NotRead for any other entry."""
    node = _yaml_section(secs, f"FUNCT{n}")
    if node is None:
        raise _NotRead
    out = []
    for k, item in enumerate(_seq(node)):
        m = _mapping(item)
        if set(m) - {"COMPONENT", "SYMBOLIC_FUNCTION_OF_SPACE_TIME"} or "SYMBOLIC_FUNCTION_OF_SPACE_TIME" not in m:
            raise _NotRead
        comp = _scalar(m.get("COMPONENT")) if "COMPONENT" in m else None
        if comp not in (None, "null", "~", "") and int(comp) != k:
            raise _NotRead
        rd = _FnReader(_scalar(m["SYMBOLIC_FUNCTION_OF_SPACE_TIME"]) or "", names, lits)
        out.append((rd.tree(), rd.used))
    if not out:
        raise _NotRead
    return out


def _entity_nodes(text: str, word: str, e: int):
    """The node ids of design entity e (word DVOL or DSURFACE) as its legacy topology rows state them, 'all' for a box
    mesh's VOLUME row (VOLUME <discretization> DVOL e: the domain's whole volume), or None."""
    if word == "DVOL" and re.search(rf'"VOLUME\s+\w+\s+DVOL(?:UME)?\s+{e}\s*"', text):
        return "all"
    ids = {int(n) for n, d in re.findall(rf'"NODE\s+(\d+)\s+{word}(?:UME)?\s+(\d+)"', text) if int(d) == e}
    return ids or None


def _node_coords(text: str) -> dict:
    out = {}
    for n, x, y, z in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+(\S+)"', text):
        try:
            out[int(n)] = (float(x), float(y), float(z))
        except ValueError:
            continue
    return out


def _times(secs: dict, section: str):
    """The deck's step times t = n TIMESTEP, n = 1 .. NUMSTEP, at most MAXTIME, as `section` states them; None where it
    does not state the three."""
    np = _np()
    try:
        dt, ns, mx = (float(_param(secs, section, "TIMESTEP")), int(float(_param(secs, section, "NUMSTEP"))),
                      float(_param(secs, section, "MAXTIME")))
    except (TypeError, ValueError):
        return None
    if not (dt > 0 and ns > 0 and math.isfinite(dt) and math.isfinite(mx)):
        return None
    t = np.arange(1, ns + 1) * dt
    t = t[t <= mx * (1 + 4 * _U)]
    return t if len(t) else None


def source_against_the_problem(text: str, cfg: dict | None) -> list[str]:
    """The body load or source the deck's domain condition applies (above) against the problem's in the config.json
    beside the deck: one finding per field naming a component, a point and the two values where they part; [] where
    they agree, or where the deck or the problem is not read (it never stops the lint)."""
    try:
        return _source_findings(text, cfg if isinstance(cfg, dict) else {})
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


_CELLS_2D = frozenset(("QUAD4", "QUAD8", "QUAD9", "TRI3", "TRI6", "NURBS4", "NURBS9"))
_CELLS_3D = frozenset(("HEX8", "HEX18", "HEX20", "HEX27", "TET4", "TET10", "WEDGE6", "WEDGE15", "PYRAMID5", "NURBS8",
                       "NURBS27"))


def _cells(text: str, secs: dict) -> set:
    """{(element type, cell type)} of the deck's element rows and of its domains' element blocks."""
    out = set(re.findall(r'"\s*\d+\s+([A-Z][A-Z0-9_]*)\s+([A-Z]+\d+)\s', text))
    for name, (_inline, body) in secs.items():
        if name.endswith(" DOMAIN"):
            el = re.search(r"^(\s+)elements:\s*$(.*)", body, re.M | re.S)
            if el:
                types = re.findall(r"^\s+([A-Z][A-Z0-9_]*):\s*$", el.group(2), re.M)
                kinds = [t for t in types if t not in _CELLS_2D | _CELLS_3D]
                for c in (t for t in types if t in _CELLS_2D | _CELLS_3D):
                    out.update((k, c) for k in kinds[:1])
    return out


def _fields(pt: str, edim: int, eq: str) -> list:
    """[(field, the domain condition sections it applies, the section of its step times, the (section, key) that says
    whether it is stationary, the problem's data keys)] of a deck of problem type pt whose elements are of dimension
    edim (a domain condition is the family of the elements' own dimension: ScaTraEleCalc::body_force reads VolumeNeumann
    for three-dimensional elements and SurfaceNeumann for two-dimensional ones), for the problem's equation."""
    vol = edim == 3
    structure_keys = ["source_ux", "source_uy", "source_uz"] if eq in (
        "elasticity", "near_incompressible", "viscoelastic", "thermoelastic") else []
    scalar_key = {"scalar": ["source_expr"], "thermoelastic": ["source_T"]}.get(eq, [])
    if pt == "Structure" and structure_keys:
        return [(_STRUCT, ["DESIGN VOL NEUMANN CONDITIONS"] if vol else ["DESIGN SURF NEUMANN CONDITIONS"],
                 "STRUCTURAL DYNAMIC", None, structure_keys)]
    if pt == "Scalar_Transport" and scalar_key:
        fam = "VOL" if vol else "SURF"
        return [(_SCATRA, [f"DESIGN {fam} NEUMANN CONDITIONS", f"DESIGN {fam} TRANSPORT NEUMANN CONDITIONS"],
                 "SCALAR TRANSPORT DYNAMIC", ("SCALAR TRANSPORT DYNAMIC", "TIMEINTEGR"), scalar_key)]
    if pt == "Thermo" and scalar_key:
        return [(_THERMO, ["DESIGN VOL NEUMANN CONDITIONS"] if vol else ["DESIGN SURF NEUMANN CONDITIONS"],
                 "THERMAL DYNAMIC", ("THERMAL DYNAMIC", "DYNAMICTYPE"), scalar_key)]
    if pt == "Thermo_Structure_Interaction" and eq == "thermoelastic" and vol:
        return [(_STRUCT, ["DESIGN VOL NEUMANN CONDITIONS"], "TSI DYNAMIC", None, structure_keys),
                (_THERMO, ["DESIGN VOL THERMO NEUMANN CONDITIONS"], "TSI DYNAMIC", ("THERMAL DYNAMIC", "DYNAMICTYPE"),
                 ["source_T"])]
    return []


def _point_loads_inside(text: str, secs: dict, box: list) -> bool:
    """Whether a DESIGN POINT ... NEUMANN entry loads a node off the box's boundary (at the deck's coordinate
    identity), or a node this reader cannot place."""
    points = [name for name in secs if name.startswith("DESIGN POINT") and "NEUMANN" in name]
    if not points:
        return False
    coords = _node_coords(text)
    if not coords:
        return True
    tol = _identity(coords.values())
    dnodes: dict = {}
    for n, e in re.findall(r'"NODE\s+(\d+)\s+DNODE\s+(\d+)"', text):
        dnodes.setdefault(int(e), set()).add(int(n))
    for name in points:
        for e in filter(None, map(_entry_id, _entries_as_read(name, *secs[name]))):   # the entries as YAML reads them
            held = dnodes.get(int(e))
            if not held:
                return True                             # nodes this reader cannot place
            for n in held:
                p = coords.get(n)
                if p is None or not any(abs(p[a] - box[a][s]) <= tol for a in range(len(box)) for s in (0, 1)):
                    return True
    return False


def _source_findings(text: str, cfg: dict) -> list[str]:
    np = _np()
    from tools.interface_stats import gauss_rule
    from tools.pde_consistency import datum_at
    if cfg.get("regions") is not None:
        return []
    secs = _sections(text)
    pt = (_param(secs, "PROBLEM TYPE", "PROBLEMTYPE") or "").strip()
    dim = int(_param(secs, "PROBLEM SIZE", "DIM") or 3)          # the grammar's default, 3
    cells = _cells(text, secs)
    edims = {2 if c in _CELLS_2D else 3 if c in _CELLS_3D else 0 for _k, c in cells}
    if len(edims) != 1 or 0 in edims:
        return []                                       # no element read, or elements of two dimensions
    edim = edims.pop()
    eq = str(cfg.get("equation") or "")
    pdim = 3 if any(cfg.get(k) is not None for k in ("z0", "z1")) else 2
    try:
        box = [(float(cfg[f"{a}0"]), float(cfg[f"{a}1"])) for a in "xyz"[:pdim]]
    except (KeyError, TypeError, ValueError):
        return []
    if pdim > dim or _point_loads_inside(text, secs, box):
        return []
    transient = cfg.get("t_end") not in (None, "", 0, False)
    out = []
    for field, families, dyn, kind, keys in _fields(pt, edim, eq):
        keys = [k for k in keys[:pdim] if isinstance(cfg.get(k), (str, int, float)) and not isinstance(cfg.get(k), bool)]
        entries = []
        for fam in families:
            node = _yaml_section(secs, fam)
            if node is not None:
                entries += [(fam, _mapping(x)) for x in _seq(node)]
        if len(entries) != 1 or not keys:
            continue                                    # no domain condition, or several: not read
        fam, ent = entries[0]
        if set(ent) - {"E", "NUMDOF", "ONOFF", "VAL", "FUNCT", "TYPE"}:
            continue                                    # an entity type or node set name: not read
        e_id = int(_scalar(ent["E"]))
        onoff = [int(_scalar(x)) for x in _seq(ent["ONOFF"])]
        vals = [_scalar(x) for x in _seq(ent["VAL"])]
        functs = [(_scalar(x) or "0") for x in _seq(ent["FUNCT"])]
        functs = [0 if f in ("null", "~", "") else int(f) for f in functs]
        if any(o not in (0, 1) for o in onoff) or len(vals) < len(onoff) or len(functs) < len(onoff):
            continue
        cover = _entity_nodes(text, "DVOL" if fam.startswith("DESIGN VOL") else "DSURFACE", e_id)
        coords = _node_coords(text)
        if cover is None or (cover != "all" and (not coords or set(coords) != cover)):
            continue                                    # the condition's entity does not hold every node of the deck
        thick = None
        if field == _STRUCT and edim == 2:
            ts = set(re.findall(r'"\s*\d+\s+WALL\s+\w+\s+[^"]*\bTHICK\s+(\S+)', text))
            if {k for k, _c in cells} != {"WALL"} or len(ts) != 1:
                continue                                # a WALL load where every element states one THICK, alone
            thick = float(ts.pop())
        # the times: a steady problem's state is the deck's last step (where a function reads t); a transient problem
        # is compared at every step time of the deck within its interval
        if kind is not None:
            stated_kind = _param(secs, *kind)
            if stated_kind is None or transient == (stated_kind.strip() in ("Stationary", "Statics")):
                continue                                # not stated, or a transient deck for a steady problem (or reverse)
        lits: list = []
        names = ("x", "y", "z", "t") if dim == 3 else ("x", "y", "t")
        comps = {}
        for i, key in enumerate(keys):
            if i >= len(onoff) or not onoff[i]:
                comps[key] = None                       # ONOFF 0: no load in that dof
                continue
            val = vals[i]
            lits.append((float(val),) + _printed_offsets(val))
            vi = len(lits) - 1
            fn = _function(secs, functs[i], names, lits) if functs[i] > 0 else None
            if fn is not None:
                if len(fn) > 1 and i >= len(fn):
                    raise _NotRead                      # 4C: "There are n expressions but tried to access component i"
                fn = fn[i] if len(fn) > 1 else fn[0]    # find_modified_component: one expression serves every dof
            comps[key] = (vi, fn, val, functs[i])
        reads = set().union(*[c[1][1] for c in comps.values() if c is not None and c[1] is not None])
        times = _times(secs, dyn) if (transient or "t" in reads) else np.zeros(1)
        if times is None:
            continue
        if transient:
            t0, t1 = float(cfg.get("t0") or 0.0), float(cfg["t_end"])
            times = times[(times >= t0 * (1 - 4 * _U)) & (times <= t1 * (1 + 4 * _U))]
        elif "t" in reads:
            times = times[-1:]
        if not len(times):
            continue
        # WHERE THE TWO ARE COMPARED. SETTING (decides only where the loads are compared, never whether a departure at
        # a point is real; chosen, not derived, as febio_deck_lint's): the 3-point Gauss-Legendre points of the problem's
        # box in each coordinate, and of the deck's z extent where a function of a three-dimensional deck of a
        # two-dimensional problem reads z (else z = 0); every step time of a transient problem's interval, else the
        # last step where a function reads t.
        R, _w = gauss_rule((pdim, 4 if pdim == 2 else 8), 1)
        lo_hi = np.asarray(box, float)
        P = lo_hi[:, 0] + R * (lo_hi[:, 1] - lo_hi[:, 0])
        if dim == 3 and pdim == 2:
            if "z" in reads:
                zs = [c[2] for c in coords.values()] if coords else []
                if not zs:
                    continue
                zq = min(zs) + np.array([0.5 - math.sqrt(0.15), 0.5, 0.5 + math.sqrt(0.15)]) * (max(zs) - min(zs))
                P = np.array([(p[0], p[1], z) for p in P for z in zq])
            else:
                P = np.column_stack([P, np.zeros(len(P))])
        PP = np.tile(P, (len(times), 1))
        TT = np.repeat(np.asarray(times, float), len(P))
        env = {"x": PP[:, 0], "y": PP[:, 1], "z": PP[:, 2] if PP.shape[1] > 2 else np.zeros(len(PP)), "t": TT}
        rhoc = 1.0
        if field == _SCATRA and transient and cfg.get("rhoc") is not None:
            if isinstance(cfg["rhoc"], bool) or not isinstance(cfg["rhoc"], (int, float)):
                continue                                # a capacity given as an expression: not read
            rhoc = float(cfg["rhoc"])
        for key, comp in comps.items():
            def applied(changed, comp=comp):
                if comp is None:
                    return np.zeros(len(PP)), np.zeros(len(PP))
                vi, fn, _val, _f = comp
                v = changed.get(vi, lits[vi][0])
                ev = _U * abs(v) if vi in changed else lits[vi][3]
                if fn is None:
                    out_v, out_e = np.full(len(PP), v), np.full(len(PP), ev)
                else:
                    fv, fe = _fn_eval(fn[0], env, lits, changed)
                    out_v, out_e = _mul_err(v, ev, np.broadcast_to(np.asarray(fv, float), (len(PP),)),
                                            np.broadcast_to(np.asarray(fe, float), (len(PP),)))
                if thick is not None:
                    out_v, out_e = _div_err(out_v, out_e, thick, 0.0)
                return np.asarray(out_v, float), np.asarray(out_e, float)
            with np.errstate(all="ignore"):
                app, mu_app = applied({})
                src_parts, mu_parts = [], []
                for t in times:
                    tt = float(t) if transient else None
                    Q = P[:, :pdim]
                    sv = np.broadcast_to(np.asarray(datum_at(cfg, key, Q, t=tt), float), (len(P),))
                    benv = {n: Q[:, k] for k, n in enumerate("xyz"[:pdim])}
                    if tt is not None:
                        benv["t"] = tt
                    bv, be = _py_eval(cfg[key], benv)
                    bv, be = (np.broadcast_to(np.asarray(bv, float), (len(P),)),
                              np.broadcast_to(np.asarray(be, float), (len(P),)))
                    if rhoc != 1.0:
                        sv, be = _div_err(sv, be + np.abs(bv - sv), rhoc, 0.0)
                    else:
                        be = be + np.abs(bv - sv)
                    src_parts.append(np.asarray(sv, float))
                    mu_parts.append(np.asarray(be, float))
                src, mu_src = np.concatenate(src_parts), np.concatenate(mu_parts)
                if not (np.all(np.isfinite(app)) and np.all(np.isfinite(src))):
                    continue
                up, down = _one_sided(lits, applied, app, mu_app)
                bad = _outside(app, -down, up, mu_app, src, mu_src)
                if not np.any(bad):
                    continue
                k = int(np.argmax(np.where(bad, np.abs(app - src), -1.0)))
            coords_said = "xyz"[:PP.shape[1]] if (dim == 3 and pdim == 2 and "z" in reads) else "xyz"[:pdim]
            where = (f"({', '.join(coords_said)}) = ({', '.join(f'{PP[k, j]:.6g}' for j in range(len(coords_said)))})"
                     + (f", t = {TT[k]:.6g}" if (transient or "t" in reads) else ""))
            a_s, b_s = _two_numbers(float(app[k]), float(src[k]))
            kind = ""
            ratio = _no_multiple(app, app - down - mu_app, app + up + mu_app, src, mu_src)
            if ratio is not None:
                args = list(coords_said) + (["t"] if (transient or "t" in reads) else [])
                kind = (f"; the ratio of the two runs from {ratio[0]:.6g} to {ratio[1]:.6g} over {len(P)} points of "
                        f"the domain{f' and {len(times)} step times' if len(times) > 1 else ''}, so the load this deck "
                        f"applies is not the source times one number, as a wrong sign or a constant factor makes it, "
                        f"but another function of {', '.join(args[:-1])} and {args[-1]}")
            if comp is None:
                how = f"{fam} E {e_id}, ONOFF 0 in this component"
            else:
                _vi, fn, val, fnum = comp
                how = f"{fam} E {e_id}, VAL {val}" + (f" times FUNCT{fnum}" if fn is not None else "") + (
                    f", over the WALL elements' THICK {thick:g}" if thick is not None else "")
            what = (f"the {key[-1]} component of the body load per unit volume" if field == _STRUCT else
                    "the heat source" if field == _THERMO else "the source")
            theirs = (f"the problem's {key} over its rhoc {rhoc!r} there is {b_s} (config.json; 4C's scalar transport "
                      f"equation has a unit capacity)" if rhoc != 1.0 else f"the problem's {key} there is {b_s} "
                      f"(config.json)")
            out.append(f"At {where}, {what} this deck applies is {a_s} ({how}), and {theirs}{kind}.")
            break                                       # one finding per field
    return out


# ── THE INITIAL FIELD AGAINST THE PROBLEM'S INITIAL DATA (4 Dec 2026) ───────────────────────────────────────────────
# INITIALFIELD field_by_function starts a transient thermo or scalar transport run from FUNCT<INITFUNCNO> at t = 0, its
# value at each node (Thermo::TimInt and ScaTraTimIntImpl, set_initial_field). MEASURED on a recorded run whose
# INITFUNCNO names the function of its source: 4C finished normally on every level, the result was wrong, and no check
# said a word; its deck run again here starts from the source at t = 0 at every node, and its field at the end is 18 %
# off the one that starts from 0. zero_field, 4C's default, starts it from 0. What the run starts from is compared with
# the initial data of the problem the side states, as the source is (THE ZERO, at the 3-point Gauss-Legendre points of
# the problem's box), and where they part both are said as they read. Not read: an initial field of another kind, a
# stationary deck or problem, a problem without a box, a function of more than one component.
def initial_field_against_the_problem(text: str, path) -> list[str]:
    """The field a transient deck starts from against the initial data of the problem the side states (above): one
    finding where they part; [] where they agree, or where the deck or the problem is not read (it never stops the
    lint)."""
    try:
        return _initial_findings(text, path) if path is not None else []
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


def _initial_findings(text: str, path) -> list[str]:
    np = _np()
    from core import catalogue_inputs as CI
    from tools.interface_stats import gauss_rule
    secs = _sections(text)
    pt = (_param(secs, "PROBLEM TYPE", "PROBLEMTYPE") or "").strip()
    dyn, kind = {"Thermo": ("THERMAL DYNAMIC", "DYNAMICTYPE"),
                 "Thermo_Structure_Interaction": ("THERMAL DYNAMIC", "DYNAMICTYPE"),
                 "Scalar_Transport": ("SCALAR TRANSPORT DYNAMIC", "TIMEINTEGR")}.get(pt, ("", ""))
    start = (_param(secs, dyn, "INITIALFIELD") or "zero_field").strip()
    if (not dyn or dyn not in secs or start not in ("field_by_function", "zero_field")
            or (_param(secs, dyn, kind) or "").strip() in ("Stationary", "Statics")):
        return []
    side, src = _declared_problem(path)
    if side is None or not CI._transient(side):
        return []
    ini, pdim = side.cfg["initial"], CI.declared_dimension(side)
    field = "T" if side.cfg.get("equation") == "thermoelastic" else next(iter(ini)) if len(ini) == 1 else "u"
    dim, lits = int(_param(secs, "PROBLEM SIZE", "DIM") or 3), []
    n = int(_param(secs, dyn, "INITFUNCNO")) if start == "field_by_function" else 0           # 0: zero_field
    names = ("x", "y", "z", "t") if dim == 3 else ("x", "y", "t")
    fn = _function(secs, n, names, lits) if n else [(("const", 0.0), ())]
    if len(fn) != 1 or pdim > dim:
        return []
    R, _w = gauss_rule((pdim, 4 if pdim == 2 else 8), 1)
    box = np.asarray(CI._box_of(side, pdim), float)
    P = box[:, 0] + R * (box[:, 1] - box[:, 0])
    env = {a: P[:, k] if k < pdim else np.zeros(len(P)) for k, a in enumerate("xyz")}

    def started(changed):
        v, e = _fn_eval(fn[0][0], {**env, "t": np.zeros(len(P))}, lits, changed)
        return tuple(np.broadcast_to(np.asarray(a, float), (len(P),)) for a in (v, e))
    with np.errstate(all="ignore"):
        got, mu = started({})
        up, down = _one_sided(lits, started, got, mu)
        want, mu_want = _py_eval(str(ini[field]), {a: env[a] for a in "xyz"[:pdim]})
        if not np.any(_outside(got, -down, up, mu, want, mu_want)):
            return []
    theirs = f"the problem's initial {field} is {ini[field]} ({src})."
    if not n:
        return [f"{dyn} starts the run from 0 (INITIALFIELD zero_field, 4C's default), and {theirs}"]
    entry = _mapping(_seq(_yaml_section(secs, f"FUNCT{n}"))[0])
    written = _scalar(entry["SYMBOLIC_FUNCTION_OF_SPACE_TIME"])
    try:                                                # the text at t = 0; _FnReader read it, so it is arithmetic
        import sympy as sp
        from core.safe_expr import to_sympy             # read, never run (security rule 2)
        sym = {a: sp.Symbol(a) for a in "xyzt"}
        said = str(to_sympy(written.replace("^", "**"), locals=sym).subs(sym["t"], 0)).replace("**", "^")
    except Exception:                                   # noqa: BLE001 -- a function of 4C's that sympy does not hold
        said = f"{written} with t = 0"
    return [f"{dyn} starts the run from FUNCT{n} at t = 0 (INITIALFIELD field_by_function, INITFUNCNO {n}), which is "
            f"{said}, and {theirs}"]


def _one_sided(lits: list, applied, app, mu_app) -> tuple:
    """(up, down): THE ZERO (2) of a datum evaluated by `applied(changed)` -> (value, bound): the sums over the printed
    numbers of the largest one-sided change upward and downward, each number moved to either end of its interval in
    turn, a nonzero change carrying the bounds of the two evaluations it is the difference of."""
    np = _np()
    up, down = np.zeros(np.shape(app)), np.zeros(np.shape(app))
    for i, (v, lo, hi, _conv) in enumerate(lits):
        if lo == 0.0 and hi == 0.0:
            continue
        best_up, best_down = np.zeros(np.shape(app)), np.zeros(np.shape(app))
        for off in (lo, hi):
            moved, mu_moved = applied({i: v + off})
            ch = moved - app
            slack = np.where(ch != 0, mu_moved + mu_app, 0.0)
            best_up = np.maximum(best_up, np.where(ch > 0, ch + slack, 0.0))
            best_down = np.maximum(best_down, np.where(ch < 0, -ch + slack, 0.0))
        up, down = up + best_up, down + best_down
    return up, down


def _no_multiple(app, lo, hi, src, mu_src):
    """THE LOAD IS NO CONSTANT MULTIPLE OF THE SOURCE: (the least, the greatest ratio app / src) where no one number c
    makes c times the source the load applied at every point compared, else None (the FEBio deck check's rule, one code
    with febio_deck_lint._no_multiple; test_the_two_deck_checks_hold_one_zero holds the two equal). A load with a wrong
    sign is -1 times the source everywhere, one with a capacity or a thickness left out that constant times it: one
    number, said as before without this. At each point whose source's sign its bound decides (src - mu_src > 0 or
    src + mu_src < 0), the c that take a value within the source's bound [src - mu_src, src + mu_src] into the applied
    load's [lo, hi] (THE ZERO (1) and (2) of the comparison) form one interval; where the intervals of all such points
    share no c, no one number does. A point whose source's bound holds 0, or whose bounds are not finite, decides
    nothing and is left out."""
    np = _np()
    s_lo, s_hi = src - mu_src, src + mu_src
    pos, neg = s_lo > 0, s_hi < 0
    keep = (pos | neg) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(s_lo) & np.isfinite(s_hi)
    if not np.any(keep):
        return None
    with np.errstate(all="ignore"):
        a_lo, a_hi, b_lo, b_hi = lo / s_lo, lo / s_hi, hi / s_lo, hi / s_hi
        # c s in [lo, hi] for some s of the bound: c in [lo / s, hi / s] where s > 0, in [hi / s, lo / s] where s < 0
        c_lo = np.where(pos, np.minimum(a_lo, a_hi), np.minimum(b_lo, b_hi))[keep]
        c_hi = np.where(pos, np.maximum(b_lo, b_hi), np.maximum(a_lo, a_hi))[keep]
        if np.max(c_lo) <= np.min(c_hi):
            return None
        r = (np.asarray(app, float) / np.asarray(src, float))[keep]
    return float(np.min(r)), float(np.max(r))


def _two_numbers(a: float, b: float) -> tuple:
    """a and b printed with the fewest significant digits, 6 or more, that tell them apart."""
    for d in range(6, 18):
        sa, sb = f"{a:.{d}g}", f"{b:.{d}g}"
        if sa != sb:
            return sa, sb
    return repr(float(a)), repr(float(b))


def valid_sections(bin_path, ld: str | None = None) -> set:
    """Section names the installed binary accepts (see `grammar`)."""
    return grammar(bin_path, ld)["sections"]


def unknown_sections(text: str, valid: set, elements: set | None = None) -> list[str]:
    """Deck sections the binary's grammar does not know, each with the closest names it does know.
    Measured: the dominant worker failure is a section name invented by analogy
    ('IO/RUNTIME VTK OUTPUT/THERMO', 'SOLIDSCATRA ELEMENTS'), and 4C stops at the first one."""
    # SETTING (a guard on the tool's own grammar dump; decides only whether this check runs): a dump with fewer than
    # 100 section names is taken as incomplete, and no section is called unknown against it
    if len(valid) < 100:
        return []
    out = []
    names = sorted(valid)
    elem_sections = sorted(n for n in names if n.endswith(" ELEMENTS"))
    for s in dict.fromkeys(re.findall(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", text, re.M)):
        if s in valid or re.fullmatch(r"FUNCT\d+", s):
            continue
        msg = f"section '{s}' is not in the binary's grammar (`4C -p`)"
        words = s.split()
        if elements and s.endswith(" ELEMENTS") and words[0] in elements:
            # 'SOLIDSCATRA ELEMENTS': the first word is an element TYPE, not a section (measured)
            msg += (f"; '{words[0]}' is an ELEMENT TYPE that goes on the element lines inside one of the element "
                    f"sections the binary knows: {', '.join(elem_sections)}")
        else:
            close = closest_sections(s, names)
            if close:
                msg += f"; closest known: {', '.join(repr(c) for c in close)}"
        out.append(msg)
    # a PARAMETER written at the top level: `CALCFLUX_BOUNDARY: "diffusive"` at column 0 is a section to 4C
    # ('Section CALCFLUX_BOUNDARY is not a valid section name', measured te4c13); a key WITH a value on its
    # line is not a section head, so the loop above never saw it
    for key, val in dict.fromkeys(re.findall(r"^([A-Z][A-Z0-9_]*):[ \t]+(\S.*)$", text, re.M)):
        if key in valid or re.fullmatch(r"FUNCT\d+", key):
            continue
        close = closest_sections(key, names)
        out.append(f"top-level key `{key}: {val[:30]}` is not a section name (`4C -p`); a parameter belongs INSIDE its "
                   f"section, indented under the section head (a key at column 0 is read as a section)"
                   + (f"; the sections whose names come closest: {', '.join(repr(c) for c in close[:3])}" if close else ""))
    return out


def _tokens(name: str) -> list[str]:
    return [w for w in re.split(r"[ /_-]+", name.upper()) if w]


def _acronym_cover(u: list, ct: list) -> tuple:
    """Candidate words that are the initials of a run of the unknown's words (TSI <- THERMO STRUCTURE
    INTERACTION), and the unknown-word indices such a run covers."""
    acr, cov = set(), set()
    for y in ct:
        if 3 <= len(y) <= 5 and y.isalpha():   # two letters match by accident (LS <- LINE STRUCTURE)
            for k in range(len(u) - len(y) + 1):
                if "".join(w[0] for w in u[k:k + len(y)]) == y:
                    acr.add(y)
                    cov |= set(range(k, k + len(y)))
    return acr, cov


def closest_sections(unknown: str, names: list, n: int = 5) -> list[str]:
    """Known names ranked by word similarity both ways, each word weighted by how rare it is across
    the grammar (common words like RUNTIME/VTK/OUTPUT count less than the word that distinguishes the
    name), so 'IO/RUNTIME VTK OUTPUT/THERMO' lists THERMAL DYNAMIC/RUNTIME VTK OUTPUT among its five
    (character ratios alone ranked it sixth, measured on the installed grammar). A known word that is
    the acronym of a run of the unknown's words counts as an exact match of that run, so 'THERMO
    STRUCTURE INTERACTION DYNAMIC' finds TSI DYNAMIC (measured on a worker deck)."""
    u = _tokens(unknown)
    if not u:
        return []
    toks = {c: _tokens(c) for c in names}
    freq = Counter(w for ct in toks.values() for w in set(ct))
    def wt(w):
        return 1.0 / (1.0 + math.log(freq.get(w, 0) + 1))
    def best(a, bs):
        return max((difflib.SequenceMatcher(None, a, b).ratio() for b in bs), default=0.0)
    scored = []
    for c, ct in toks.items():
        if not ct:
            continue
        acr, cov = _acronym_cover(u, ct)
        num = (sum(wt(a) * (1.0 if i in cov else best(a, ct)) for i, a in enumerate(u))
               + sum(wt(b) * (1.0 if b in acr else best(b, u)) for b in ct))
        den = sum(wt(a) for a in u) + sum(wt(b) for b in ct)
        scored.append((num / den, c))
    scored.sort(key=lambda p: (-p[0], p[1]))
    # SETTING (decides only which names a finding suggests): the n best known names that score 0.45 or more
    return [c for sc, c in scored[:n] if sc >= 0.45]


# SETTING (a display cap): n, the number of 4C's own error lines quoted
def fourc_error_lines(log_text: str, n: int = 8) -> str:
    """4C's own error block after 'PROC 0 ERROR' (the first n non-empty lines), or -- when the binary
    died on a signal instead of an error message -- the signal and the last thing 4C printed before
    it (measured: a flux-output table dividing by a zero boundary area ends in 'Floating point
    exception' with no error line at all), or ''. Read on a console a 4C run wrote (is_fourc_console,
    or the console of a command that ran 4C on a deck): the signal block and an 'ERROR:' line are no
    code's own, so in another code's log they are no 4C stop."""
    lines = log_text.splitlines()
    for i, ln in enumerate(lines):
        if "PROC 0 ERROR" in ln:
            said = []
            for l in lines[i + 1:i + 16]:
                if not l.strip():
                    continue            # a blank line separates the message from the offending snippet
                if re.match(r"\s*\d+#\s", l) or set(l.strip()) <= set("=-"):
                    break               # the stack frames and rulers after the message are not the message
                if "MPI_ABORT" not in l:
                    said.append(l.strip())
            return " | ".join(said[:n])
    for i, ln in enumerate(lines):
        if ln.startswith("ERROR:"):
            # the YAML reader's own stop (no PROC 0 block): the message, then the offending line with its
            # position marker, up to the first stack frame (measured: 'ERROR: could not find ':' colon after
            # key' / '204:40: 2 TRANSP QUAD4 2 3 12 11 MAT 1 TYPE Std' -- an unquoted table row)
            said = [ln.strip()]
            for l in lines[i + 1:i + 6]:
                if re.match(r"\s*\d+#\s", l) or set(l.strip()) <= set("=-"):
                    break
                if l.strip():
                    said.append(l.strip())
            return " | ".join(said[:n])
    for i, ln in enumerate(lines):
        if "*** Process received signal ***" in ln:
            sig = next((l.split("Signal:", 1)[1].strip() for l in lines[i:i + 4] if "Signal:" in l), "signal")
            code = next((l.split("Signal code:", 1)[1].strip() for l in lines[i:i + 5] if "Signal code:" in l), "")
            before = [l.strip() for l in lines[max(0, i - 12):i] if l.strip() and not set(l.strip()) <= set("+-|=")]
            return (f"4C died on {sig}" + (f" ({code})" if code else "") + " with no error message; the last "
                    f"thing it printed: " + " | ".join(before[-2:]))
    return ""


# MEASURED ON THIS INSTALL (a plane-strain WALL deck, statics, no tolerances of its own): 4C's status
# test then joins the update norm (< 1e-10) and the residual norm (< 1e-8), both "(Unscaled 2-Norm,
# Absolute)", with AND; a refined mesh stalled at a residual of 1.9e-8 at round-off and 4C stopped
# with "The nonlinear solver did not converge!". With TOLRES 1e-08, NORM_RESF "Rel" and
# NORMCOMBI_RESFDISP "Or" the same decks converged. A fluid-structure cell lost its finest level to
# exactly this, and no answer of ours named it.
_ABSOLUTE_RESIDUAL = re.compile(r"F-Norm = [^\n]*\n\s*\(Unscaled 2-Norm, Absolute\)")


def fourc_stop_answer(console: str) -> str:
    """What a 4C stop in this console means, when its cause was measured on this install, or ''."""
    text = console or ""
    if "The nonlinear solver did not converge" in text and _ABSOLUTE_RESIDUAL.search(text):
        return ("4C judged the residual ABSOLUTE (its status test prints '(Unscaled 2-Norm, Absolute)'): "
                "with no TOLRES, NORM_RESF and NORMCOMBI_RESFDISP in STRUCTURAL DYNAMIC it asks the update "
                "below 1e-10 AND the residual below 1e-8, and a refined mesh stalls at round-off above "
                "that. Measured on this install: a linear plane-strain wall stopped exactly so when refined "
                "and converged on every mesh with TOLRES: 1e-08, NORM_RESF: \"Rel\" and "
                "NORMCOMBI_RESFDISP: \"Or\" in STRUCTURAL DYNAMIC")
    return ""


_FOURC_ERROR_LINE = re.compile(r"PROC \d+ ERROR in \S*4C_\w+\.[ch]pp, line \d+")


def is_fourc_console(text: str) -> bool:
    """A CONSOLE A 4C RUN WROTE, as the served 4C contracts recognise one (coupling_knowledge, _is_4c_console): the
    framed banner a 4C run prints once it has its arguments (a line '4C' framed in '*', with its version and git SHA1
    lines, then 'Trilinos Version:'), or 4C's own error line, 'PROC <n> ERROR in <one of 4C's 4C_* source files>, line
    <n>', which a run stopped on its arguments prints without the banner. A log that only mentions 4C is none: a 4C stop
    is said only of a log a 4C run wrote (measured: a DUNE run's MPI abort and a Kratos script's own 'ERROR:' line were
    served as '4C stopped in run_level1_A.log')."""
    text = text or ""
    return "Trilinos Version:" in text or ("git SHA1" in text and any(
        ln.strip()[:1] == "*" and ln.strip().strip("*").strip() == "4C" for ln in text.splitlines())) or bool(
        _FOURC_ERROR_LINE.search(text))


def lint_deck(text: str, cfg: dict | None = None, path=None) -> list[str]:
    """Deck defects measured on worker decks (each one made 4C stop or solve the wrong problem). `cfg` is
    the config.json beside the deck when the caller has it: the interface it declares ("interface",
    "interface_legs" or "iface") is a box side's interface (_declared_edge); without it no edge is. `path` is the
    deck's file where the caller has it: the problem of its folder states which box edges are held (_problem_edges)."""
    why: list[str] = []
    why += _yaml_parse_error(text)
    # THE TABLE ROWS AS 4C READS THEM: an unquoted row that is one string is read like a quoted one (_rows_as_read)
    text = _rows_as_read(text)[0]
    secs = re.findall(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", text, re.M)
    dup = sorted({x for x in secs if secs.count(x) > 1})
    if dup:
        why.append("section(s) written twice: " + ", ".join(dup))
    if "Thermo_Structure_Interaction" in text:
        if "CLONING MATERIAL MAP" not in text:
            why.append("TSI needs a CLONING MATERIAL MAP pairing the structure material with the MAT_Fourier thermal material")
        # the value of the first COUPVARIABLE key, as YAML reads it (bare or quoted)
        cv = re.search(r"""^\s*COUPVARIABLE\s*:\s*["']?([A-Za-z_]+)""", text, re.M)
        if not cv or cv.group(1) != "Temperature":
            why.append('TSI DYNAMIC/PARTITIONED needs COUPVARIABLE "Temperature" (the default gives zero thermal strain)')
        if re.search(r"\b(WALL|SOLID) QUAD4\b|\bTRI3\b", text):
            why.append("4C has no 2-D thermo-elastic element; the route is a one-element-thick SOLIDSCATRA HEX8 slab")
        if "monitor_reaction" in text and "IO/MONITOR STRUCTURE DBC" not in text:
            why.append("TAG: monitor_reaction writes nothing without an IO/MONITOR STRUCTURE DBC section")
        if "DESIGN VOL THERMO DIRICH" in text:
            why.append("DESIGN VOL THERMO DIRICH imposes the temperature volume-wide (no heat equation is solved); "
                       "use SURF (outer) and POINT (interface) THERMO DIRICH")
        # a temperature condition filed under the STRUCTURAL Dirichlet family: 4C stops with
        # '1 DOFs given but 3 expected in Point Dirichlet boundary condition' (measured)
        for head, read in _condition_sections(text):      # the entries as a YAML reader reads them
            if (re.fullmatch(r"DESIGN (POINT|LINE|SURF|VOL) DIRICH CONDITIONS", head)
                    and any(isinstance(e, dict) and e.get("NUMDOF") == "1" for e in read)):
                kind = head.split()[1]
                why.append(f"{head} has an entry with NUMDOF 1: that family carries the 3 displacement dofs of the slab "
                           f"(NUMDOF 3, ONOFF/VAL/FUNCT with three entries); a temperature value belongs in "
                           f"DESIGN {kind} THERMO DIRICH CONDITIONS (NUMDOF 1)")
    if "Scalar_Transport" in text:
        if "THERMAL DYNAMIC:" in text and "SCALAR TRANSPORT DYNAMIC:" not in text:
            why.append("Scalar_Transport needs `SCALAR TRANSPORT DYNAMIC`, not `THERMAL DYNAMIC`")
        # Dirichlet data filed under the THERMO family in a scalar-transport deck: the scalar field
        # never reads THERMO DIRICH (it belongs to the Thermo/TSI field), so the deck has no Dirichlet
        # condition at all, the stationary solve is singular and 4C returns a uniform field of order
        # 1e13 while reporting 'finished normally'. Measured on a served thermo-elastic participant's
        # deck: phi_1 = 7.5e12 at every node; the same deck with the two families renamed to DIRICH
        # gave the expected field. Two runs of one round lost their thermal side to exactly this.
        if (re.search(r"^DESIGN (POINT|LINE|SURF|VOL) THERMO DIRICH CONDITIONS:\s*$", text, re.M)
                and not re.search(r"^DESIGN (POINT|LINE|SURF|VOL) DIRICH CONDITIONS:\s*$", text, re.M)):
            why.append("every Dirichlet datum of this Scalar_Transport deck sits in a THERMO DIRICH family, which "
                       "the scalar field never reads (it belongs to the Thermo/TSI field): the deck has NO Dirichlet "
                       "condition, the stationary solve is singular, and 4C returns a uniform field of order 1e13 "
                       "while reporting 'finished normally'. Put the outer datum and the interface values in "
                       "DESIGN LINE / POINT DIRICH CONDITIONS (NUMDOF 1)")
        # THE FLUX READ-BACK PAIR, named where the binary stops on it (measured on this install at QUAD4, QUAD9 and in
        # one-layer HEX8 and HEX27 slabs): CALCFLUX_BOUNDARY without a SCATRA FLUX CALC condition stops 4C in the
        # scatra time integration; the condition without CALCFLUX_BOUNDARY reads nothing back and stops nothing, and a
        # deck with neither runs (a recovery that re-assembles the flux on its own cells needs neither); with both, 4C
        # reads the flux back on the parent cells its scatra boundary element takes, the cases of its switch over the
        # parent's shape (4C_scatra_ele_boundary_calc.cpp:122-160), and stops on every other (its default branch:
        # measured at QUAD9, QUAD8 and HEX20; QUAD8 and HEX20 are no scatra elements of this build either, 'Element
        # shape ... not activated', and TET10 and PYRAMID5 are). The parents are read from the deck's element rows; a
        # LINE or POINT row is no parent of a LINE or SURF flux condition. A contract whose recovery reads 4C's own
        # boundary flux asks for the pair in its own served check.
        _cfb = re.search(r"""^\s*CALCFLUX_BOUNDARY\s*:\s*["']?([A-Za-z]+)""", text, re.M)
        if _cfb and _cfb.group(1) != "No":
            _off = sorted({c for c in re.findall(r'"\s*\d+\s+\w+\s+([A-Z]+\d+)\s+\d', text)
                           if c not in _SCATRA_BOUNDARY_PARENTS and not c.startswith(("LINE", "POINT"))})
            if "FLUX CALC" not in text:
                why.append("CALCFLUX_BOUNDARY is set and no `SCATRA FLUX CALC LINE CONDITIONS` (SURF in 3-D) entry "
                           "names a boundary: 4C stops with 'Flux output requested without corresponding boundary "
                           "condition specification!'")
            elif _off:
                why.append(f"CALCFLUX_BOUNDARY with a SCATRA FLUX CALC entry on {', '.join(_off)} elements: 4C's "
                           f"scatra boundary element takes no {' or '.join(_off)} parent (it takes "
                           f"{', '.join(_SCATRA_BOUNDARY_PARENTS)} parents only) and stops with 'Not implemented for "
                           f"discretization type: {_off[0].lower()}!' (4C_scatra_ele_boundary_calc.cpp, line 160)"
                           + _parents_of_the_decks_degree(_off))
        if re.search(r"^IO:\s*$", text, re.M):
            why.append("an `IO:` section in a Scalar_Transport deck is rejected; the VTU appears without it")
    # SAID OF A SIDE THAT OWES A FLUX: one whose config.json declares an interface (where no config.json is read, as
    # before). Measured on the decks of recorded runs: it was said of every Thermo deck, nine of them the decks of
    # three runs whose results were right and whose config.json declares no interface, a side that owes no flux.
    if re.search(r'PROBLEMTYPE:\s*"?Thermo"?\s*$', text, re.M) and _owes_a_flux(cfg):
        why.append("PROBLEMTYPE Thermo writes no scatra flux output and knows no CALCFLUX_BOUNDARY; a consistent heat flux comes from Scalar_Transport")
    badkw = sorted({w for w in re.findall(r'"NODE\s+\d+\s+(D[A-Z]+)\s+\d+"', text) if w not in _TOPO_WORDS})
    if badkw:
        why.append(f"topology entries use {', '.join(badkw)} -- the entity words are DNODE, DLINE, DSURFACE, DVOL "
                   "(anything else defines nothing and 4C silently drops the conditions on it); " + _TOPOLOGY_PAIRS)
    topo = set(re.findall(r"\b(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)", text))
    for b in re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\s*$)", text, flags=re.M):
        head = b.split(":", 1)[0].strip()
        if head.endswith("CONDITIONS"):
            # every condition family with a geometry word -- DESIGN ... and SCATRA FLUX CALC LINE CONDITIONS alike
            # (measured: a flux-calc line on a DLINE with no topology section escaped a DESIGN-only check and
            # 4C stopped with 'DLine 1 not in range [0:0[')
            kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", head)
            if not kw:
                continue
            kind = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[kw.group(1)]
            # the entries as a YAML reader reads them (_entries_as_read): a list written one item a line is no entry
            entries = _entries_as_read(head, "", b.split("\n", 1)[1] if "\n" in b else "")
            noid = [e for e in entries if not (_entry_id(e) or (isinstance(e, dict) and "NODE_SET_NAME" in e))]
            if noid:
                why.append(f"{len(noid)} entr{'y' if len(noid) == 1 else 'ies'} in {head} without `E: <id>`")
            missing = sorted({x for x in map(_entry_id, entries) if x and (kind, x) not in topo}, key=int)
            if missing:
                why.append(f"{head} names E id(s) {', '.join(missing[:6])} that no *-NODE TOPOLOGY section defines" + _E_IS_A_DESIGN_ID)
    digits = _declared_digits(cfg)                       # the coordinate identity's digits (see _identity)
    why += _functions_no_entry_lists(text)
    why += _degenerate_elements(text, digits)
    why += _quad9_node_order(text)
    why += _lines_without_an_element_edge(text)
    why += _unquoted_table_rows(text)
    why += _elements_with_unknown_nodes(text)
    why += _topology_with_unknown_nodes(text)
    why += _dirichlet_pins_every_node(text, cfg)
    why += _dirichlet_on_a_slab_face(text, cfg)
    why += _dirichlet_releases_a_pinned_dof(text)
    why += _two_conditions_on_one_entity(text)
    why += _coupvariable_in_the_wrong_section(text)
    why += _flux_calc_off_the_held_nodes(text, digits)
    why += _box_side_facts(text, cfg, path)
    why += _bad_hex8_slabs(text, digits)
    why += _interior_lines(text, digits)
    why += _double_star_in_functions(text)
    why += _dim_against_cells(text)
    why += _thermo_in_the_wrong_field(text)
    why += _element_material_unread(text)
    why += _missing_runtime_output(text)
    why += material_against_the_problem(text, cfg)
    why += source_against_the_problem(text, cfg)
    why += initial_field_against_the_problem(text, path)
    return why


def _owes_a_flux(cfg) -> bool:
    """Whether the side whose config.json is `cfg` owes a flux at an interface: its config.json declares one (the keys
    openPASO's checks read, participant_lib.openpaso_interface.interface_declared). True where no config.json is read
    (`cfg` empty or None): the deck is judged as it was without its config."""
    if not isinstance(cfg, dict) or not cfg:
        return True
    try:
        from participant_lib.openpaso_interface import interface_declared   # noqa: PLC0415
        return bool(interface_declared(cfg))
    except Exception:                                   # noqa: BLE001
        return True


# A FUNCTn THAT NO ENTRY LISTS IS EVALUATED NOWHERE. Measured on this install: a deck with an unused
# FUNCT1 ran normally and gave the same displacement as one without it. On a fluid-structure round a 4C
# side built the imported traction into FUNCT1 and FUNCT2 and loaded its edge with a constant VAL and
# FUNCT [0, 0]; the lint said nothing, because some FUNCT list elsewhere was not all zeros. Each
# function is judged on its own: listed by any key that names a function (FUNCT: [..], *FUNCNO, ...)
# or by a legacy `FUNCT <n>` line; any such mention counts, so an unparsed reference is never accused.
_FUNC_KEY = re.compile(r"^[ \t]*(?:-[ \t]*)?([A-Za-z_]*FUNC[A-Za-z_]*)[ \t]*:[ \t]*(.*)$", re.M)


def _names_a_function(key: str) -> bool:
    """Whether a key names a function by its number (FUNCT, VELFUNCNO, INITFUNCNO, ...), not a definition's key."""
    k = key.upper()
    return "FUNC" in k and not k.startswith(("SYMBOLIC", "VARFUNCTION")) and "FUNCTION_OF" not in k


def _functions_no_entry_lists(text: str) -> list[str]:
    defined = sorted({int(n) for n in re.findall(r"^FUNCT(\d+):[ \t]*$", text, re.M)})
    if not defined:
        return []
    used: set = set()
    for key, val in _FUNC_KEY.findall(text):
        if not _names_a_function(key):
            continue                                    # a definition, not a reference
        used |= {int(x) for x in re.findall(r"(?<![\w.])\d+(?![\w.])", val)}
    # a list written one item a line (`FUNCT:` with `- 1` below it) leaves its key's line empty: the entries are read as
    # a YAML reader reads them (_entries_as_read)
    for _name, entries in _condition_sections(text):
        for e in entries:
            for key in (e if isinstance(e, dict) else ()):
                if _names_a_function(key):
                    used |= {int(x) for it in _items(e, key) for x in re.findall(r"(?<![\w.])\d+(?![\w.])", it)}
    for m in re.finditer(r"\bFUNCT((?:[ \t]+\d+)+)", text):
        used |= {int(x) for x in m.group(1).split()}
    lost = [n for n in defined if n not in used]
    if not lost:
        return []
    names = ", ".join(f"FUNCT{n}" for n in lost)
    return [f"{names} {'is' if len(lost) == 1 else 'are'} defined and no entry lists "
            f"{'it' if len(lost) == 1 else 'them'} (no FUNCT: [..] or *FUNCNO names "
            f"{', '.join(str(n) for n in lost)}): 4C evaluates {'it' if len(lost) == 1 else 'them'} "
            f"nowhere and the run finishes normally, so a load or source built there is not applied "
            f"(measured on this install: a deck with a function no entry listed gave the same field as one "
            f"without it). Name the function in the FUNCT: [..] entry of the condition that should carry it"]


def _missing_runtime_output(text: str) -> list[str]:
    """A TSI deck that runs to 'finished normally' and writes no VTU is useless to a recovery that reads VTU
    (measured on a ladder-loop deck: TSI run U finished, no structure-*.vtu, no thermo-*.vtu)."""
    out = []
    if "Thermo_Structure_Interaction" in text:
        if "IO/RUNTIME VTK OUTPUT/STRUCTURE" not in text or not re.search(r"DISPLACEMENT:\s*true", text, re.I):
            out.append("a TSI deck writes no structure VTU without `IO/RUNTIME VTK OUTPUT` (INTERVAL_STEPS 1) and "
                       "`IO/RUNTIME VTK OUTPUT/STRUCTURE` with OUTPUT_STRUCTURE true and DISPLACEMENT true; the run "
                       "finishes 'normally' with nothing to read")
        if "THERMAL DYNAMIC/RUNTIME VTK OUTPUT" not in text or not re.search(r"TEMPERATURE:\s*true", text, re.I):
            out.append("a TSI deck writes no thermo VTU without `THERMAL DYNAMIC/RUNTIME VTK OUTPUT` with OUTPUT_THERMO "
                       "true and TEMPERATURE true")
    # Scalar_Transport is NOT judged here: measured 2026-09-12 (deck step trial, this binary), a scatra deck with
    # no IO section at all wrote scatra-00000/00001 VTU files and the .pvd by default -- the earlier finding
    # named a defect on a deck that ran and was right, and would have cost a repair round for nothing.
    return out


def _degenerate_elements(text: str, digits=None) -> list[str]:
    """2-D elements with zero or negative signed area from the deck's own NODE COORDS: a twisted or
    clockwise node order. 4C reports it only as 'The determinant of the matrix is equal zero or
    negative!' or a floating point exception in the element evaluation (measured on a worker deck:
    70 of 80 quads written as (i, i+1, i+NX, i+NX+1) instead of counter-clockwise). Zero is the area's
    zero at the deck's coordinate identity (_area_identity of _identity)."""
    xy = {}
    for n, x, y in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+\S+"', text):
        try:
            xy[int(n)] = (float(x), float(y))
        except ValueError:
            continue
    if not xy:
        return []
    tol = _identity(xy.values(), digits)
    els = re.findall(r'"\s*(\d+)\s+\w+\s+(QUAD4|QUAD9|TRI3)\s+((?:\d+\s+)+)', text)
    bad, total, first = 0, 0, None
    for e, kind, ids in els:
        nodes = [int(i) for i in ids.split()][:3 if kind == "TRI3" else 4]     # QUAD9: its four corners first
        if len(nodes) < 3 or any(i not in xy for i in nodes):
            continue
        total += 1
        p = [xy[i] for i in nodes]
        area = _signed_area(p)
        if area <= _area_identity(p, tol):
            bad += 1
            first = first or (e, kind, nodes, area)
    if not bad:
        return []
    e, kind, nodes, area = first
    return [f"{bad} of {total} 2-D elements have zero or negative area from the deck's own NODE COORDS (first: element "
            f"{e} {kind} nodes {' '.join(map(str, nodes))}, signed area {area:.3g}): the node order of every element must "
            "run counter-clockwise -- for a structured grid with NX cells per row and node id = i + 1 + (NX + 1) * j the "
            "quad of cell (i, j) is (id, id + 1, id + NX + 2, id + NX + 1). 4C reports this only as a zero or negative "
            "determinant or a floating point exception in the element evaluation"]


# The parent cells 4C's scatra boundary element takes: the cases of its switch over the parent's shape
# (src/scatra_ele/4C_scatra_ele_boundary_calc.cpp:122-160); its default branch stops on every other shape.
_SCATRA_BOUNDARY_PARENTS = ("HEX8", "HEX27", "TET4", "QUAD4", "TRI6", "TRI3", "NURBS9")

# THE DEGREE OF A CELL, by the number of its nodes: what keeps a deck's discretisation when its parent has to change
_CELL_DEGREE = {"TRI3": 1, "TRI6": 2, "QUAD4": 1, "QUAD8": 2, "QUAD9": 2, "TET4": 1, "TET10": 2, "HEX8": 1, "HEX20": 2,
                "HEX27": 2, "PYRAMID5": 1, "WEDGE6": 1, "WEDGE15": 2}


def _parents_of_the_decks_degree(off) -> str:
    """Which parents 4C's scatra boundary element takes have the degree of the deck's own cells `off` (said where those
    share one). Measured, development round 11: the list of parents said of a deck of QUAD9 cells held QUAD4 among others
    and none marked; three runs of one coupled type took QUAD4, and the prescribed element was gone."""
    deg = {_CELL_DEGREE.get(c) for c in off}
    if len(deg) != 1 or None in deg:
        return ""
    d = deg.pop()
    fit = [q for q in _SCATRA_BOUNDARY_PARENTS if _CELL_DEGREE.get(q) == d]
    if not fit:
        return ""
    return (f". Of this deck's own degree {d} it takes {' and '.join(fit)}; a parent of another degree is another "
            "discretisation" + (". A plane side of QUAD9 cells is a one-layer HEX27 slab" if "QUAD9" in off else ""))



def _quad9_node_order(text: str) -> list[str]:
    """QUAD9 rows whose nodes 5-9 are not in 4C's order: after the four corners, the midpoints of the edges 1-2, 2-3,
    3-4, 4-1, then the centre (4C's eleNodeNumbering_quad9_nodes_reference, the order box_mesh writes). Each of nodes
    5-9 must lie nearest, of those five points of its own corners, to the one its place names; no tolerance enters. On
    a straight-sided cell each node lies at its own point. A curved edge's mid node lies nearest its own edge only
    while it is displaced toward the centre by less than a quarter of the cell across that edge: a mid-edge node
    displaced further is named, though the cell may be valid (measured on the unit square with 4C's quad9 shape
    functions: displaced by 0.26 to 0.32 the cell is valid, its smallest det J +0.055 to +0.010, and named; it turns
    invalid near 0.34; no box mesh writes such a cell). 4C reports another order only as a zero or negative
    determinant in the element evaluation (measured on a recorded run: two edge midpoints swapped, 'determinant of 2x2
    matrix is zero')."""
    xy = {}
    for n, x, y in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+\S+"', text):
        try:
            xy[int(n)] = (float(x), float(y))
        except ValueError:
            continue
    rows = re.findall(r'"\s*(\d+)\s+\w+\s+QUAD9\s+((?:\d+\s+){9})', text)
    bad, first = 0, None
    names = ("the midpoint of edge 1-2", "the midpoint of edge 2-3", "the midpoint of edge 3-4",
             "the midpoint of edge 4-1", "the centre")
    for e, ids in rows:
        n = [int(i) for i in ids.split()][:9]
        if any(i not in xy for i in n):
            continue
        c = [xy[i] for i in n[:4]]
        ref = [((c[a][0] + c[b][0]) / 2, (c[a][1] + c[b][1]) / 2) for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
        ref.append((sum(p[0] for p in c) / 4, sum(p[1] for p in c) / 4))
        off = []
        for k in range(5):
            p = xy[n[4 + k]]
            d = [(p[0] - r[0]) ** 2 + (p[1] - r[1]) ** 2 for r in ref]
            if d.index(min(d)) != k:
                off.append((k, d.index(min(d))))
        if off:
            bad += 1
            first = first or (e, n, off)
    if not bad:
        return []
    e, n, off = first
    k, near = off[0]
    return [f"{bad} of {len(rows)} QUAD9 rows list their nodes 5-9 out of 4C's order (first: element {e}, node {k + 5} "
            f"of its row, id {n[4 + k]}, lies at {names[near]} of its corners, where its place is {names[k]}): a QUAD9 "
            "row is its four corners counter-clockwise, then the midpoints of the edges 1-2, 2-3, 3-4, 4-1, then the "
            "centre (box_mesh writes this order). 4C reports another order only as a zero or negative determinant in "
            "the element evaluation. (A curved edge whose mid node is displaced toward the centre by more than a "
            "quarter of the cell is named too, though the cell may be valid.)"]


# THE PROBLEM'S DIMENSION AGAINST THE DECK'S CELLS. PROBLEM SIZE's DIM defaults to 3 (a deck with no DIM, or with no
# PROBLEM SIZE, is read as three-dimensional). Measured on this install, each case one 2x2 deck run with no DIM, with
# DIM 3 and with DIM 2 and nothing else changed: at DIM 3, TRANSP QUAD9 and TRI6 stop 4C with '<CELL> transport element
# not implemented as part of 3-dimensional problem. Just do it' (4C_scatra_ele_factory.cpp takes QUAD4 and TRI3 at DIM 2
# or 3, QUAD9, TRI6 and NURBS9 at DIM 2 alone); TRANSP QUAD4 and TRI3, and THERMO QUAD4, QUAD9 and TRI3, run
# to the field they give at DIM 2 (and a SCATRA FLUX CALC LINE condition to the same boundary flux); WALL QUAD4, QUAD8,
# QUAD9, TRI3 and TRI6 run, the in-plane displacement as at DIM 2, and the displacement VTU then carries a third
# component that is NaN at every node. At DIM 2 each of them runs. The other way round, a node with a non-zero z at DIM
# 2 stops 4C's mesh reader with 'Node <n> has a non-zero coordinate <z> in direction 2 but discretization is 2D!' (its
# source: 4C_io_meshreader.cpp; measured on one-layer HEX8 and HEX27 slabs). Only the planar elements are judged: the
# 2-D cells of other elements (MEMBRANE, SHELL, LUBRICATION, a scatra manifold) are surfaces in three dimensions, and
# a deck whose nodes do not all share one z is no 2-D deck.
_PLANAR = {"TRANSP": ("QUAD4", "QUAD9", "TRI3", "TRI6"), "THERMO": ("QUAD4", "QUAD9", "TRI3"),   # the cells measured
           "WALL": ("QUAD4", "QUAD8", "QUAD9", "TRI3", "TRI6")}                               # to run at DIM 2
_STOPS_AT_DIM_3 = ("QUAD9", "TRI6")                    # TRANSP cells the scatra element factory takes in 2-D alone


def _dim_against_cells(text: str) -> list[str]:
    secs = _sections(text)
    dim_said = _param(secs, "PROBLEM SIZE", "DIM")
    try:
        dim = int(float(dim_said)) if dim_said is not None else 3
    except ValueError:
        return []
    cells = _cells(text, secs)
    coords = _node_coords(text)
    out = []
    if dim == 2:
        off = sorted((n, c[2]) for n, c in coords.items() if c[2] != 0.0)
        if off:
            out.append(f"PROBLEM SIZE states DIM 2, and {len(off)} node(s) of NODE COORDS have a non-zero z (first: NODE "
                       f"{off[0][0]}, z = {off[0][1]:g}): 4C's mesh reader stops with 'Node {off[0][0] - 1} has a "
                       f"non-zero coordinate {off[0][1]:g} in direction 2 but discretization is 2D!' (it counts nodes "
                       f"from 0; measured). A slab or any mesh of HEX or TET cells is DIM 3; DIM 2 is a mesh in the "
                       f"plane z = 0.")
        return out
    flat = [(k, c) for k, c in cells if k in _PLANAR]
    if dim != 3 or not flat or any(c not in _PLANAR.get(k, ()) for k, c in cells):
        return out                                      # another element or cell than the measured ones: not judged
    if coords and len({c[2] for c in coords.values()}) > 1:
        return out                                      # nodes off one plane: no 2-D deck
    stops = sorted({c for k, c in flat if k == "TRANSP" and c in _STOPS_AT_DIM_3})
    said = []
    if stops:
        said.append(f"a TRANSP {stops[0]} cell stops 4C with '{stops[0]} transport element not implemented as part "
                    f"of 3-dimensional problem'")
    if any(k == "WALL" for k, _c in flat):
        said.append("a WALL deck runs, and its displacement VTU carries a third component that is NaN at every node")
    if not stops and any(k != "WALL" for k, _c in flat):
        said.append("TRANSP QUAD4 and TRI3 cells and THERMO cells run to the field they give at DIM 2, while a "
                    "TRANSP QUAD9 or TRI6 cell stops 4C")
    shown = ", ".join(f"{k} {c}" for k, c in sorted(set(flat)))
    told = ("PROBLEM SIZE states DIM 3" if dim_said is not None else "PROBLEM SIZE states no DIM" if "PROBLEM SIZE" in
            secs else "the deck has no PROBLEM SIZE section")
    out.append(f"{told}, so 4C reads this deck as three-dimensional, and its cells are two-dimensional ({shown}): "
               f"write DIM: 2 under PROBLEM SIZE. Measured on this binary at DIM 3: " + "; ".join(said)
               + ". At DIM 2 these cells run.")
    return out


# A FIELD'S ELEMENTS AND ITS LOAD FAMILY. Measured on this install, each a deck that runs, one change away:
#   THERMO element rows under TRANSPORT ELEMENTS (the section that builds the scalar transport field): 4C reads the deck
#   and stops in the solve, on a 2-D deck with "The parameter "action" ... The expected validator type is
#   "...<FourC::Thermo::Action>" but the contained validator type is "...<FourC::ScaTra::BoundaryAction>"!" (Aborted)
#   and, with CALCFLUX_BOUNDARY, "Shape line2 (2 nodes) not supported" (4C_thermo_ele_boundary_impl.cpp); a HEX27
#   slab deck of a recorded run stopped with the same validator message, ScaTra::Action in its place.
#   A domain source in DESIGN SURF (2-D) or VOL (a slab) THERMO NEUMANN CONDITIONS: a Scalar_Transport field and a
#   Thermo field read no such family, and 4C finishes normally with the field of no source; the Scalar_Transport field
#   reads DESIGN SURF/VOL TRANSPORT NEUMANN and DESIGN SURF/VOL NEUMANN CONDITIONS, the Thermo field DESIGN SURF/VOL
#   NEUMANN CONDITIONS alone (the thermo field of Thermo_Structure_Interaction reads the THERMO family).
def _thermo_in_the_wrong_field(text: str) -> list[str]:
    secs = _sections(text)
    out = []
    body = secs.get("TRANSPORT ELEMENTS", ("", ""))[1]
    rows = re.findall(r'"\s*(\d+)\s+THERMO\s+([A-Z]+\d+)\s', body)
    if rows:
        out.append(f"TRANSPORT ELEMENTS holds {len(rows)} THERMO element row(s) (first: element {rows[0][0]} THERMO "
                   f"{rows[0][1]}): that section builds the scalar transport field, whose element is TRANSP (`<id> TRANSP "
                   f"<CELL> <node ids> MAT <m> TYPE Std`). 4C reads the deck and stops in the solve with a message that "
                   f"names no section (measured: 'The expected validator type is ...<FourC::Thermo::Action>' with "
                   f"'...<FourC::ScaTra::BoundaryAction>' or '...<FourC::ScaTra::Action>', and on a 2-D deck with "
                   f"CALCFLUX_BOUNDARY 'Shape line2 (2 nodes) not supported')")
    pt = (_param(secs, "PROBLEM TYPE", "PROBLEMTYPE") or "").strip()
    reads = {"Scalar_Transport": r"DESIGN (SURF|VOL) (TRANSPORT )?NEUMANN CONDITIONS",
             "Thermo": r"DESIGN (SURF|VOL) NEUMANN CONDITIONS"}.get(pt)
    thermo = [h for h in secs if re.fullmatch(r"DESIGN (SURF|VOL) THERMO NEUMANN CONDITIONS", h)]
    if reads and thermo and not any(re.fullmatch(reads, h) for h in secs):
        took = ("DESIGN SURF/VOL TRANSPORT NEUMANN or DESIGN SURF/VOL NEUMANN CONDITIONS" if pt == "Scalar_Transport"
                else "DESIGN SURF/VOL NEUMANN CONDITIONS")
        out.append(f"the source of this {pt} deck sits only in {', '.join(thermo)}, a family its field never reads: "
                   f"measured, 4C finishes normally with the field of no source. A {pt} field takes its domain source "
                   f"from {took} (the THERMO family is the thermo field's of a Thermo_Structure_Interaction deck)")
    return out


# AN ELEMENT WHOSE MATERIAL ITS TYPE DOES NOT READ. ONE RULE: an element row whose MAT names a material its element type
# does not read is named, before any run. What each element type reads is 4C's own source (tools.fourc_material_reads,
# written by scripts/fourc_material_reads_scanner.py from the source tree of the binary's commit and checked against it
# by this rule's test): READS_AS, the element types whose element casts its material to one class when the element is
# read and calls through the cast with no check (Mat::So3Material for the solid, solid-scatra, wall, membrane, shell and
# ALE elements, Mat::Maxwell0dAcinus for RED_ACINUS); MATERIALS, the class 4C makes for each material and the classes it
# derives from. A row of a READS_AS type whose material's class is not of the class read is named; a material whose
# class the scanner does not read (a law, a material made by a factory of its own) is not judged.
# Measured on this install, each element type in a deck that read its elements with its own material: given MAT_scatra
# in its place, SOLID HEX8, SOLIDSCATRA HEX8, WALL QUAD4, WALLNURBS, WALLSCATRA, WALLQ4PORO, MEMBRANE4, MEMBRANESCATRA4,
# SHELL7P, SHELL7PSCATRA, ALE2, ALE3 and RED_ACINUS stopped 4C with SIGSEGV while their elements were read (SOLID and
# SOLIDSCATRA given MAT_Fourier too), and 4C printed no error line; the decks with their own materials ran to their end,
# but for SHELL7PSCATRA and MEMBRANESCATRA4, which read their elements and stopped later on a file the test deck names.
# THE MEND names the class the element reads, with the deck's own materials of that class, and an element type for the
# material only where both hold: the type reads it (READS_AS of a class the material is; ADMITS, the types an element's
# read admits, stopping with an error line on any other) and it was measured on this install to run with that material
# to "processor 0 finished normally" (_RAN_WITH). A type that admits a material when it is read need not run with it:
# TRANSP admits MAT_Fourier, and its Std element stopped with "Material type m_thermo_fourier is not supported!".
# Not judged (stated limits): an element whose read does not cast its material, the cast being in its evaluation
# (THERMO: given MAT_Struct_StVenantKirchhoff or MAT_scatra, measured, 4C stopped with SIGSEGV at its first evaluation,
# with no error line), and an element block read from a mesh file.
# _RAN_WITH, each pair measured on this install to "processor 0 finished normally": TRANSP with MAT_scatra in a one-cell
# Scalar_Transport cube and in a slab deck whose SOLIDSCATRA rows had crashed with that material; the others in 4C's own
# test decks (tests/input_files, their RESULT DESCRIPTION left out, w1q4_patch_eas with SOLVER 1 set to UMFPACK, its
# MueLu file being no part of this install): SOLID (patch_test_cube_linear_prescribed_disp_triaxial_no_override_dbc),
# WALL (w1q4_patch_eas), WALLNURBS (w1_w1nurbs), WALLSCATRA (ssi_2D_quad4), ALE2 (ale2d_springs_spatial), ALE3
# (ale3d_tet10_solid) and SHELL7P (shell7p_thin_nonlinear_pinched_hemisphere) with MAT_Struct_StVenantKirchhoff;
# MEMBRANE4 (membrane_cyl_line_force_new_struc) with MAT_Membrane_ElastHyper; WALLQ4PORO
# (poro_2D_quad4_const_material_nodal_orthotropic_permeability) with MAT_StructPoro; RED_ACINUS
# (red_airway_one_acinus_NeoHookean) with MAT_0D_MAXWELL_ACINUS_NEOHOOKEAN.
_RAN_WITH = {
    "MAT_0D_MAXWELL_ACINUS_NEOHOOKEAN": ("RED_ACINUS",),
    "MAT_Membrane_ElastHyper": ("MEMBRANE4",),
    "MAT_StructPoro": ("WALLQ4PORO",),
    "MAT_Struct_StVenantKirchhoff": ("ALE2", "ALE3", "SHELL7P", "SOLID", "WALL", "WALLNURBS", "WALLSCATRA"),
    "MAT_scatra": ("TRANSP",),
}


def _element_material_unread(text: str) -> list[str]:
    from tools.fourc_material_reads import ADMITS, MATERIALS, READS_AS   # noqa: PLC0415
    mats, _outside = _materials_of(text)
    named = {m: n for m, n, _p in mats}
    rows: dict = {}                                    # (section, type, MAT id) -> [element ids]
    for sec, (_inline, body) in _sections(text).items():
        if sec.endswith("ELEMENTS"):
            for eid, typ, mid in re.findall(r'"\s*(\d+)\s+([A-Z][A-Z0-9_]*)\s+[A-Z]+\d*\s[^"\n]*?\bMAT\s+(\d+)\b', body):
                rows.setdefault((sec, typ, mid), []).append(eid)
    out = []
    for (sec, typ, mid), ids in rows.items():
        name = named.get(mid)
        if typ not in READS_AS or name not in MATERIALS:
            continue
        reads, where = READS_AS[typ]
        mtype, mcls, mis = MATERIALS[name]
        if reads in mis:
            continue
        readers = sorted(t for t in _RAN_WITH.get(name, ()) if READS_AS.get(t, ("",))[0] in mis
                         or mtype in ADMITS.get(t, ((),))[0])
        own = [f"MAT {m}, {n}" for m, n in named.items() if n in MATERIALS and reads in MATERIALS[n][2]]
        out.append(f"{sec}: {len(ids)} {typ} element(s) (first: element {ids[0]}) take MAT {mid}, {name}, a {mcls}. "
                   f"4C's {typ} element reads its material as a {reads}, with no check of the cast (4C's source: "
                   f"{where}), and a {mcls} is not one: measured on this install, such an element stops 4C with "
                   f"SIGSEGV while it is read, and 4C prints no error line. The mend: "
                   + (f"an element type that ran with {name} to its end on this install ({', '.join(readers)}), or "
                      if readers else "")
                   + f"a material that {typ} reads, a {reads}" + (f" ({'; '.join(own)} of this deck)" if own else ""))
    return out


def _double_star_in_functions(text: str) -> list[str]:
    """`**` inside a 4C function expression: the parser has no such operator (measured: `-12*x**3*y/5`
    rejected from 4C_utils_symbolic_expression.cpp with 'Token expected'); the task texts write their
    source terms in Python notation, so a copied expression carries it. Every occurrence, not the first."""
    out = []
    for m in re.finditer(r'(SYMBOLIC_FUNCTION_OF_SPACE_TIME|SYMBOLIC_FUNCTION_OF_TIME|VARFUNCTION|COMPONENT\s+\d+\s+SYMBOLIC_FUNCTION_OF_SPACE_TIME)[^\n]*?["\']([^"\'\n]*\*\*[^"\'\n]*)["\']', text):
        expr = m.group(2)
        out.append(f"function expression '{expr[:70]}' uses `**`: 4C's expression parser has no `**` (it stops with "
                   f"'Token expected'); write `^` for every power in the expression, not only the first")
    return out


def _dirichlet_reading(text: str) -> dict | None:
    """WHAT THE DIRICHLET ENTRIES OF A DECK PIN, ONE READER FOR EVERY FINDING ON THEM (_dirichlet_pins_every_node,
    _dirichlet_on_a_slab_face), read as 4C applies them (4C_fem_discretization_utils_dbc.cpp, read_dirichlet_condition):
    per condition type the entries of VOL, then SURF, LINE and POINT; an ONOFF 1 pins the dof, and an ONOFF 0 of a
    lower-dimensional entry frees a dof a higher one pinned. The entries are read as a YAML reader reads them, a list
    `[1, 1, 0]` or one flag per line. Before, a list written one flag per line counted as pinned, so a slab with
    ONOFF [0, 0, 1] alone on its volume, written so, was named; and an entry's 1 counted where a later entry freed the
    dof (measured on this install: a SURF entry [1, 1, 1] on all 182 nodes of a slab under POINT entries [0, 0, 1] on
    its inner nodes solved, 'Structure-F-Norm = 5.744e-02' at its first status test, and was named). A plain DIRICH
    family holds the temperature in a deck whose PROBLEMTYPE is Thermo.

    None for a deck of fewer than 4 nodes; else {"nodes": its node ids, "ptype": its PROBLEMTYPE, and per field
    (field, 4C's field): "pinned" {dof: the nodes it is pinned on}, "listed" the dofs its entries list, "via" the entries
    that pin a dof the findings judge ("<entity word> <E> (<n> nodes)"), "holder" {(node, dof): (section, entity word,
    E), the entry whose ONOFF 1 pinned it last}}."""
    nodes = {int(a) for a in re.findall(r'"NODE\s+(\d+)\s+COORD\b', text)}
    # SETTING (a guard; decides only whether a finding is judged): a deck of fewer than 4 nodes is not judged
    if len(nodes) < 4:
        return None
    topo: dict = {}
    for n, kind, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
        topo.setdefault((kind, int(e)), set()).add(int(n))
    kmap = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}
    applied = {"VOL": 0, "SURF": 1, "LINE": 2, "POINT": 3}           # 4C's order of application
    ptype = re.search(r'^\s*PROBLEMTYPE:\s*"?(\w+)', text, re.M)
    ptype = ptype.group(1) if ptype else ""
    thermo_deck = ptype == "Thermo"

    def entries(name: str, inline: str, body: str) -> list:
        """[(E, its ONOFF flags)] of one condition section, in the deck's order (_entries_as_read)."""
        return [(int(_entry_id(it)), _items(it, "ONOFF")) for it in _entries_as_read(name, inline, body)
                if _entry_id(it) and isinstance(it.get("ONOFF"), tuple)]

    pinned: dict = {}                   # (field, 4C's field) -> {dof: the nodes it is pinned on}
    listed: dict = {}                   # (field, 4C's field) -> the dofs its entries list
    via: dict = {}
    holder: dict = {}                   # (field, 4C's field) -> {(node, dof): (section, entity word, E)}
    types: dict = {}                    # condition type -> [(4C's order, entity word, E, flags, nodes, section)], in the deck's order
    field_of: dict = {}
    for name, (inline, body) in _sections(text).items():
        kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", name)
        if "DIRICH" not in name or not name.endswith("CONDITIONS") or not kw:
            continue
        ctype = re.sub(r"\b(POINT|LINE|SURF|VOL)\s+", "", name)
        field_of[ctype] = (("temperature", "scatra") if "Scalar_Transport" in text or "TRANSPORT" in name else
                           ("temperature", "thermo") if "THERMO" in name or thermo_deck else ("displacement", "structure"))
        for e, flags in entries(name, inline, body):
            ns = topo.get((kmap[kw.group(1)], e), set())
            if ns:
                types.setdefault(ctype, []).append((applied[kw.group(1)], kmap[kw.group(1)], e, flags, ns, name))
    for ctype, ents in types.items():
        key = field_of[ctype]
        judged = (0, 1) if key[0] == "displacement" else (0,)
        state: dict = {}                # (node, dof) -> [pinned, the order of the entry that decided it]
        held: dict = {}                 # (node, dof) -> the entry whose ONOFF 1 pinned it last
        for o, word, e, flags, ns, name in sorted(ents, key=lambda t: t[0]):   # a stable sort: the deck's order within one
            for j, fl in enumerate(flags):
                if fl not in ("0", "1"):
                    continue
                listed.setdefault(key, set()).add(j)
                for n in ns:
                    cur = state.setdefault((n, j), [False, -1])
                    if fl == "1":
                        cur[0], cur[1] = True, max(cur[1], o)
                        held[(n, j)] = (name, word, e)
                    elif o > cur[1]:
                        cur[0], cur[1] = False, o
            if any(j < len(flags) and flags[j] == "1" for j in judged):
                via.setdefault(key, []).append(f"{word} {e} ({len(ns)} nodes)")
        for (n, j), (on, _o) in state.items():
            if on:
                pinned.setdefault(key, {}).setdefault(j, set()).add(n)
                holder.setdefault(key, {})[(n, j)] = held[(n, j)]
    return {"nodes": nodes, "ptype": ptype, "pinned": pinned, "listed": listed, "via": via, "holder": holder}


def _dirichlet_pins_every_node(text: str, cfg: dict | None = None) -> list[str]:
    """Dirichlet conditions that pin a component of a field on EVERY node leave nothing to solve for it: the field is
    the prescribed data there (zero where the data is zero). Measured on a recorded run: a TSI deck whose 'outer' surface
    held 90 of 108 slab nodes and whose interface points held the other 18 -- both fields pinned everywhere, both
    volume loads gone, 85 shell calls spent on a '4C limitation'.

    WHAT IS PINNED is the one reader's (_dirichlet_reading), as 4C applies the entries.

    Judged per field and component, and only where a component is pinned on every node: the displacement in u_x and
    u_y (a u_z = 0 pin on the whole slab is plane strain, not a defect), a scalar field in its one dof. A plain DIRICH
    family holds the temperature in a deck whose PROBLEMTYPE is Thermo (measured on this install: such a deck with every
    node on one DLINE of DESIGN LINE DIRICH CONDITIONS printed 'Predictor thermo absolute res-norm 0').

    WHAT 4C PRINTS THEN, measured on this install with every dof of the field pinned on every node: the structure
    field's status test 'Structure-F-Norm = 0.000e+00' at 'Number of Iterations = 0' (a Structure deck and a TSI deck),
    the thermo field's 'Predictor thermo absolute res-norm 0' (a Thermo deck and a TSI deck), and a Scalar_Transport
    deck no residual at all.

    THE REMEDY IS THE DECK'S OWN. Measured on a recorded run: a one-layer HEX8 slab pinned all 220 nodes through one
    DSURFACE (its two faces z = const taken for boundary), was told that 'interior nodes carry no Dirichlet condition'
    and that the outer boundary is 'x = x0, y = y0, y = y1', took u_z = 0 off its inner nodes too and solved a slab
    that was no longer in plane strain; its problem held all four sides and had no interface. So the text names the
    components pinned everywhere, says that a slab keeps u_z on every node, and names the outer pieces only as the
    config.json beside the deck states them (`cfg`: the problem's box, its interface and its outer data, by the readers
    the served contracts use); where they cannot be read it names no piece."""
    r = _dirichlet_reading(text)
    if r is None:
        return []
    nodes, ptype, pinned, listed, via = r["nodes"], r["ptype"], r["pinned"], r["listed"], r["via"]

    def stated_pieces(fam: str):
        """(held pieces, natural pieces, the interface in config.json's words or '', the data's key, the problem's
        dimension) as the config.json beside the deck states them; None where it states no box with outer data that
        its readers read."""
        if not isinstance(cfg, dict) or any(cfg.get(k) is not None for k in ("regions", "boundary", "center", "radius")):
            return None
        try:
            from participant_lib.openpaso_interface import (box_pieces, interface_geometry,  # noqa: PLC0415
                                                            outer_data, problem_box)
            dim = 3 if cfg.get("z0") is not None and cfg.get("z1") is not None else 2
            box, _said = problem_box(cfg, dim)
            eq = str(cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
            data_key = "u_outer" if fam == "displacement" else ("T_outer" if eq == "thermoelastic" else "outer")
            if box is None or cfg.get(data_key) is None:
                return None
            gamma = interface_geometry(cfg, dim)
            pieces, on = box_pieces(box, gamma, cfg.get("print_digits"))
            data = outer_data(cfg[data_key], pieces, dim if fam == "displacement" else 1, ("x", "y", "z")[:dim],
                              key=data_key, interface=on)
        except Exception:                               # noqa: BLE001 -- a declaration its readers refuse names no piece
            return None
        iface = "" if gamma is None else f"config.json {gamma['source']}" + (f": {', '.join(on)}" if on else "")
        return [p for p in pieces if data[p] is not None], [p for p in pieces if data[p] is None], iface, data_key, dim

    xyz = [tuple(map(float, c)) for c in
           re.findall(r'"NODE\s+\d+\s+COORD\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)"', text)]
    # the slab route, as _bad_hex8_slabs reads it: the deck's z coordinates take two values at its coordinate identity
    two_z = bool(xyz) and len(_levels([c[2] for c in xyz], _identity(xyz, _declared_digits(cfg)))) == 2
    # 4C's own words, quoted for the problem types they were measured on (the docstring) and for no other
    printed = {"structure": "4C's status test prints 'Structure-F-Norm = 0.000e+00' at 'Number of Iterations = 0' and "
               if ptype in ("Structure", "Thermo_Structure_Interaction") else "",
               "thermo": "4C's predictor prints 'res-norm 0' and " if ptype in ("Thermo", "Thermo_Structure_Interaction")
               else "", "scatra": ""}
    out = []
    for key, by_dof in pinned.items():
        fam, fourc_field = key
        everywhere = [j for j in ((0, 1) if fam == "displacement" else (0,)) if by_dof.get(j, set()) >= nodes]
        if not everywhere:
            continue
        # aggregate the entities by kind (a slab has one DNODE per interface node and layer)
        by_kind: dict = {}
        for v in dict.fromkeys(via.get(key, [])):
            kind, rest = v.split(" ", 1)
            cnt = int(re.search(r"\((\d+) nodes\)", rest).group(1))
            k = by_kind.setdefault(kind, [0, 0]); k[0] += 1; k[1] += cnt
        through = ", ".join(f"{n} {kind} entit{'y' if n == 1 else 'ies'} ({c} nodes)" for kind, (n, c) in by_kind.items())
        comps = [("u_x", "u_y")[j] for j in everywhere] if fam == "displacement" else ["the temperature"]
        names = " and ".join(comps)
        if all(by_dof.get(j, set()) >= nodes for j in listed[key]):
            first = f"nothing is left to solve -- {printed[fourc_field]}the field is the prescribed data"
        else:
            first = (f"nothing is left to solve for {names}, which {'is' if len(comps) == 1 else 'are'} the prescribed "
                     f"data at every node")
        st = stated_pieces(fam)
        slab = two_z and not (st and st[4] == 3)
        where = "the boundary pieces the problem holds" if st is None else (
            f"the outer pieces the config.json beside the deck holds, {', '.join(st[0]) or 'none'} (its {st[3]}"
            + (f"; {', '.join(st[1])} natural" if st[1] else "") + ")")
        said = (f"DIRICHLET PINS EVERY NODE of the {fam} field ({len(nodes)} of {len(nodes)} nodes, through {through}): "
                f"{first}. The entries pin {names} on every node; these pins belong only on the nodes of {where}"
                f"{', on both layers' if slab else ''}: no other node carries a Dirichlet condition on "
                f"{' or '.join(comps)}")
        if st is None:
            said += "; an interface's points are the interface nodes alone"
        elif st[2]:
            said += f"; the interface points are the interface nodes alone ({st[2]})"
        if slab:
            said += (". The deck's nodes lie on two z values. The one-layer slab of a plane problem has no boundary on its "
                     "two faces z = const" + (" and keeps u_z = 0 on every node of both layers (ONOFF [0, 0, 1] on the "
                                              "whole volume: plane strain)" if fam == "displacement" else ""))
        out.append(said)
    return out


def _dirichlet_on_a_slab_face(text: str, cfg: dict | None = None) -> list[str]:
    """A DIRICHLET ENTRY ON A FACE z = const OF THE ONE-LAYER SLAB OF A PLANE PROBLEM. 4C solves a plane problem on a
    slab one HEX8 layer thick (the route _bad_hex8_slabs reads); the outer boundary of the plane problem is the slab's
    lateral faces x = const and y = const, its two faces z = const are no boundary of it, and the slab's nodes are held
    there in u_z alone (ONOFF [0, 0, 1] on the whole volume: plane strain). An entry that holds u_x or u_y on the inner
    nodes of a face z = const clamps the slab on that face: 4C solves it and finishes normally, and the field is the
    clamped slab's. Measured on this install, on a recorded run's level-1 deck whose one DSURFACE entry [1, 1, 1] held
    the 42 lateral nodes of the face z = 0 and all 132 nodes of the face z = h (90 of them inner): 4C finished normally,
    the field read at the problem's 15840 points departed from a right result's file by 0.776 (relative L2), and the same
    deck with that entry cut to the lateral nodes of both faces (84) gave that file to 7.2e-16; no finding named the
    deck before this one.

    Judged where the config.json beside the deck states a plane problem on a box (the readers' box, problem_box, with no
    z0 or z1, no regions and no disk) and its displacement data on the outer boundary (u_outer), the deck's nodes lie on
    two z values at its coordinate identity (_identity), and u_x or u_y is held, as 4C applies the entries (the one
    reader, _dirichlet_reading), on a node that lies off the deck's own lateral boundary (its least and greatest x and
    y). Not judged where u_x or u_y is held on every node: _dirichlet_pins_every_node names that deck and its faces."""
    if (not isinstance(cfg, dict) or cfg.get("u_outer") is None
            or any(cfg.get(k) is not None for k in ("z0", "z1", "regions", "boundary", "center", "radius"))):
        return []
    try:
        from participant_lib.openpaso_interface import problem_box  # noqa: PLC0415
        if problem_box(cfg, 2)[0] is None:
            return []
    except Exception:                                   # noqa: BLE001 -- a domain its readers refuse is not judged here
        return []
    r = _dirichlet_reading(text)
    if r is None:
        return []
    coords = {int(a): (float(x), float(y), float(z)) for a, x, y, z in
              re.findall(r'"NODE\s+(\d+)\s+COORD\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)"', text)}
    if not coords:
        return []
    tol = _identity(coords.values(), _declared_digits(cfg))
    if len(_levels([c[2] for c in coords.values()], tol)) != 2:
        return []
    xs, ys = [c[0] for c in coords.values()], [c[1] for c in coords.values()]
    x_lo, x_hi, y_lo, y_hi = min(xs), max(xs), min(ys), max(ys)
    inner = {n for n, (x, y, _z) in coords.items()
             if min(abs(x - x_lo), abs(x - x_hi), abs(y - y_lo), abs(y - y_hi)) > tol}
    out = []
    for key, by_dof in r["pinned"].items():
        if key[0] != "displacement" or any(by_dof.get(j, set()) >= r["nodes"] for j in (0, 1)):
            continue
        held = {j: by_dof.get(j, set()) & inner for j in (0, 1)}
        comps = [("u_x", "u_y")[j] for j in (0, 1) if held[j]]
        if not comps:
            continue
        by_entry: dict = {}             # (section, entity word, E) -> {dof: the inner nodes it holds in it}
        for (n, j), who in r["holder"].get(key, {}).items():
            if j in (0, 1) and n in held[j]:
                by_entry.setdefault(who, {}).setdefault(j, set()).add(n)
        size: dict = {}
        for _n, kind, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
            size[(kind, int(e))] = size.get((kind, int(e)), 0) + 1
        which = "; ".join(
            f"{word} {e} of {sec} holds {' and '.join(('u_x', 'u_y')[j] for j in sorted(js))} on "
            f"{len(set().union(*js.values()))} of its {size.get((word, e), 0)} nodes"
            for (sec, word, e), js in sorted(by_entry.items(), key=lambda t: (t[0][1], t[0][2])))
        out.append(f"DIRICHLET ON A FACE z = const OF A ONE-LAYER SLAB: {which}, nodes of a face z = const that lie "
                   f"off the slab's lateral boundary (x = {x_lo:g}, x = {x_hi:g}, y = {y_lo:g}, y = {y_hi:g}). The "
                   f"config.json beside the deck states a plane problem: its outer boundary is the slab's lateral "
                   f"faces, the two faces z = const are no boundary of it, and the slab's nodes are held there in u_z "
                   f"alone (ONOFF [0, 0, 1] on the whole volume: plane strain). Held in {' and '.join(comps)} there, "
                   f"the slab is clamped on that face: 4C solves it and finishes normally, and the field is not the "
                   f"plane problem's. u_x and u_y go on lateral nodes alone, of both layers, on the pieces of the "
                   f"boundary the problem holds")
    return out


_DBC_RANK = {"DVOL": 0, "DSURFACE": 1, "DLINE": 2, "DNODE": 3}


def _dirichlet_releases_a_pinned_dof(text: str) -> list[str]:
    """A lower-dimensional Dirichlet entry RESETS the toggles on its nodes. 4C applies the families in the order
    VOL, SURF, LINE, POINT and, for every dof an entry lists with ONOFF 0, sets the toggle to zero and drops the
    dof from the Dirichlet set -- whatever an earlier family had pinned there (4C_fem_discretization_utils_dbc.cpp,
    do_dirichlet_condition: "the dof at geometry of lower hierarchical order can reset the toggle value").
    Measured on a TSI slab: the volume pinned u_z (ONOFF [0, 0, 1]), the interface points carried the partner's
    (ux, uy) with ONOFF [1, 1, 0], and u_z came free on every interface node of both layers -- the slab left plane
    strain there (|u_z| of the same order as the in-plane displacement in 4C's own VTU; zero with ONOFF [1, 1, 1]), the
    reactions read as tractions were first order and the displacement of both coupled sides with them."""
    topo: dict = {}
    for n, kind, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
        topo.setdefault((kind, int(e)), set()).add(int(n))
    if not topo:
        return []
    kmap = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}
    entries: list = []                       # (family, rank, geometry word, E id, flags, nodes)
    for head, read in _condition_sections(text):          # the entries as a YAML reader reads them
        if "DIRICH" not in head:
            continue
        kw = re.search(r"\b(POINT|LINE|SURF|VOL)\b", head)
        fam = re.sub(r"\b(POINT|LINE|SURF|VOL)\s+", "", head)
        for entry in read:
            e = _entry_id(entry)
            if not e or not isinstance(entry.get("ONOFF"), tuple):
                continue
            ns = topo.get((kmap[kw.group(1)], int(e)), set())
            if ns:
                entries.append((fam, _DBC_RANK[kmap[kw.group(1)]], kw.group(1), int(e), _items(entry, "ONOFF"), ns))
    freed: dict = {}
    for fam, rank, geo, eid, flags, ns in entries:
        for j, fl in enumerate(flags):
            if fl != "0":
                continue
            by = [(g2, e2, n2 & ns) for f2, r2, g2, e2, fl2, n2 in entries
                  if f2 == fam and r2 < rank and j < len(fl2) and fl2[j] == "1" and (n2 & ns)]
            if not by:
                continue
            over = ", ".join(dict.fromkeys(f"{g2} E {e2}" for g2, e2, _n in by))
            acc = freed.setdefault((fam, geo, j + 1, over), [0, set(), []])
            acc[0] += 1
            for _g, _e, n in by:
                acc[1].update(n)
            acc[2].append(str(eid))
    out = []
    for (fam, geo, dof, over), (cnt, nodes, ids) in sorted(freed.items()):
        out.append(f"DIRICHLET TOGGLE RELEASED: {cnt} {geo} entr{'y' if cnt == 1 else 'ies'} of {fam} "
                   f"(E {', '.join(ids[:5])}{', ...' if cnt > 5 else ''}) list dof {dof} as ONOFF 0 on {len(nodes)} node(s) "
                   f"that {over} pins. 4C applies VOL, SURF, LINE, POINT in that order and an entry's 0 RESETS the toggle "
                   f"on its nodes, so dof {dof} is FREE there -- on a plane-strain slab that is u_z released where the entry "
                   f"sits, the slab leaves plane strain, and the reactions, tractions and displacement come out first "
                   f"order. Repeat the pin in the lower-dimensional entry: ONOFF 1 for that dof with VAL 0 "
                   f"(interface points: ONOFF [1, 1, 1], VAL [ux, uy, 0])")
    return out


def _two_conditions_on_one_entity(text: str) -> list[str]:
    """Two entries of one Dirichlet family that name the same design entity with different data.

    MEASURED: a TSI deck numbered its outer point entities 1.. and its interface point entities
    from 100, and at the finest level the outer ids reached 146 -- 45 of the 62 interface
    displacement entries also pinned outer nodes, or the outer zero landed on interface nodes.
    4C applies the entries of a family in order and the last one wins on the shared nodes; the
    coupling wandered for 149 iterations at that level alone while the two coarser levels, whose
    ids did not collide, converged in 14. The deck says which it is: one E id, two different
    VAL/ONOFF lines, in one family."""
    out = []
    for head, read in _condition_sections(text):          # the entries as a YAML reader reads them
        seen: dict = {}
        for entry in read:
            e = _entry_id(entry)
            if not e:
                continue
            data = (",".join(_items(entry, "ONOFF")), ",".join(_items(entry, "VAL")))
            prev = seen.setdefault(int(e), data)
            if prev != data:
                out.append(f"{head} names E {e} twice with different data (ONOFF/VAL {prev} and {data}): "
                           f"4C applies a family's entries in order and the LAST wins on the shared nodes, so one "
                           f"of the two conditions is silently lost there. Measured: outer and interface point ids "
                           f"that overlapped at the finest level only made that level's coupling wander for 149 "
                           f"iterations. Give every design entity ONE id range (outer ids never reaching the "
                           f"interface's) and check the finest level's counts, not the coarsest's")
                break
    return out


def _coupvariable_in_the_wrong_section(text: str) -> list[str]:
    """COUPVARIABLE outside TSI DYNAMIC/PARTITIONED is ignored by 4C, and the thermal strain is zero.

    MEASURED: a run put `COUPVARIABLE: "Temperature"` under THERMAL DYNAMIC and lost its first
    twenty minutes to a deck the grammar refused; the key and its section were served
    correctly. check_input names it from the binary's grammar; this names it at write time."""
    out = []
    section = ""
    for line in text.splitlines():
        m = re.match(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", line)
        if m:
            section = m.group(1).strip()
            continue
        if re.match(r"^\s+COUPVARIABLE\s*:", line) and section and section != "TSI DYNAMIC/PARTITIONED":
            out.append(f"COUPVARIABLE sits under `{section}`; 4C reads it only in `TSI DYNAMIC/PARTITIONED` "
                       f"(COUPVARIABLE: \"Temperature\"), anywhere else the grammar refuses the deck or the "
                       f"thermal strain stays zero. Move the key")
            break
    return out


def _flux_calc_off_the_held_nodes(text: str, digits=None) -> list[str]:
    """A SCATRA FLUX CALC line that shares (almost) no node with the deck's held nodes, its DESIGN POINT DIRICH nodes.

    MEASURED: a Dirichlet-side scalar deck carried the partner's temperatures as
    DESIGN POINT DIRICH entries on the interface nodes and named DLINE 2 -- the
    bottom edge -- in its SCATRA FLUX CALC LINE CONDITIONS; no interface line was
    defined at all. 4C computed the boundary flux on the bottom edge, the
    exported heat flux was 0 at every interface node at every level, and the
    coupled temperature converged cleanly to a function 13 % off. The deck says
    it: the flux line and the nodes that carry the imported values are disjoint.

    It reads the deck's topology only (the nodes of the flux line and of the DESIGN POINT DIRICH entries), no
    declaration, so its text names the held nodes and no interface (8 Nov 2026, batch 10J item 2)."""
    if "Scalar_Transport" not in text or "SCATRA FLUX CALC" not in text:
        return []
    topo: dict = {}
    for n, kind, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
        topo.setdefault((kind, int(e)), set()).add(int(n))
    ids: dict = {}                                       # the E ids of each condition section, as YAML reads them
    for head, read in _condition_sections(text):
        ids[head] = [int(e) for e in map(_entry_id, read) if e]
    fl_nodes = set()
    for e in ids.get("SCATRA FLUX CALC LINE CONDITIONS", []):
        fl_nodes |= topo.get(("DLINE", e), set())
    pd_nodes = set()
    for e in ids.get("DESIGN POINT DIRICH CONDITIONS", []):
        pd_nodes |= topo.get(("DNODE", e), set())
    # a corner node can be on the flux line and held (where another edge meets the held one), so the test is
    # the SHARE of the flux line's nodes that are held, not any overlap.
    # SETTING (decides this finding, never a verdict): judged when the deck carries 3 or more DESIGN POINT DIRICH
    # nodes, and it fires when fewer than half the flux line's nodes are among them. Chosen, not derived: the
    # measured defect shared none (docstring).
    if not fl_nodes or len(pd_nodes) < 3 or len(fl_nodes & pd_nodes) >= 0.5 * len(fl_nodes):
        return []
    coords = {int(n): (float(x), float(y)) for n, x, y in
              re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)', text)}
    tol = _identity(coords.values(), digits)
    def _where(ns):
        pts = [coords[n] for n in ns if n in coords]
        if len(pts) < 2:
            return ""
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        if max(xs) - min(xs) <= tol:
            return f" (x = {xs[0]:g})"
        if max(ys) - min(ys) <= tol:
            return f" (y = {ys[0]:g})"
        return ""
    return [f"SCATRA FLUX CALC LINE sits OFF the held nodes: of its {len(fl_nodes)} nodes{_where(fl_nodes)} only "
            f"{len(fl_nodes & pd_nodes)} are among the {len(pd_nodes)} held nodes (the DESIGN POINT DIRICH "
            f"nodes{_where(pd_nodes)}). 4C "
            f"computes the boundary flux on the line you name, so the flux it reports is that line's, not the "
            f"flux where the nodes are held. If that is where the flux is wanted, name the DLINE whose nodes are "
            f"the held nodes, and define it in DLINE-NODE TOPOLOGY"]


_BC_HEAD = re.compile(r"DESIGN (POINT|LINE) (?:TRANSPORT )?(DIRICH|NEUMANN) CONDITIONS")
_STRUCT_DBC_HEAD = re.compile(r"DESIGN (POINT|LINE|SURF|VOL) DIRICH CONDITIONS")   # a Structure deck's held dofs
_BOX_EDGES = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0), "top": (1, 1)}   # (fixed axis, low or high end)


def _box_side(text: str, cfg: dict | None = None, path=None) -> dict | None:
    """The 2-D box side a Scalar_Transport, Thermo or Structure deck states, or None when the deck is not one.

    The box is the deck's own: the extent of its NODE COORDS, which its 2-D elements must tile exactly (their
    areas add up to the box's; an L-shape or a hole does not). The interface is the edge the config declares
    ("interface", "interface_legs" or "iface", _declared_edge), and nothing else: without a declaration no edge is
    the interface. Judged for a coupling side: a config declaring the interface on an edge of the box, or a
    deck with a SCATRA FLUX CALC line and POINT DIRICH/NEUMANN entries (the route a side takes its imports by); and
    for any side, one code or several, whose problem states which edges of this box it holds (_problem_edges: the
    deck at `path`, its problem as the FEBio check reads it). DIRICH and TRANSPORT DIRICH both count: a
    Scalar_Transport run applies either (measured on this binary: a left edge held at 2.0 through each); a standalone
    Thermo run applies the plain DIRICH sections and ignores THERMO DIRICH (the deciding facts of 4C, fact 1).
    A STRUCTURE DECK (PROBLEMTYPE Structure) is read the same way, its 2-D elements (WALL) on the box or its
    hexahedra a slab over it (each a footprint extruded in z, one layer or several: the 2-D problem's edge is then the
    slab's face over it, every node at every z), the problem's two components each its own: a Dirichlet entry of any
    design entity (POINT, LINE, SURF, VOL) holds a component where its ONOFF switches that component on; the slab's
    own z component is not the problem's and is not judged. It is judged where the problem states which edges of this
    box it holds (the held edges, per component, below); the other facts (the interface held at one value, a flux
    line, POINT entries, separate stretches, a line inside the box) are the scalar route's and are not stated for it."""
    scalar = "Scalar_Transport" in text or bool(re.search(r'^\s*PROBLEMTYPE:\s*["\']?Thermo["\']?\s*$', text, re.M))
    if not scalar and not re.search(r'^\s*PROBLEMTYPE:\s*["\']?Structure["\']?\s*$', text, re.M):
        return None
    ncomp = 1 if scalar else 2                     # the unknown's components: a temperature, or ux and uy
    xyz = {}
    for n, x, y, z in re.findall(r'"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+(\S+)"', text):
        try:
            xyz[int(n)] = (float(x), float(y), float(z))
        except ValueError:
            continue
    if len(xyz) < 4:
        return None
    xs, ys, zs = zip(*xyz.values())
    lo, hi = (min(xs), min(ys)), (max(xs), max(ys))
    span = max(hi[0] - lo[0], hi[1] - lo[1])
    # the deck's coordinate identity, of its box's extent (_identity, coord_tol): one z value, edges, tiling
    tol = coord_tol(_declared_digits(cfg), span, list(xyz.values()))
    # A SLAB: a Structure deck of hexahedra over the box, each its footprint extruded in z (one layer or several): the
    # 2-D problem's edge is the slab's face over it, every node at every z
    z0, z1 = min(zs), max(zs)
    slab = z1 - z0 > tol
    if min(hi[0] - lo[0], hi[1] - lo[1]) <= 0 or (slab and ncomp == 1):
        return None
    # the elements tile the box when their areas add up to its area within the sum of their area identities
    # (_area_identity) and the box's: its four bounds, each known to tol, move W x H by at most 2 tol (W + H); a slab's
    # hexahedra when their volumes (footprint area times height) add up to W x H x T, each volume known to its area's
    # identity times its height plus 2 tol times its area (the height's two ends), the box's to 2 tol (WH + WT + HT)
    W, H, T = hi[0] - lo[0], hi[1] - lo[1], z1 - z0
    areas, slack = [], 2.0 * tol * ((W + H) if not slab else (W * H + W * T + H * T))
    for kind, ids in re.findall(r'"\s*\d+\s+\w+\s+(QUAD4|QUAD8|QUAD9|TRI3|TRI6|HEX8|HEX20|HEX27)\s+((?:\d+\s+)+)',
                                text):
        if kind.startswith("HEX") != slab:
            return None                            # 2-D elements in a slab, or hexahedra on a flat box: not read
        cn = [int(i) for i in ids.split()][:8 if slab else 4 if kind.startswith("QUAD") else 3]
        if any(i not in xyz for i in cn) or len(cn) < (8 if slab else 3):
            return None
        p = [xyz[i] for i in cn]
        if not slab:
            areas.append(abs(_signed_area(p)))
            slack += _area_identity(p, tol)
            continue
        # an extruded hexahedron: its corners 4..7 over its corners 0..3, each four at one z
        if (any(abs(p[k][c] - p[k + 4][c]) > tol for k in range(4) for c in (0, 1))
                or max(abs(q[2] - p[0][2]) for q in p[:4]) > tol or max(abs(q[2] - p[4][2]) for q in p[4:]) > tol):
            return None
        a, dz, ai = abs(_signed_area(p[:4])), abs(p[4][2] - p[0][2]), _area_identity(p[:4], tol)
        areas.append(a * dz)
        slack += ai * dz + 2.0 * tol * (a + ai)
    box = W * H * (T if slab else 1.0)
    if not areas or abs(math.fsum(areas) - box) > slack:
        return None
    on = {}
    for e, (a, end) in _BOX_EDGES.items():
        v = (lo, hi)[end][a]
        on[e] = sorted((n for n, c in xyz.items() if abs(c[a] - v) <= tol), key=lambda n, a=a: (xyz[n][1 - a], xyz[n][2]))
        if len(on[e]) < 2:
            return None
    topo: dict = {}
    for n, kind, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
        topo.setdefault((kind, int(e)), set()).add(int(n))
    conds = []
    for head, read in _condition_sections(text):          # the entries as a YAML reader reads them
        if ncomp > 1:                              # a Structure deck: its Dirichlet entries, on any design entity
            m = _STRUCT_DBC_HEAD.fullmatch(head)
            if not m:
                continue
            geo, kind = m.group(1), "DIRICH"
        else:
            m = _BC_HEAD.fullmatch(head)
            if not m and head != "SCATRA FLUX CALC LINE CONDITIONS":
                continue
            geo, kind = (m.group(1), m.group(2)) if m else ("LINE", "FLUX")
        for entry in read:
            e = _entry_id(entry)
            sw = _items(entry, "ONOFF")
            if not e or (sw and "1" not in sw):
                continue                           # no id, or switched off: it holds and loads nothing
            val, fn = _items(entry, "VAL"), _items(entry, "FUNCT")
            conds.append({"geo": geo, "kind": kind, "e": int(e),
                          "val": val[0] if val else "",
                          "const": not fn or fn[0] in ("0", ""),
                          # the components it reaches: those its ONOFF switches on (a scalar's one)
                          "comps": {0} if ncomp == 1 else {c for c in range(ncomp) if c < len(sw) and sw[c] == "1"},
                          "nodes": topo.get(({"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[geo],
                                             int(e)), set())})
    mids = {e: set(ns[1:-1]) for e, ns in on.items()}
    points = set().union(*[c["nodes"] for c in conds if c["geo"] == "POINT"])
    flux = set().union(*[c["nodes"] for c in conds if c["kind"] == "FLUX"])
    # THE INTERFACE IS THE ONE config.json DECLARES, NEVER READ FROM THE DECK (decision 12.4; 8 Nov 2026, batch 10H
    # item 5): until then, where the config named none, the edge the SCATRA FLUX CALC line runs along, or the one edge
    # holding every POINT entry, was called the interface (measured on the 123 recorded box-side decks with the config
    # beside them: the POINT entries decided 0 and the flux line 1; on the same decks without their config, as the
    # write, run and check_input gates judge them, the flux line decided 114)
    iface, said = _declared_edge(cfg, lo, hi)
    held, held_said = _problem_edges(path, lo, hi, tol, ncomp)
    if not held and (ncomp > 1 or (not iface and not (flux and points))):
        return None
    return {"xyz": xyz, "lo": lo, "hi": hi, "on": on, "mids": mids, "conds": conds, "flux": flux,
            "iface": iface, "said": said, "held": (held or set()) - {iface}, "held_said": held_said, "ncomp": ncomp,
            "slab": slab}


def _declared_problem(path):
    """THE PROBLEM OF THE SIDE WHOSE FOLDER HOLDS THE DECK, read as the FEBio check reads a .feb deck's (its own copy of
    febio_deck_lint's reading, one code, each module its own code's file; test_the_two_deck_checks_hold_one_zero holds
    the two equal): the side's config.json's keys of the problem's format, read by the catalogue's one reader
    (core.catalogue_inputs read_config), provided they state the problem supplied at the session's start, or the side's
    problem files on disk, unchanged (declared_problem_why); WHERE THE DECK'S FOLDER HOLDS NO config.json, OR ONE THAT
    DOES NOT STATE THAT PROBLEM, the problem recorded at the session's start (core.problem_record) that is the folder's by
    the catalogue's rule (catalogue_inputs._supplied_of: the problem file beside the deck names it, else the folder's
    name, else the one supplied problem no side claims), read as recorded. (the catalogue Side, where its problem was
    read: "config.json" or "<problem file> as supplied at the session's start"), or (None, "") where its problem is not
    determined. Read by the box-side facts (_problem_edges): a deck written before its config.json exists is judged
    against the problem the session was supplied."""
    import json
    from core import catalogue_inputs as CI
    from core import problem_record as PR
    folder = Path(path).parent
    try:
        raw = json.loads((folder / "config.json").read_text() or "{}")
    except Exception:                                   # noqa: BLE001
        raw = {}
    side = CI.Side(name=folder.name, dir=folder)
    CI.read_config(side, raw if isinstance(raw, dict) else {})
    if not side.problem_why:
        return side, "config.json"
    _wd, rec = PR.session_of(folder)
    if not rec:
        return None, ""
    sup, _why = CI._supplied_of(rec, folder)
    if sup is None or not isinstance(sup.content, dict):
        return None, ""
    side = CI.Side(name=folder.name, dir=folder)
    CI.read_config(side, dict(sup.content))            # its keys as recorded; a problem file on disk changes nothing
    return side, f"{sup.name} as supplied at the session's start"


def _problem_edges(path, lo, hi, tol, ncomp=1) -> tuple:
    """(the edges of the deck's box the problem holds, {edge: how the problem states its datum}) for the deck at
    `path`, judged against the problem's stated boundary data: the problem read as the FEBio check reads it
    (_declared_problem: the config.json beside the deck where it states the problem supplied at the session's start,
    else the problem recorded at the session's start that is the folder's), its held boundary as the
    boundary check reads it (catalogue_inputs.held_boundary: the outer boundary of its declared domain less the pieces
    its data state natural; a piece whose data are not stated is not held here), where its declared domain is a box
    whose bounds are the deck's box at the deck's coordinate identity, less the interface the problem declares, which
    must then be one whole edge of that box (_declared_edge). The data are those of the deck's unknown, of `ncomp`
    components (catalogue_inputs.outer_key: outer or T_outer for one, u_outer for a vector; a held piece holds every
    component). (None, {}) where the deck has no path, or the problem, its box, its interface or its data are not
    determined: then no edge is held by a problem, and the edges are judged as before (an edge no condition reaches is
    natural)."""
    if path is None:
        return None, {}
    try:
        from core import catalogue_inputs as CI                 # noqa: PLC0415
        side, src = _declared_problem(path)
        if side is None:
            return None, {}
        box = CI._box_of(side, 2)
        if box is None or any(abs(box[a][e] - (lo, hi)[e][a]) > tol for a in (0, 1) for e in (0, 1)):
            return None, {}
        iface = ""
        if any(k in side.cfg for k in ("interface", "interface_legs", "iface")):
            iface, _said = _declared_edge(side.cfg, lo, hi)
            if not iface:
                return None, {}
        held, _natural, _unstated, _how, why, _notes, _on = CI.held_boundary(side, "u", ncomp, 2, [])
        if held is None or why:
            return None, {}
        key = CI.outer_key(side, "u", ncomp)
        val = side.cfg.get(key)
        out = {}
        for pc in held:
            v = val.get(pc["name"]) if isinstance(val, dict) else val
            out[str(pc["name"])] = f"{key} = {json.dumps(v) if not isinstance(v, str) else v} of {src}"
        return (set(out) & set(_BOX_EDGES)) - {iface}, out
    except Exception:                                   # noqa: BLE001  (a problem the readers cannot read)
        return None, {}


def _declared_edge(cfg: dict | None, lo, hi) -> tuple[str, str]:
    """(edge, how config.json declares it) of THE BOX EDGE THE SIDE'S config.json DECLARES AS ITS INTERFACE: its
    "interface", "interface_legs" or "iface", read as openPASO's checks read them (participant_lib.openpaso_interface.
    interface_geometry, the one reader the served contracts use), where it is one whole edge of the deck's box (lo, hi)
    at the coordinate identity of its declared print_digits (openpaso_interface.box_edge). ("", "") where config.json
    declares none (the n = 1 case, or a deck judged without its config), its declaration cannot be read, or it is no
    whole edge of the deck's box: then no edge is the interface, and the box-side facts about the interface are not
    stated."""
    if not isinstance(cfg, dict):
        return "", ""
    from participant_lib.openpaso_interface import box_edge, interface_geometry   # noqa: PLC0415
    try:
        geometry = interface_geometry(cfg, 2)
        if geometry is None:
            return "", ""
        axis, value = box_edge(geometry, ((lo[0], hi[0]), (lo[1], hi[1])), _declared_digits(cfg))
    except Exception:                                   # noqa: BLE001  (a declaration the reader cannot read)
        return "", ""
    edge = next(e for e, (a, end) in _BOX_EDGES.items() if a == axis and (lo, hi)[end][a] == value)
    if geometry["source"] == "iface":
        return edge, f"config iface = {str(cfg.get('iface')).strip().lower()}"
    return edge, f"config {geometry['source']}, the {edge} edge"


def _edge_at(side: dict, e: str) -> str:
    a, end = _BOX_EDGES[e]
    return f"{'xy'[a]} = {(side['lo'], side['hi'])[end][a]:g}"


def _stretches(side: dict, e: str, miss: set) -> str:
    """The runs of `miss` along edge e, in the deck's own coordinates ('y = 0.2 .. 0.4; y = 0.7')."""
    a = 1 - _BOX_EDGES[e][0]
    runs, cur = [], []
    for n in side["on"][e]:
        if n in miss:
            cur.append(n)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return "; ".join(f"{'xy'[a]} = {side['xyz'][r[0]][a]:g}" + (f" .. {side['xyz'][r[-1]][a]:g}" if len(r) > 1 else "")
                     for r in runs[:3]) + ("; ..." if len(runs) > 3 else "")


def _box_side_facts(text: str, cfg: dict | None = None, path=None) -> list[str]:
    """What the conditions of a 2-D box side reach, counted from the deck (see _box_side).

    MEASURED on two recorded coupled decks that finished normally and coupled on with no word for half an
    hour: one held its interface at the constant outer value (one DLINE on the interface and on the opposite
    edge, under one DESIGN LINE DIRICH and the flux-calc condition), and one left part of a held outer edge
    free (its DLINE stopped short of the edge's far end). The flux-calc rule above stays silent below three
    POINT DIRICH nodes, and nothing else looked. The facts, each stated only where the deck states enough: an
    edge the conditions reach in part (a free interface corner on a held edge among them); a line on separate
    stretches of the boundary, or with nodes inside the box (measured: outer lines built from consecutive node
    ids took a row for a column); an interface (or, with none stated, a flux-calc line) held at one constant;
    POINT entries that reach part of the interface.
    AN EDGE THE PROBLEM HOLDS (_box_side's "held": the problem's stated boundary data, read for the deck at `path`) is
    judged by the Dirichlet conditions that reach its nodes, both ends included, whether or not any of its interior
    nodes is held, on a Thermo deck and on a single-code side as on a coupling side: MEASURED on a recorded
    transient-heat run (Thermo, one code, its whole boundary held at zero by the problem), whose DLINE 1 named the top
    edge's ids wrongly, so that the condition reached the top edge at its two corners only: 4C finished normally, the
    five nodes between them were natural and nonzero, and no rule named the edge (an edge none of whose interior nodes
    is held was taken for natural; Thermo decks and sides without an interface were not judged at all)."""
    side = _box_side(text, cfg, path)
    if side is None:
        return []
    on, mids, conds, iface = side["on"], side["mids"], side["conds"], side["iface"]
    on_set = {e: set(ns) for e, ns in on.items()}
    bc = [c for c in conds if c["kind"] != "FLUX"]
    covered = set().union(*[c["nodes"] for c in bc])
    dirich = [c for c in bc if c["kind"] == "DIRICH"]
    held_by = set().union(*[c["nodes"] for c in dirich])
    out = []
    if side["ncomp"] > 1:                   # a Structure deck: each held edge, component by component
        for e in on:
            if e not in side["held"]:
                continue
            for k, name in enumerate("xy"[:side["ncomp"]]):
                at = [c for c in dirich if k in c["comps"]]
                held_k = set().union(*[c["nodes"] for c in at])
                miss = [n for n in on[e] if n not in held_k]
                if not miss:
                    continue
                by = [f"{c['geo']} DIRICH E {c['e']} on {len(c['nodes'] & on_set[e])}" for c in at
                      if c["nodes"] & on_set[e]]
                off = [f"{c['geo']} DIRICH E {c['e']}" for c in dirich if k not in c["comps"] and c["nodes"] & on_set[e]]
                out.append(f"BOX EDGE {e} ({_edge_at(side, e)}): the problem holds this edge ({side['held_said'][e]}), "
                           f"every component of its displacement, and Dirichlet conditions hold u{name} at "
                           f"{len(on[e]) - len(miss)} of its {len(on[e])} nodes"
                           + (" (the slab's nodes over it, at every z)" if side["slab"] else "")
                           + (f" ({', '.join(by[:4])}{', ...' if len(by) > 4 else ''})" if by else "")
                           + f"; the other {len(miss)} carr{'ies' if len(miss) == 1 else 'y'} none in u{name} "
                           f"({_stretches(side, e, set(miss))})"
                           + (f", where {', '.join(off[:4])}{', ...' if len(off) > 4 else ''} switch"
                              f"{'es' if len(off) == 1 else ''} u{name} off (ONOFF)" if off else "")
                           + f". 4C leaves a boundary dof without a condition natural (zero traction): those nodes "
                           f"take the u{name} the solve gives them, not the problem's data. A DLINE lists every node of "
                           f"its edge, both ends included, each by the NODE number of its row in NODE COORDS, and an "
                           f"entry's ONOFF switches on each component it holds")
        return out
    for e in on:
        if e in side["held"]:
            miss = [n for n in on[e] if n not in held_by]
            if not miss:
                continue
            by = [f"{c['geo']} DIRICH E {c['e']} on {len(c['nodes'] & on_set[e])}" for c in dirich
                  if c["nodes"] & on_set[e]]
            k = len(on[e]) - len(miss)
            out.append(f"BOX EDGE {e} ({_edge_at(side, e)}): the problem holds this edge ({side['held_said'][e]}), "
                       f"and Dirichlet conditions reach {k} of its {len(on[e])} nodes"
                       + (f" ({', '.join(by[:4])}{', ...' if len(by) > 4 else ''})" if by else "")
                       + f"; the other {len(miss)} carr{'ies' if len(miss) == 1 else 'y'} none "
                       f"({_stretches(side, e, set(miss))}). 4C leaves a boundary node without a condition natural "
                       f"(zero flux): those nodes take the values the solve gives them, not the problem's data. A "
                       f"DLINE lists every node of its edge, both ends included, each by the NODE number of its row in "
                       f"NODE COORDS")
            continue
        if e == iface or not covered & mids[e]:
            continue                        # the interface is counted below; an edge with no condition is natural
        miss = [n for n in on[e] if n not in covered]
        if not miss:
            continue
        by = [f"{c['geo']} {c['kind']} E {c['e']} on {len(c['nodes'] & on_set[e])}" for c in bc if c["nodes"] & on_set[e]]
        k = len(on[e]) - len(miss)
        out.append(f"BOX EDGE {e} ({_edge_at(side, e)}): DIRICH/NEUMANN conditions reach {k} of its {len(on[e])} "
                   f"nodes ({', '.join(by[:4])}{', ...' if len(by) > 4 else ''}) and the other {len(miss)} "
                   f"carr{'ies' if len(miss) == 1 else 'y'} none ({_stretches(side, e, set(miss))}). 4C leaves a "
                   f"boundary node without a condition natural (zero flux), so this edge is held or loaded on {k} "
                   f"nodes and natural on {len(miss)}. A DLINE "
                   f"lists every node of its edge, both ends included")
    # a line on separate stretches of the boundary: the segments of the boundary loop inside it, in runs
    loop = on["bottom"] + on["right"][1:] + on["top"][::-1][1:] + on["left"][::-1][1:-1]
    seg_edge = [next((e for e in on if loop[i] in on_set[e] and loop[(i + 1) % len(loop)] in on_set[e]), "")
                for i in range(len(loop))]
    named: dict = {}
    for c in conds:
        if c["geo"] == "LINE":
            named.setdefault(c["e"], []).append(c)
    boundary = set().union(*on_set.values())
    inside_only: list = []                  # (DLINE, its nodes inside the box, all its nodes, condition families)
    for d, cs in sorted(named.items()):
        ns = cs[0]["nodes"]
        inner = len([n for n in ns if n in side["xyz"] and n not in boundary])   # off every edge of the box
        inside = [loop[i] in ns and loop[(i + 1) % len(loop)] in ns for i in range(len(loop))]
        runs, cur = [], []
        if any(inside) and not all(inside):
            first = inside.index(False)
            for k in range(1, len(loop) + 1):
                i = (first + k) % len(loop)
                if inside[i]:
                    cur.append(i)
                elif cur:
                    runs.append(cur)
                    cur = []
            if cur:
                runs.append(cur)
        edges = [sorted({seg_edge[i] for i in r}, key=list(on).index) for r in runs]
        split = len(runs) >= 2 and (any(c["kind"] == "FLUX" for c in cs)
                                    or (iface and any(iface in es for es in edges) and any(set(es) - {iface} for es in edges)))
        names = ", ".join(dict.fromkeys("SCATRA FLUX CALC" if c["kind"] == "FLUX" else f"DESIGN {c['geo']} {c['kind']}"
                                        for c in cs))
        if not split:
            if inner:
                inside_only.append((d, inner, len(ns), names))
            continue                        # two held outer edges on one line: one value on both is allowed
        where = " and ".join(f"the {' and '.join(es)} edge{'s' if len(es) > 1 else ''} at "
                             f"{', '.join(_edge_at(side, e) for e in es)} ({len(r) + 1} nodes)" for es, r in zip(edges, runs))
        out.append(f"SEPARATE STRETCHES: DLINE {d} lies on {len(runs)} separate stretches of the box boundary, {where}"
                   + (f", and {inner} of its nodes lie inside the box, off every edge" if inner else "")
                   + f". Every condition filed on it ({names}, E {d}) acts on all of them"
                   + (f"; the interface is the {iface} edge" if iface else "")
                   + ". A line meant for one edge lists the nodes of that edge only")
    if inside_only:                         # one finding for them all: a numbering slip repeats per line
        # SETTING (a display cap): at most 8 DLINE ids are listed
        one = len(inside_only) == 1
        out.append(f"LINE INSIDE THE BOX: DLINE {', '.join(str(d) for d, *_ in inside_only[:8])}"
                   f"{', ...' if len(inside_only) > 8 else ''} {'has' if one else 'have'} "
                   f"{sum(i for _, i, _, _ in inside_only)} of {'its' if one else 'their'} "
                   f"{sum(n for _, _, n, _ in inside_only)} nodes inside the box, off every edge, and every condition "
                   f"filed on {'it' if one else 'them'} ({', '.join(dict.fromkeys(nm for *_, nm in inside_only))}) acts "
                   f"there" + (f"; the interface is the {iface} edge" if iface else "")
                   + ". A line meant for one edge lists the nodes of that edge only")
    # the interface -- or, with none stated, the flux-calc line -- held at one constant
    pdir = set().union(*[c["nodes"] for c in conds if c["geo"] == "POINT" and c["kind"] == "DIRICH"])
    if iface:
        target, label = mids[iface], f"the interface ({side['said']}, {_edge_at(side, iface)})"
    else:
        target = side["flux"] & set().union(*mids.values())
        label = ("the SCATRA FLUX CALC line DLINE "
                 + ", ".join(str(c["e"]) for c in conds if c["kind"] == "FLUX"))
    held_const = False
    for c in conds:
        held = (c["nodes"] & target) - pdir if c["geo"] == "LINE" and c["kind"] == "DIRICH" and c["const"] else set()
        if held:
            held_const = True
            out.append(f"HELD AT ONE VALUE: {label} is held at the one value VAL [{c['val']}] (FUNCT 0) by DESIGN "
                       f"LINE DIRICH E {c['e']} on {len(held)} of its {len(target)} nodes between the box corners, and "
                       f"no POINT DIRICH overrides them there: those nodes carry {c['val']} whatever the partner sends. "
                       f"A Dirichlet side holds each interior interface node at its own imported value (one DESIGN "
                       f"POINT DIRICH each); a Neumann side holds none of them and loads them")
            break
    # POINT entries that reach part of the interface
    if iface and not held_const:
        pts = [c for c in conds if c["geo"] == "POINT" and c["nodes"] & mids[iface]]
        reach = set().union(*[c["nodes"] for c in pts]) & mids[iface]
        if 0 < len(reach) < len(mids[iface]):
            miss = mids[iface] - reach
            what = "no condition" if not miss & covered else "no POINT entry"
            out.append(f"INTERFACE POINT VALUES: POINT {'/'.join(sorted({c['kind'] for c in pts}))} entries reach "
                       f"{len(reach)} of the {len(mids[iface])} nodes between the ends of the interface "
                       f"({side['said']}, {_edge_at(side, iface)}); the other {len(miss)} "
                       f"({_stretches(side, iface, miss)}) carry {what}. Each interior interface node takes the "
                       f"partner's datum through a POINT entry of its own")
    return out


def _yaml_parse_error(text: str) -> list[str]:
    """The deck as YAML: 4C's reader is a YAML parser, and a structural slip (an entry's keys indented
    unevenly, a bare token where a mapping was open) stops it with 'ERROR: parse error <line>:<col>'
    (measured on a recorded run: `NUMDOF: 3` at 109:13 under a DESIGN POINT DIRICH entry). PyYAML names
    the same place before any run; the offending line is quoted."""
    try:
        import yaml  # noqa: PLC0415
    except Exception:                                   # noqa: BLE001
        return []
    try:
        yaml.safe_load(text)
        return []
    except yaml.YAMLError as e:                         # noqa: BLE001
        mark = getattr(e, "problem_mark", None) or getattr(e, "context_mark", None)
        if mark is None:
            return [f"the deck is not valid YAML: {str(e).splitlines()[0][:120]}"]
        lines = text.splitlines()
        row = lines[mark.line] if 0 <= mark.line < len(lines) else ""
        prob = getattr(e, "problem", None) or str(e).splitlines()[0]
        # the explanation follows the kind of the quoted line: a condition entry's key, or a table row
        cue = row.strip()
        if re.match(r"(?:-\s+)?(?:E|NUMDOF|ONOFF|VAL|FUNCT|TAG)\s*:", cue):
            why = ("Inside a `- E: <id>` entry every further key (NUMDOF, ONOFF, VAL, FUNCT, TAG) is indented to the "
                   "same column as E")
        elif re.match(r"""["']""", cue) or re.match(r"(?:NODE\s+\d+|\d+\s+[A-Z]+\s+[A-Z]+\d*)\s", cue):
            why = ("A row of NODE COORDS, of an element section or of a *-NODE TOPOLOGY section is a list item, "
                   "written `  - \"<row>\"`")
        else:
            why = ""
        return [f"the deck is not valid YAML at line {mark.line + 1}, column {mark.column + 1}: {prob} -- the line reads "
                f"`{row.strip()[:80]}`; 4C's reader stops there with 'ERROR: parse error {mark.line + 1}:{mark.column + 1}'."
                + (f" {why}" if why else "")]


def _elements_with_unknown_nodes(text: str) -> list[str]:
    """Element rows naming node ids that NODE COORDS does not define (measured on a recorded run: 'Element 17
    cannot find node 27' -- 4C stops in its element reader; a lint sees it before the run)."""
    ids = {int(a) for a in re.findall(r'"NODE\s+(\d+)\s+COORD\b', text)}
    if not ids:
        return []
    bad = []
    for e, ids_txt in re.findall(r'"\s*(\d+)\s+\w+\s+(?:QUAD4|TRI3|HEX8|TET4|LINE2)\s+((?:\d+\s+)+)', text):
        missing = [int(i) for i in ids_txt.split() if int(i) not in ids]
        if missing:
            bad.append((e, missing))
    if not bad:
        return []
    e, missing = bad[0]
    return [f"{len(bad)} element row(s) name node ids that NODE COORDS does not define (first: element {e} -> node(s) "
            f"{' '.join(map(str, missing[:4]))}; {len(ids)} nodes are defined, ids {min(ids)}..{max(ids)}): 4C stops with 'Element "
            f"{e} cannot find node {missing[0]}'. Node ids in element rows are the NODE numbers of NODE COORDS, 1-based, and the "
            f"top layer of a slab is id + (number of 2-D nodes)"]


def _id_runs(ids: list) -> str:
    """Sorted ids as runs of consecutive numbers ('111..117', '5, 9..12'); at most six runs."""
    s = sorted(set(ids))
    runs, cur = [], [s[0]]
    for i in s[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            runs.append(cur)
            cur = [i]
    runs.append(cur)
    txt = [f"{r[0]}..{r[-1]}" if len(r) > 2 else ", ".join(map(str, r)) for r in runs[:6]]
    return ", ".join(txt) + (", ..." if len(runs) > 6 else "")


def _topology_with_unknown_nodes(text: str) -> list[str]:
    """Topology lines (DNODE-, DLINE-, DSURF-, DVOL-NODE TOPOLOGY) naming node ids that NODE COORDS does not define,
    per design entity, with the defined range (as _elements_with_unknown_nodes names element rows). MEASURED on this
    install: 4C runs such a deck to 'processor 0 finished normally', exit 0, with no warning line, and the entity lacks
    those nodes: a recorded deck's DLINE 1 listed seven ids beyond its 77 nodes where its top edge's ids belonged (the
    loop numbered a grid row by the other axis's count), and its Dirichlet condition held the top edge at the two
    corners alone, the five nodes between them natural and nonzero. A deck that reads a mesh from a file (a ... GEOMETRY
    section) defines nodes this lint does not read: not judged."""
    if re.search(r"^[A-Z][A-Z0-9 _/-]* GEOMETRY:\s*$", text, re.M):
        return []
    ids = {int(a) for a in re.findall(r'"(?:NODE|CP)\s+(\d+)\s+COORD\b', text)}
    if not ids:
        return []
    bad: dict = {}
    for n, word, e in re.findall(r'"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DVOL)\s+(\d+)"', text):
        if int(n) not in ids:
            bad.setdefault(f"{word} {int(e)}", []).append(int(n))
    if not bad:
        return []
    # SETTING (a display cap): at most four entities are listed
    per = "; ".join(f"{ent}: {_id_runs(v)}" for ent, v in list(bad.items())[:4]) + ("; ..." if len(bad) > 4 else "")
    total = sum(len(v) for v in bad.values())
    return [f"{total} topology line{'s name' if total > 1 else ' names'} node ids that NODE COORDS does not define ({per}; "
            f"NODE COORDS defines {len(ids)} nodes, ids {min(ids)}..{max(ids)}). 4C reads such a deck without a word "
            f"(exit 0, 'finished normally') and the entity lacks those nodes, so a condition filed on it misses the "
            f"nodes those lines were meant to name: a held edge whose ids are wrong is natural there. A topology line "
            f"names the NODE number of a row of NODE COORDS, 1-based"]


def _rows_as_read(text: str) -> tuple:
    """(the deck with each unquoted table row that a YAML reader reads as the one string it is written as quoted, the
    unquoted rows it reads as another value [(section, row)]): a row of NODE COORDS, of an element section or of a
    *-NODE TOPOLOGY section is one string to 4C whether or not it is quoted, so the rules of this lint, which read the
    quoted form, read it as 4C does (measured on this install: a QUAD4 deck with every table row unquoted finished
    normally, and a recorded deck's unquoted rows were parsed by 4C, which stopped later on its Jacobian; until then
    this lint said that unquoted rows stop the reader). A row the YAML reader reads as another value -- a ': ' inside it
    makes a mapping, a ' #' cuts it -- is returned: 4C stops on a mapping there (measured)."""
    try:
        import yaml  # noqa: PLC0415

        def one_string(row):
            try:
                return yaml.safe_load(row) == row
            except yaml.YAMLError:
                return False
    except ImportError:                                  # the indicators a plain YAML scalar cannot hold
        def one_string(row):
            return not re.search(r":\s|\s#|^[-?:,\[\]{}#&*!|>'\"%@`]", row)
    out, bad, head = [], [], None
    for line in text.splitlines(keepends=True):
        hm = re.match(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$", line)
        if hm:
            head = hm.group(1).strip()
        table = head is not None and (head.endswith(" ELEMENTS") or head == "NODE COORDS"
                                      or head.endswith("-NODE TOPOLOGY"))
        m = re.match(r"^(\s*-\s+)([^\"'\n][^\n]*?)(\s*)$", line) if table else None
        if m and re.match(r"(\d+\s+\w|NODE\s+\d+)", m.group(2)):
            if one_string(m.group(2)):
                line = f'{m.group(1)}"{m.group(2)}"' + ("\n" if line.endswith("\n") else "")
            else:
                bad.append((head, m.group(2).strip()))
        out.append(line)
    return "".join(out), bad


def _unquoted_table_rows(text: str) -> list[str]:
    """Rows of NODE COORDS, the element sections and the topology sections that a YAML reader does not read as the one
    string they are written as (_rows_as_read): 4C stops on such a row, measured on this install with a ': ' inside an
    element row ('Yaml node does not contain a string. This legacy function is only meant for strings.',
    4C_io_input_file.cpp, line 319). An unquoted row that reads as itself is one string to 4C, and is not named."""
    bad = _rows_as_read(text)[1]
    if not bad:
        return []
    head, row = bad[0]
    return [f"{len(bad)} table row(s) are not one YAML string (first, in {head}: `- {row[:60]}`): a YAML reader reads "
            f"the row as another value (a ': ' inside it makes a mapping, a ' #' cuts it), and 4C stops on such a row "
            f"with 'Yaml node does not contain a string'; quoted, `- \"{row[:40]}\"`, it is one string"]


def _bad_hex8_slabs(text: str, digits=None) -> list[str]:
    """A one-element-thick HEX8 slab whose element node order is not (bottom quad counter-clockwise, then
    the same four nodes on the top layer). Judged only when the deck's z coordinates take exactly two
    values at its coordinate identity (_identity; the slab route). Measured (te4c13, 2026-09-12): a worker
    numbered nodes layer-interleaved and wrote "1 2 11 10 100 101 110 109": 4C parsed it and stopped in the
    thermo element with 'ZERO OR NEGATIVE JACOBIAN DETERMINANT' -- a runtime message that names no node."""
    coords = {int(a): (float(x), float(y), float(z)) for a, x, y, z in
              re.findall(r'"NODE\s+(\d+)\s+COORD\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)"', text)}
    if not coords:
        return []
    tol = _identity(coords.values(), digits)
    zl = _levels([c[2] for c in coords.values()], tol)
    if len(zl) != 2:
        return []
    out = []
    bad = 0
    first = None
    for e, ids in re.findall(r'"\s*(\d+)\s+\w+\s+HEX8\s+((?:\d+\s+){8})', text):
        nn = [int(i) for i in ids.split()]
        if not all(i in coords for i in nn):
            continue
        p = [coords[i] for i in nn]
        bottom_z = {_level_of(q[2], zl) for q in p[:4]}
        top_z = {_level_of(q[2], zl) for q in p[4:]}
        same_xy = all(abs(p[i][0] - p[i + 4][0]) <= tol and abs(p[i][1] - p[i + 4][1]) <= tol for i in range(4))
        area, zero = _signed_area(p[:4]), _area_identity(p[:4], tol)
        ok = (len(bottom_z) == 1 and len(top_z) == 1 and bottom_z != top_z and same_xy
              and (area > zero if next(iter(top_z)) > next(iter(bottom_z)) else area < -zero))
        if not ok:
            bad += 1
            first = first or (e, nn, sorted(bottom_z | top_z), same_xy, area)
    if bad:
        e, nn, zz, same_xy, area = first
        why = ("its first four nodes do not lie on one layer" if len({_level_of(coords[i][2], zl) for i in nn[:4]}) != 1 else
               "nodes 5-8 are not the same (x, y) as nodes 1-4" if not same_xy else
               f"the bottom quad runs clockwise (signed area {area:.3g})")
        out.append(f"{bad} HEX8 element(s) of the slab are not a well-formed one-layer hex (first: element {e} nodes "
                   f"{' '.join(map(str, nn))}: {why}): the node order is the bottom quad counter-clockwise seen from +z, "
                   f"then the SAME four nodes on the top layer in the same order -- for node id = i + 1 + (NX + 1) * j "
                   f"and N2 2-D nodes, cell (i, j) is (id, id + 1, id + NX + 2, id + NX + 1, id + N2, id + 1 + N2, "
                   f"id + NX + 2 + N2, id + NX + 1 + N2); 4C parses any order and stops later with 'ZERO OR NEGATIVE "
                   f"JACOBIAN DETERMINANT' naming no node")
    return out


def _interior_lines(text: str, digits=None) -> list[str]:
    """A DLINE whose nodes all lie on one coordinate line strictly INSIDE the mesh, with a condition filed on it.

    Measured (deck step trial, 2026-09-12): a worker's 'x = 0' line landed on the nodes at x = 0.7 by an index
    slip; 4C finished normally, imposed T = 0 across the interior and the field was wrong by 87% -- nothing in
    the console says so. Only axis-aligned lines are judged, and only lines some LINE condition names. "One
    line" and "inside" are judged at the deck's coordinate identity (_identity)."""
    coords = {int(a): (float(x), float(y)) for a, x, y in
              re.findall(r'"NODE\s+(\d+)\s+COORD\s+([-\d.eE+]+)\s+([-\d.eE+]+)', text)}
    if len(coords) < 4:
        return []
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    ext = {0: (min(xs), max(xs)), 1: (min(ys), max(ys))}
    tol = _identity(coords.values(), digits)
    lines: dict[int, list] = {}
    for n, d in re.findall(r'"NODE\s+(\d+)\s+DLINE\s+(\d+)"', text):
        lines.setdefault(int(d), []).append(int(n))
    used: set[int] = set()
    for head, read in _condition_sections(text):          # the entries as a YAML reader reads them
        if re.search(r"\bLINE\b", head):
            used |= {int(e) for e in map(_entry_id, read) if e}
    out = []
    for d, nodes in sorted(lines.items()):
        pts = [coords[n] for n in nodes if n in coords]
        if len(pts) < 2 or d not in used:
            continue
        for ax, name in ((0, "x"), (1, "y")):
            vals = [p[ax] for p in pts]
            if max(vals) - min(vals) <= tol:
                v = vals[0]
                lo, hi = ext[ax]
                if v - lo > tol and hi - v > tol:
                    out.append(f"DLINE {d} ({len(pts)} nodes) lies on {name} = {v:g}, INSIDE the mesh ({name} spans "
                               f"{lo:g}..{hi:g}), and a condition is filed on it -- a boundary line placed on interior "
                               f"nodes (measured: 4C finishes normally and imposes the value across the interior)")
    return out


def _lines_without_an_element_edge(text: str) -> list[str]:
    """A DLINE whose nodes share no edge of any 2-D element is a zero-length boundary: a condition on
    it integrates to nothing, and 4C's flux table divides by its area and dies on a floating point
    exception (measured on a worker deck whose interface node ids did not match its element
    numbering). Only decks with 2-D element connectivity are judged."""
    quads = re.findall(r'"\s*\d+\s+\w+\s+(?:QUAD4|QUAD8|QUAD9|TRI3|TRI6)\s+((?:\d+\s+)+)', text)
    if not quads:
        return []
    edges = set()
    for q in quads:
        ids = [int(x) for x in q.split()]
        if len(ids) < 3:
            continue
        corners = ids[:4] if len(ids) >= 4 and len(ids) not in (6,) else ids[:3]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            edges.add((min(a, b), max(a, b)))
    if not edges:
        return []
    out = []
    lines: dict = {}
    for n, d in re.findall(r'"NODE\s+(\d+)\s+DLINE\s+(\d+)"', text):
        lines.setdefault(d, set()).add(int(n))
    for d, nodes in sorted(lines.items(), key=lambda p: int(p[0])):
        if len(nodes) < 2:
            out.append(f"DLINE {d} has {len(nodes)} node(s): a line condition needs the consecutive nodes of an edge")
            continue
        if not any((min(a, b), max(a, b)) in edges for a in nodes for b in nodes if a < b):
            out.append(f"DLINE {d} ({len(nodes)} nodes) shares no edge with any element: its node ids do not match "
                       "the element numbering, so a condition on it is a zero-length boundary (4C's flux table "
                       "then divides by zero)")
    return out


def field_scale_findings(deck_text: str, out_dir: Path) -> list[str]:
    """A finished 4C run whose field dwarfs every number the deck prescribes is a deck defect, not a
    solution. Measured on one run: the scatra run finished normally with T = 8.5e13 at every
    node while the deck's largest Dirichlet value was 0.8 and its source coefficient 2*pi^2; nothing in
    the console said so and the parent read it as a result. Reads the newest VTU next to the deck with
    meshio, compares each point field's peak with the largest prescribed VAL / FUNCT constant (no
    comparison when the deck prescribes no nonzero number: it then has no scale of its own), and names a
    ratio above 1e6. Names the fact only."""
    out: list[str] = []
    try:
        import meshio  # noqa: PLC0415
    except Exception:                                   # noqa: BLE001
        return out
    try:
        vtus = sorted(Path(out_dir).glob("*vtk-files/*.vtu"), key=lambda q: q.stat().st_mtime)
        if not vtus:
            return out
        # the VAL lists of the condition entries, as a YAML reader reads them (_entries_as_read)
        vals = [abs(float(x)) for _h, read in _condition_sections(deck_text) for e in read for it in _items(e, "VAL")
                for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", it)]
        funcs = [abs(float(x)) for x in re.findall(r'SYMBOLIC_FUNCTION_OF_SPACE_TIME:\s*"([^"]*)"', deck_text)
                 for x in re.findall(r"(?<![\w.])\d+\.?\d*(?:[eE][-+]?\d+)?", x)]
        scale = max(vals + funcs, default=0.0)          # the deck's own data scale, in its own units
        m = meshio.read(vtus[-1])
        for name, arr in m.point_data.items():
            import numpy as np  # noqa: PLC0415
            a = np.asarray(arr, float)
            if a.size == 0 or not np.isfinite(a).all():
                if a.size and not np.isfinite(a).all():
                    out.append(f"4C FIELD {name} in {vtus[-1].parent.name} carries non-finite values: the run finished, the result is not a solution")
                continue
            peak = float(np.abs(a).max())
            # SETTING (decides this finding, never a verdict): a peak more than 1e6 times the deck's largest
            # prescribed number is named. Chosen, not derived (the measured defects sat 1e13 above their data)
            if scale > 0.0 and peak > 1e6 * scale:
                out.append(f"4C FIELD SCALE: {name} peaks at {peak:.3g} in {vtus[-1].parent.name} while the largest number the deck prescribes "
                           f"(VAL entries, FUNCT constants) is {scale:.3g}: a field this far above its own data is a deck defect (a "
                           f"material parameter left at a default, a zero conductivity or stiffness, an unconstrained dof), not a solution")
    except Exception:                                   # noqa: BLE001
        return out
    return out


def config_beside(path) -> dict:
    """The config.json at `path`, or beside the deck at `path` (its folder's config.json), as a dict; {} where there is
    none or it cannot be read as a JSON object."""
    p = Path(path)
    p = p if p.name == "config.json" else p.parent / "config.json"
    try:
        cfg = json.loads(p.read_text() or "{}") if p.is_file() else {}
    except Exception:                                   # noqa: BLE001
        return {}
    return cfg if isinstance(cfg, dict) else {}


def side_dir_report(side: Path) -> dict:
    """What 4C left behind in a participant's directory: which runs finished (their VTU folders),
    4C's own error lines per console a 4C run wrote (is_fourc_console), and the named defects per 4C deck. Reads only
    the agent's own files; a stop the participant made in Python is read by participant_console, whatever its code."""
    from tools.participant_console import python_stop_lines, side_logs   # noqa: PLC0415
    side = Path(side)
    vtk_dirs = sorted(p for p in side.glob("*-vtk-files") if p.is_dir())
    finished = {}
    for d in vtk_dirs:
        kinds = sorted({re.sub(r"-\d+-\d+\.vtu$", "", q.name) for q in d.glob("*.vtu")})
        if kinds:
            finished[d.name[:-len("-vtk-files")]] = kinds
    monitors = sorted(p.name for p in side.glob("*_monitor_dbc.yaml"))
    errors, consoles = {}, {}
    for lg in side_logs(side):           # openPASO's own reference texts beside the participant are no console
        try:
            txt = lg.read_text(errors="ignore")
        except OSError:
            continue
        if not is_fourc_console(txt):    # a log no 4C run wrote holds no 4C stop
            continue
        said = fourc_error_lines(txt)
        if said:
            errors[lg.name] = said
        if not said and not python_stop_lines(txt) and "finished normally" not in txt:
            # a 4C console with neither an error block nor a signal: its last lines are the only verdict
            tail = [l.strip() for l in txt.splitlines() if l.strip() and not set(l.strip()) <= set("+-|=*")]
            consoles[lg.name] = " | ".join(tail[-3:])
    defects = {}
    # a file named *.4C.yaml is a 4C deck by its name; another .yaml only where it reads as one (looks_like_deck)
    decks = sorted(side.glob("*.4C.yaml")) or [p for p in sorted(side.glob("*.yaml"))
                                               if "monitor_dbc" not in p.name and _reads_as_deck(p)]
    # the binary the agent's own config names (or the environment's): its grammar judges the section names
    cfg = config_beside(side / "config.json")
    _bin = cfg.get("fourc_bin") or os.environ.get("FOURC_BIN")
    _ld = cfg.get("fourc_ld") or os.environ.get("FOURC_LD")
    if not _bin:                    # the agent's own script names no binary: the installed one judges
        _bin, _ld = binary_and_ld()
    g = grammar(_bin, _ld)
    valid, elements = g["sections"], g["elements"]
    for dk in decks:
        try:
            txt = dk.read_text(errors="ignore")
        except OSError:
            continue
        why = (lint_deck(txt, cfg, dk) + unknown_sections(txt, valid, elements)
               + material_defects(txt, g.get("materials", {})) + sized_list_defects(txt))
        if why:
            defects[dk.name] = why
    return {"finished": finished, "monitors": monitors, "errors": errors, "defects": defects,
            "consoles": consoles, "decks": [d.name for d in decks]}


def _reads_as_deck(p: Path) -> bool:
    """Whether the file at p reads as a 4C deck (looks_like_deck); False where it cannot be read."""
    try:
        return looks_like_deck(p.read_text(errors="ignore"))
    except OSError:
        return False


# ---------------------------------------------------------------------------------------------
# One judgement for every gate that reads a deck: check_input, the write hook, the run hook.
# ---------------------------------------------------------------------------------------------
_DECK_MARKERS = ("PROBLEM TYPE:", "PROBLEMTYPE:", "NODE COORDS", "STRUCTURE ELEMENTS", "TRANSPORT ELEMENTS",
                 "FLUID ELEMENTS", "THERMO ELEMENTS", "DNODE-NODE TOPOLOGY", "DLINE-NODE TOPOLOGY")


def looks_like_deck(text: str) -> bool:
    """A 4C YAML deck: at least two section heads and one of 4C's own section names."""
    if not text or not any(m in text for m in _DECK_MARKERS):
        return False
    # SETTING (decides whether a written or run file is linted as a deck, never a verdict): two section heads or
    # more beside a 4C section name. Chosen, not derived
    return len(re.findall(r"^[A-Z][A-Z0-9 _/.:-]*?:\s*$", text, re.M)) >= 2


def binary_and_ld() -> tuple[str | None, str | None]:
    """The installed 4C binary (FOURC_BINARY, else the backend's finder) and the library path its
    `-p` dump needs. (None, None) when there is no binary: then section names are not judged."""
    _bin = os.environ.get("FOURC_BINARY")
    if not (_bin and Path(_bin).is_file()):
        _bin = None
        try:
            from backends.fourc.backend import _find_fourc_binary   # noqa: PLC0415
            found = _find_fourc_binary()
            _bin = str(found) if found else None
        except Exception:                               # noqa: BLE001
            _bin = None
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if Path("/opt/4C-dependencies/lib").is_dir() and "4C-dependencies" not in ld:
        ld = "/opt/4C-dependencies/lib" + (":" + ld if ld else "")
    return _bin, (ld or None)


def deck_judgement(text: str, cfg: dict | None = None, path=None) -> list[str]:
    """Every defect the lint can name in ONE pass: the measured deck defects, the section names
    against the installed binary's own grammar (with the closest known names), the material
    parameters against its material specs, the lengths of the lists 4C takes from a count beside them
    (sized_list_defects). Names defects only; writes and completes nothing. `cfg`: the
    config.json beside the deck where the caller has it (config_beside), whose declared interface the box-side
    facts read (lint_deck); without it they state nothing about an interface. `path`: the deck's file where the caller
    has it, whose folder's problem states the held box edges (lint_deck)."""
    findings = lint_deck(text, cfg, path)
    _bin, ld = binary_and_ld()
    g = grammar(_bin, ld)
    if g["sections"]:
        findings += unknown_sections(text, g["sections"], g["elements"])
        findings += material_defects(text, g.get("materials", {}))
    else:
        findings.append("(section names not judged: no 4C binary found for `4C -p`)")
    findings += sized_list_defects(text)                 # the lengths 4C's source states, which `4C -p` does not print
    return findings


_RUN_RE = re.compile(r"(?:^|[\s;&|(`])(?P<bin>\S*/4C|4C)\s+(?:-{1,2}[\w=-]+\s+)*(?P<deck>[^\s;&|>]+\.(?:4C\.)?(?:yaml|yml|dat))(?=$|[\s;&|>)])",
                     re.M)


def run_command_deck(command: str, cwd: Path) -> Path | None:
    """The deck a shell command hands to the 4C binary (`.../4C deck.yaml out`, also behind mpirun,
    stdbuf or `cd side_A &&`), resolved on disk; None when the command does not run 4C."""
    m = _RUN_RE.search(command or "")
    if not m:
        return None
    deck = m.group("deck").strip("'\"")
    cand = Path(deck)
    if not cand.is_absolute():
        cand = Path(cwd) / deck
        cd = re.search(r"\bcd\s+([^\s;&|]+)\s*(?:&&|;)", command)
        if cd and not cand.is_file():
            cand = Path(cwd) / cd.group(1).strip("'\"") / deck
    if cand.is_file():
        return cand
    try:
        hits = sorted(Path(cwd).rglob(Path(deck).name))
    except OSError:
        hits = []
    return hits[0] if len(hits) == 1 else None
