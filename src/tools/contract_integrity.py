"""Does a participant script still carry the served contract it was written from?

The coupling tools run each side's own script. The served contract around the
holes -- the handshake, the flux recovery and the self-checks -- is openPASO's
part of that script; the holes and the EDIT THIS BLOCK region are the caller's.
This module reads a participant script against the contract text the server
serves for its code and answers, block by block, whether the served blocks are
still there, before anything runs.

Measured on recorded coupled runs: the runs that kept the served blocks were the
runs that coupled correctly, and the failed runs of one model had replaced the
served contract with code of their own in 13 of 18 cases, or had flipped a sign
or loosened a threshold inside a served check until it passed. A script whose
served blocks are gone is refused here with the block named and the one call
that restores the contract; the check does not judge the holes.

What counts as carried, and why it is not byte equality. Recorded scripts that
coupled correctly re-indented, re-wrapped or re-worded served lines, added lines
of their own between served lines, and one re-typed a whole contract keeping a
quarter to two thirds of each block's statements. So statements are compared, not
bytes -- comments, docstrings, imports and the wording of a stop message left out
-- and a served block counts as MISSING when fewer than a quarter of its statements
are left as served (KEEP below; on the recorded runs every script that coupled
correctly kept at least 26% of every block, and every hand-written side kept less
than 22% of at least one). Two changes are refused wherever they sit, because
they are the two that turned a failing served check into a passing one: numbers
in a comparison replaced by others (a loosened threshold), and signs flipped,
added or removed -- however many in the one statement (measured: a run negated both
components of a served traction line, and the gate that refuses one such sign let
the two pass).
"""
from __future__ import annotations

import difflib
import io
import os
import re
import tokenize
from pathlib import Path

# ── the served text's markers ────────────────────────────────────────────────
_RULE = re.compile(r"^\s*(#|//)\s*─{20,}\s*$")
_BANNER = re.compile(r"^\s*(#|//)\s*──\s*\S")
_DOOR_SOLVE = "SOLVE ─ openPASO DOES NOT SERVE THIS"
_ELIDED_HEAD = "IS YOURS AND IS NOT SERVED HERE"
_EDIT = "── EDIT THIS BLOCK"
_CC_HOLE = re.compile(r"//\s*── HOLE \d+ OF \d+")

_STOP_PY = re.compile(r"^(raise\b|sys \. exit \(|exit \(|os \. _exit \()")
_STOP_CC = re.compile(r"\b(fail|throw|std :: exit|exit|abort|AssertThrow)\s*\(|\bthrow\b")
_NUM = re.compile(r"^(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?[A-Za-z]*$")
_CMP = {"<", ">", "<=", ">=", "==", "!="}
# SETTING (decides a refusal, never a verdict): a served block with fewer than KEEP of its statements left as served
# is MISSING, and the coupling tools refuse the script with the block named and the one call that restores the
# contract (gate -> consolidated._contract_gate, nothing runs); contract_of also reads a file as the variant it carries
# KEEP or more of. Calibrated on recorded runs, not derived: every script that coupled correctly kept at least 26% of
# every block, every hand-written side less than 22% of at least one (module docstring).
KEEP = 0.25
_FS_START = getattr(tokenize, "FSTRING_START", None)
_FS_END = getattr(tokenize, "FSTRING_END", None)

# ── which kind of line each served line is ───────────────────────────────────


def _line_kinds(text: str, cc: bool) -> list:
    """'served', 'hole' (a hole's banner, where the caller's code goes) or 'free'
    (EDIT THIS BLOCK, the caller's numbers) for every line of a served text."""
    lines = text.splitlines()
    kinds = ["served"] * len(lines)
    i, n = 0, len(lines)

    def mark(a, b, kind):
        for k in range(a, min(b, n)):
            kinds[k] = kind

    while i < n:
        s = lines[i].strip()
        if not cc and _EDIT in s:
            j = i + 1
            while j < n and not _RULE.match(lines[j]):
                j += 1
            mark(i, j + 1, "free")
            i = j + 1
            continue
        if not cc and _DOOR_SOLVE in s:
            j = i + 1
            while j < n and _DOOR_SOLVE not in lines[j]:
                j += 1
            mark(i, j + 1, "hole")
            i = j + 1
            continue
        if _RULE.match(lines[i]) and i + 1 < n and _ELIDED_HEAD in lines[i + 1]:
            j = i + 2
            while j < n and not _RULE.match(lines[j]):
                j += 1
            mark(i, j + 1, "hole")
            i = j + 1
            continue
        if cc and _CC_HOLE.search(s):
            kinds[i] = "hole"
            if i + 1 < n and lines[i + 1].strip().startswith("//"):
                kinds[i + 1] = "hole"
                i += 2
                continue
        i += 1
    return kinds


# ── statements ───────────────────────────────────────────────────────────────


def _py_statements(text: str):
    """[(line index, depth, text, masked)] for every Python statement, comments,
    docstrings and imports left out; None when the text does not tokenize. `masked`
    replaces string literals by STR and a stop statement's argument by MSG."""
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    skip = (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE, tokenize.INDENT,
            tokenize.DEDENT, tokenize.ENDMARKER)
    out, cur, depth = [], [], 0

    def flush(cur, depth):
        sig = [t for t in cur if t.type not in skip]
        if not sig:
            return
        if all(t.type == tokenize.STRING or t.type in (_FS_START, _FS_END)
               or (getattr(tokenize, "FSTRING_MIDDLE", None) == t.type) for t in sig) \
                and sig[0].type in (tokenize.STRING, _FS_START):
            return                                     # a docstring, or a bare string
        if sig[0].type == tokenize.NAME and (sig[0].string == "import" or (
                sig[0].string == "from" and any(t.string == "import" for t in sig))):
            return
        parts, masked, in_fs = [], [], 0
        for t in sig:
            parts.append(t.string)
            if _FS_START is not None and t.type == _FS_START:
                in_fs += 1
                if in_fs == 1 and not (masked and masked[-1] == "STR"):
                    masked.append("STR")
                continue
            if _FS_END is not None and t.type == _FS_END:
                in_fs -= 1
                continue
            if in_fs:
                continue
            if t.type == tokenize.STRING:
                if not (masked and masked[-1] == "STR"):
                    masked.append("STR")
            else:
                masked.append(t.string)
        norm, m = " ".join(parts), " ".join(masked)
        if _STOP_PY.match(norm) and "(" in m:
            m = m[:m.index("(")] + "( MSG )"
        out.append((sig[0].start[0] - 1, depth, norm, m))

    for t in toks:
        if t.type == tokenize.INDENT:
            depth += 1
        elif t.type == tokenize.DEDENT:
            depth -= 1
        cur.append(t)
        if t.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            flush(cur, depth)
            cur = []
    flush(cur, depth)
    return out


_CC_TOKEN = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_]\w*'
                       r'|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?[A-Za-z]*|::|->|<<|>>|<=|>=|==|!='
                       r'|&&|\|\||\+\+|--|[-+*/%]=|\S')


def _cc_statements(text: str):
    """[(line index, 0, text, masked)] for every C++ statement (split at ';', '{' and
    '}'), comments and #include lines left out."""
    clean, in_block = [], False
    for raw in text.splitlines():
        res, i = "", 0
        while i < len(raw):
            if in_block:
                j = raw.find("*/", i)
                if j < 0:
                    i = len(raw)
                    break
                in_block, i = False, j + 2
                continue
            if raw.startswith("/*", i):
                in_block, i = True, i + 2
                continue
            if raw.startswith("//", i):
                break
            if raw[i] == '"':
                m = re.match(r'"(?:\\.|[^"\\])*"', raw[i:])
                if m:
                    res += m.group(0)
                    i += len(m.group(0))
                    continue
            res += raw[i]
            i += 1
        clean.append("" if res.strip().startswith("#include") else res)
    out, cur, start = [], [], None
    for li, s in enumerate(clean):
        for m in _CC_TOKEN.finditer(s):
            tok = m.group(0)
            if start is None:
                start = li
            cur.append(tok)
            if tok in (";", "{", "}"):
                masked, prev = [], None
                for t in cur:
                    if t.startswith('"'):
                        if prev != "STR":
                            masked.append("STR")
                        prev = "STR"
                    else:
                        masked.append(t)
                        prev = t
                m = " ".join(masked)
                stop = _STOP_CC.search(m)
                if stop:
                    m = m[:stop.end()] + " MSG ) ;"
                out.append((start, 0, " ".join(cur), m))
                cur, start = [], None
    if cur:
        out.append((start, 0, " ".join(cur), " ".join(cur)))
    return out


def statements(text: str, cc: bool = False):
    return _cc_statements(text) if cc else _py_statements(text)


# ── the served blocks ────────────────────────────────────────────────────────


_BLOCKS_CACHE: dict = {}


def served_blocks(text: str, cc: bool = False) -> list:
    """The served text's blocks, in order: {'name', 'line' (1-based, in the served
    text), 'raw' (that line), 'sts'}. A block starts at a banner line, or right after
    a hole or the EDIT THIS BLOCK region; holes and EDIT regions belong to no block."""
    ck = (hash(text), len(text), cc)
    if ck not in _BLOCKS_CACHE:
        if len(_BLOCKS_CACHE) > 64:
            _BLOCKS_CACHE.clear()
        _BLOCKS_CACHE[ck] = _served_blocks(text, cc)
    return _BLOCKS_CACHE[ck]


def _served_blocks(text: str, cc: bool) -> list:
    lines = text.splitlines()
    kinds = _line_kinds(text, cc)
    sts = statements(text, cc)
    if sts is None:
        return []
    at = {}
    for st in sts:
        at.setdefault(st[0], []).append(st)
    blocks, cur, holes = [], None, 0
    first_banner = next((ln.strip() for i, ln in enumerate(lines)
                         if kinds[i] == "served" and _BANNER.match(ln) and not _RULE.match(ln)), "")
    name = ("the served lines at the top of the file"
            + (f", before '{first_banner[:70]}'" if first_banner else ""))
    for i, raw in enumerate(lines):
        if kinds[i] != "served":
            if kinds[i] == "hole" and (i == 0 or kinds[i - 1] != "hole"):
                holes += 1
                name = f"the served lines right after hole {holes}"
            elif kinds[i] == "free" and (i == 0 or kinds[i - 1] != "free"):
                name = "the served lines right after EDIT THIS BLOCK"
            cur = None
            continue
        if _BANNER.match(raw) and not _RULE.match(raw):
            name = raw.strip()
            cur = None
            continue
        for st in at.get(i, []):
            if cur is None:
                cur = {"name": name, "line": i + 1, "raw": lines[i].strip(), "sts": []}
                blocks.append(cur)
            cur["sts"].append(st)
    return blocks


# ── one script against one served text ───────────────────────────────────────


# The names a served check's bound is built from (the declared solver tolerance and the bounds read from it, the
# floating-point zero -- REL_FLOOR in the Python contracts, ZERO_REL in dealii_side*.cc -- and the rounding bound of
# a sum, dealii_side*.cc): replacing one by anything else loosens the check.
_BOUND_NAMES = ("solver_tol", "ZERO_REL", "gam", "REL_FLOOR", "_chk_bound", "_step_bound")


def _bare(tokens: list) -> tuple:
    """A statement's tokens without its signs (+ and -) and with every number as one mark: what two statements share
    that differ in signs and numbers alone."""
    return tuple("#" if _NUM.match(t) else t for t in tokens if t not in ("+", "-"))


def _minus(tokens: list) -> list:
    """For each token that is no sign, whether an odd number of minus signs stands before it (a + changes nothing)."""
    out, odd = [], False
    for t in tokens:
        if t in ("+", "-"):
            odd ^= t == "-"
        else:
            out.append(odd)
            odd = False
    return out


def _value_changed(a: str, b: str) -> str:
    """'sign' when statement b is a with signs (+ / -) flipped, added or removed, 'threshold' when it is a with numbers
    replaced in a statement that compares, however many of them; '' otherwise."""
    x, y = a.split(" "), b.split(" ")
    p = 0
    while p < min(len(x), len(y)) and x[p] == y[p]:
        p += 1
    q = 0
    while q < min(len(x), len(y)) - p and x[-1 - q] == y[-1 - q]:
        q += 1
    dx, dy = x[p:len(x) - q], y[p:len(y) - q]
    # A DECLARED TOLERANCE READ REPLACED: the served check compares against the solver tolerance config.json
    # declares (solver_tol, read from config.json only); a statement in which that read became anything else (a
    # number, another name) no longer takes its value from config.json
    for name in _BOUND_NAMES:
        if any(name == t for t in dx) and not any(name == t for t in dy) and any(t in _CMP for t in x):
            return "threshold"
    if _bare(x) != _bare(y):
        return ""
    if _minus(x) != _minus(y):
        return "sign"
    numbers = [[t for t in v if _NUM.match(t)] for v in (x, y)]
    return "threshold" if numbers[0] != numbers[1] and any(t in _CMP for t in x) else ""


def judge_text(script: str, served: str, cc: bool = False) -> dict:
    """{'judged', 'ok', 'coverage', 'blocks', 'carried', 'finding'} for one script
    against the served text it was written from. `finding` is None or {'block',
    'line', 'why': 'missing' | 'threshold' | 'sign', 'served': ..., 'now': ...}.
    A script that does not tokenize is not judged: Python names that error itself."""
    blocks = served_blocks(served, cc)
    fs = statements(script, cc)
    if fs is None or not blocks:
        return {"judged": False, "ok": True, "coverage": 0.0, "blocks": len(blocks),
                "carried": 0, "finding": None}
    # aligned on the masked form: a reworded stop message is the same statement
    key = (lambda st: st[3]) if cc else (lambda st: (st[1], st[3]))
    sseq, owner = [], []
    for bi, b in enumerate(blocks):
        for st in b["sts"]:
            sseq.append(key(st))
            owner.append(bi)
    fseq = [key(st) for st in fs]
    sm = difflib.SequenceMatcher(None, sseq, fseq, autojunk=False)
    got_s, got_f = set(), set()
    for a, b, size in sm.get_matching_blocks():
        got_s.update(range(a, a + size))
        got_f.update(range(b, b + size))
    flat = [st for b in blocks for st in b["sts"]]
    # the two changes that turn a failing served check into a passing one
    changed = None
    free_f = [(j, len(t), _bare(t)) for j, t in ((j, fs[j][2].split(" ")) for j in range(len(fs)) if j not in got_f)]
    for i in range(len(flat)):
        if i in got_s:
            continue
        x = flat[i][2].split(" ")
        n_i, b_i, bound = len(x), _bare(x), any(nm in flat[i][2] for nm in _BOUND_NAMES)
        for j, n_j, b_j in free_f:
            # (a declared tolerance read, `in . solver_tol`, is three tokens; its replacement may be one)
            if b_j != b_i and not (bound and abs(n_i - n_j) <= 3):
                continue
            kind = _value_changed(flat[i][2], fs[j][2])
            if kind:
                changed = (i, j, kind)
                break
        if changed:
            break
    carried, first = 0, None
    for bi, b in enumerate(blocks):
        idx = [i for i in range(len(sseq)) if owner[i] == bi]
        kept = sum(1 for i in idx if i in got_s)
        if idx and kept / len(idx) >= KEEP:
            carried += 1
        elif first is None:
            first = {"block": b["name"], "line": b["line"], "why": "missing",
                     "served": b["raw"], "now": "", "kept": f"{kept} of its {len(idx)} statements"}
    if changed is not None:
        i, j, kind = changed
        bi = owner[i]
        cf = {"block": blocks[bi]["name"], "line": flat[i][0] + 1, "why": kind,
              "served": served.splitlines()[flat[i][0]].strip(),
              "now": script.splitlines()[fs[j][0]].strip()}
        if first is None or cf["line"] < first["line"]:
            first = cf
    return {"judged": True, "ok": first is None, "coverage": len(got_s) / max(len(sseq), 1),
            "blocks": len(blocks), "carried": carried, "finding": first}


# ── which contract a script was written from ─────────────────────────────────

# Recorded by write_participant_contract and prepare_coupling in this server
# process: {resolved path: (solver key, variant word)}.
_WRITTEN: dict = {}


def record_written(path, key: str, word: str) -> None:
    try:
        _WRITTEN[str(Path(path).resolve())] = (key, word or "")
    except OSError:
        pass


# THE CODE EACH SIDE'S FOLDER WAS PREPARED FOR: {folder: {code: (variant, path)}}, from the setup call.
# A side's script that carries ANOTHER code's contract is a swap, not a side of this coupling: measured
# on one model's coupled runs, a side the task gave to one code ran another code's served contract
# (99% of it), so every served block was intact -- of the wrong contract.
_PREPARED: dict = {}


def record_prepared(sides: list) -> None:
    """sides: [(path, key, word)] of ONE setup call; the folders it touched are recorded anew."""
    fresh: dict = {}
    for path, key, word in sides:
        try:
            p = Path(path).resolve()
        except OSError:
            continue
        fresh.setdefault(str(p.parent), {})[key] = (word or "", str(p))
    _PREPARED.update(fresh)


# UFL is the form language of FEniCSx AND DUNE-fem, so an `import ufl` names neither code: FEniCSx is read from
# dolfinx alone (every served DUNE contract imports ufl, and was read as a FEniCSx script and refused)
_BACKEND_MARKS = (
    ("fenics", re.compile(r"^\s*(import|from)\s+dolfinx\b", re.M)),
    ("ngsolve", re.compile(r"^\s*(import|from)\s+(ngsolve|netgen)\b", re.M)),
    ("skfem", re.compile(r"^\s*(import|from)\s+skfem\b", re.M)),
    ("dune", re.compile(r"^\s*(import|from)\s+dune\b", re.M)),
    ("kratos", re.compile(r"^\s*(import|from)\s+KratosMultiphysics\b", re.M)),
    ("dealii", re.compile(r"\bDEALII_EXE\b|deal\.II|dealii_side")),
    ("febio", re.compile(r"\bfebio\w*|\.feb\b", re.I)),
    ("sparta", re.compile(r"\bSPARTA\b|\bspa_\w+")),
    ("fourc", re.compile(r"\.4C\.yaml|\bFOURC_BIN\b|fourc_bin|/4C\b|\b4C\b")),
)


def backend_of(text: str) -> str:
    """The code a participant script drives, read from its imports and binaries; ''."""
    for key, pat in _BACKEND_MARKS:
        if pat.search(text):
            return key
    return ""


def _served(key: str, word: str):
    """(served text, [(companion name, text)]) for one contract; ('', []) if none."""
    from .coupling_knowledge import participant_companions, participant_contract_text
    try:
        text, err = participant_contract_text(key, word)
        comps, cerr = participant_companions(key, word)
    except Exception:                                          # noqa: BLE001
        return "", []
    if err or not text:
        return "", []
    return text, [(n, t) for n, t in (comps or []) if n.endswith(".cc")]


def _shipped(key: str, word: str) -> str:
    """The served form (its solve cut, coupling_knowledge._serve_participant) of the participant FILE openPASO ships for
    one variant, where the doors serve another text for it: 4C's and DUNE-fem's base contract is a config-driven
    scaffold (coupling_knowledge._door_scaffold), and their shipped files (participant_fourc.py, participant_dune.py)
    are the older contracts openPASO's own runs and fixtures still stage. '' where the file is what the doors serve, or
    it cannot be served."""
    from .coupling_knowledge import _serve_participant, resolve_participant
    try:
        path, _label, err = resolve_participant(key, word)
        return "" if (path is None or err) else _serve_participant(path)
    except Exception:                                          # noqa: BLE001
        return ""


def _candidates(key: str, word: str, served_of) -> list:
    """[(what, text, companions)]: every text of openPASO's own a script of `key`'s variant `word` may carry -- the
    served contract, and (with this server's own providers) the served form of the file it ships for that variant
    where that is another text (_shipped)."""
    out = []
    text, comps = served_of(key, word)
    if text:
        out.append(("served", text, comps))
    if served_of is _served:
        sh = _shipped(key, word)
        if sh and sh != text:
            out.append(("shipped", sh, []))
    return out


def _variants(key: str) -> list:
    from .coupling_knowledge import participant_variants
    try:
        return participant_variants().get(key, [""]) or [""]
    except Exception:                                          # noqa: BLE001
        return [""]


def contract_of(script: Path, text: str, served_of=None, variants_of=None, written=None, prepared=None):
    """(key, word, how) of the contract `script` was written from: in a folder the setup call
    prepared for one code, that code's contract (the variant written to this very path when it is
    of that code); else the one this server wrote to that path, or to another file of its
    directory, or the variant of the code its imports name that it carries most of. (None, None,
    '') when the script names no code a contract is served for. The providers default to this
    server's own (tests and offline replays pass others)."""
    served_of = served_of or _served
    variants_of = variants_of or _variants
    written = _WRITTEN if written is None else written
    prepared = _PREPARED if prepared is None else prepared
    p = str(script.resolve())
    codes = prepared.get(os.path.dirname(p)) or {}
    if len(codes) == 1:
        pk, (pw, pp) = next(iter(codes.items()))
        if p in written and written[p][0] == pk:
            return (*written[p], "written to this path by this server")
        return pk, pw, (f"this folder was prepared for {pk} by prepare_coupling, which wrote "
                        f"{os.path.basename(pp)} here")
    if p in written:
        return (*written[p], "written to this path by this server")
    key = backend_of(text)
    for q, kw in reversed(list(written.items())):
        if os.path.dirname(q) == os.path.dirname(p) and (not key or kw[0] == key):
            return (*kw, f"written by this server beside it, as {os.path.basename(q)}")
    if not key:
        return None, None, ""
    best = None
    for word in variants_of(key):
        for what, served, _c in _candidates(key, word, served_of):
            r = judge_text(text, served)
            score = (r["carried"] / max(r["blocks"], 1), r["coverage"])
            if best is None or score > best[0]:
                best = (score, word, what)
    if best is None:
        return None, None, ""
    if best[0][1] >= KEEP:
        return key, best[1], ("the variant of its code it carries most of" if best[2] == "served" else
                              "the variant of its code it carries most of, as the file openPASO ships for it")
    # NEXT TO NOTHING OF ANY VARIANT IS LEFT: the variant is the one this session wrote for
    # this code, when it wrote one; otherwise the refusal lists them rather than guess.
    words = {kw[1] for q, kw in written.items() if kw[0] == key}
    if len(words) == 1:
        return key, words.pop(), "the variant this server wrote for its code"
    return key, None, "its code, read from its imports"


# ── the participant library beside a participant ─────────────────────────────

# THE SCRIPT'S OWN FOLDER PROVIDES THE LIBRARY (development round 1, 14-15 Nov 2026): every served participant imports
# openpaso_interface at its top, the worker brief has it run standalone, and only the processes couple and couple_levels
# start had the library on their path, so 67 of 80 coupled runs stopped on "No module named 'openpaso_interface'"
# there. The contract writer puts a copy of every module of the participant library beside the contract it writes.
# Python puts a script's own folder first on its import path, so that copy is also what the script imports under couple,
# ahead of the copy the driver puts on PYTHONPATH: the coupling tools refuse a copy whose sha256 is not that of the
# server's module, and a copy the writer put there that is gone. The copies are made read-only, a hint only; the
# comparison decides.
LIBRARY_DIR = Path(__file__).resolve().parent.parent / "participant_lib"
_LIB_FILES: list = []
# {folder: (code key, variant word, the contract this server wrote there)}: the folders the writer put the library in
_LIB_PUT: dict = {}


def library_files() -> list:
    """[(file name, bytes)] of the participant library's modules: every .py of src/participant_lib but __init__.py, the
    set the driver's copy holds (core.coupling_driver._participant_lib_copy), read once per process."""
    if not _LIB_FILES:
        _LIB_FILES.extend((q.name, q.read_bytes()) for q in sorted(LIBRARY_DIR.glob("*.py")) if q.name != "__init__.py")
    return list(_LIB_FILES)


def library_names() -> tuple:
    """The file names of the participant library's modules (openpaso_interface.py, ...)."""
    return tuple(n for n, _ in library_files())


def is_library_copy(path) -> bool:
    """True for a file named like a module of the participant library: openPASO's copy beside a participant (or a file
    under that name), never a participant script of the side."""
    return Path(path).name in library_names()


def _sha(data: bytes) -> str:
    import hashlib
    return hashlib.sha256(data).hexdigest()


def _aside(p: Path) -> Path:
    """`p` renamed to <stem>.replaced-<time><suffix> (a free name), the name the contract writer moves a file aside to."""
    import time
    stamp = time.strftime("%H%M%S")
    stem, suf = (p.name, "") if p.is_dir() else (p.stem, p.suffix)
    keep, n = p.with_name(f"{stem}.replaced-{stamp}{suf}"), 2
    while keep.exists():
        keep, n = p.with_name(f"{stem}.replaced-{stamp}-{n}{suf}"), n + 1
    p.rename(keep)
    return keep


def _shadows(folder: Path, stem: str) -> list:
    """The entries of `folder` Python would import under the name `stem` in place of <stem>.py: a package folder of
    that name, or a compiled module of that name (importlib.machinery.EXTENSION_SUFFIXES)."""
    from importlib import machinery as _m
    out = [folder / stem] if (folder / stem).is_dir() else []
    return out + [folder / (stem + s) for s in _m.EXTENSION_SUFFIXES if (folder / (stem + s)).exists()]


def library_conflicts(folder) -> list:
    """[(entry, what)]: THE FILES OF THE SIDE'S OWN UNDER A LIBRARY MODULE'S NAME in `folder` (the review of b9b37cfc,
    item 4, 15 Nov 2026: the contract writer moved such a file aside and wrote the library's copy, so an agent's file was
    replaced without its word): a file (or link, or folder) named like a module of the participant library that holds
    other bytes than the server's module, and an entry Python would import in its place (_shadows). [] where every
    such name is free or holds the library's own bytes. The writer stops on these (a gate); the one call that restores
    the library's copy is the writer with restore_library=True (library_restore)."""
    folder = Path(folder)
    out = []
    for name, data in library_files():
        p = folder / name
        try:
            for q in _shadows(folder, name[:-3]):
                out.append((q.name, f"Python imports it in place of openPASO's {name}"))
            if p.is_file() and not p.is_symlink() and p.read_bytes() == data:
                continue
            if p.exists() or p.is_symlink():
                out.append((p.name, "a file of this name that is not openPASO's module (its bytes differ)"
                            if p.is_file() else "an entry of this name that is not openPASO's module"))
        except OSError as exc:
            out.append((name, f"it cannot be read ({type(exc).__name__}: {exc})"))
    return out


def put_library(folder, key: str = "", word: str = "", contract=None, restore: bool = False) -> tuple:
    """(written, moved, failed): the participant library's modules in `folder`, each written where it is missing, and
    made read-only, a hint (the coupling tools compare sha256). A FILE OF THE SIDE'S OWN UNDER A MODULE'S NAME
    (library_conflicts) is replaced only with `restore` (the caller's restore_library=True, the one call that restores
    the library's copy): then it is moved aside first (_aside, never lost), and so is an entry Python would import in
    its place (_shadows); without it the entry is left as it is and named in `failed` (the contract writer stops
    before it calls this, so no file of the side's is replaced without its word). The folder is recorded with the
    contract the writer put there (code `key`, variant `word`, path `contract`): the call that writes the library
    again. written: [(name, bytes)]; moved: [(was, now)] names; failed: [(name, why)]."""
    folder = Path(folder)
    written, moved, failed = [], [], []
    for name, data in library_files():
        p = folder / name
        try:
            shadows = _shadows(folder, name[:-3])
            if shadows and not restore:
                failed.append((name, "an entry of the side's Python imports in its place: "
                                     + ", ".join(q.name for q in shadows) + "; not replaced without restore_library"))
                continue
            for q in shadows:
                moved.append((q.name, _aside(q).name))
            if p.is_file() and not p.is_symlink() and p.read_bytes() == data:
                pass
            else:
                if p.exists() or p.is_symlink():
                    if not restore:
                        failed.append((name, "a file of the side's under this name; not replaced without "
                                             "restore_library"))
                        continue
                    moved.append((p.name, _aside(p).name))
                folder.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
                written.append((name, data))
            try:
                os.chmod(p, p.stat().st_mode & ~0o222)
            except OSError:
                pass                                   # a file system without permission bits: the hint is lost only
        except OSError as exc:
            failed.append((name, f"{type(exc).__name__}: {exc}"))
    try:
        _LIB_PUT[str(folder.resolve())] = (key, word or "", str(contract) if contract else "")
    except OSError:
        pass
    return written, moved, failed


def library_state(folder) -> list:
    """[(name, state)] for each module of the participant library whose copy in `folder` is not the server's module:
    "changed" (its sha256 differs), "shadowed by <entry>" (Python imports another entry of the folder under that name,
    read with the default path finder's loaders), "missing" (no copy, in a folder the writer put the library in). []
    when every copy there is the server's, or none is there and none was put there."""
    from importlib import machinery as _m
    folder = Path(folder)
    try:
        put = str(folder.resolve()) in _LIB_PUT
    except OSError:
        put = False
    finder = _m.FileFinder(str(folder), (_m.ExtensionFileLoader, _m.EXTENSION_SUFFIXES),
                           (_m.SourceFileLoader, _m.SOURCE_SUFFIXES), (_m.SourcelessFileLoader, _m.BYTECODE_SUFFIXES))
    out = []
    for name, data in library_files():
        try:
            spec = finder.find_spec(name[:-3])
        except (ImportError, OSError, ValueError):
            spec = None
        origin = getattr(spec, "origin", None) if spec is not None else None
        if not origin or not os.path.isfile(origin):
            if put:
                out.append((name, "missing"))
            continue
        here = Path(origin)
        if here.name != name or here.parent.resolve() != folder.resolve():
            try:
                shown = str(here.relative_to(folder))
            except ValueError:
                shown = str(here)
            out.append((name, f"shadowed by {shown}"))
            continue
        try:
            same = _sha(here.read_bytes()) == _sha(data)
        except OSError:
            same = False
        if not same:
            out.append((name, "changed"))
    return out


def library_restore(folder, key: str = "", word=None, script=None) -> str:
    """The one call that writes the participant library into `folder` again: the contract writer's call for the contract
    this server wrote there, else for `script` read as code `key`'s variant `word`, with restore_library=True (a copy
    that is not the server's is the side's file until it says otherwise: the writer moves it aside, kept, only on that
    word); '' when neither is known."""
    try:
        rec = _LIB_PUT.get(str(Path(folder).resolve()))
    except OSError:
        rec = None
    if rec and rec[0] and rec[2]:
        k, w, path = rec
    elif key and word is not None and script is not None:
        k, w, path = key, word, str(script)
    else:
        return ""
    return (f"write_participant_contract(solver='{k}'" + (f", variant='{w}'" if w else "")
            + f", path='{path}', restore_library=True)")


def library_import_stop(text: str) -> str:
    """The module of the participant library a Python stop failed to import ("No module named 'openpaso_interface'",
    "cannot import name ... from 'openpaso_interface'"), else ''."""
    stems = {n[:-3] for n in library_names()}
    for m in re.finditer(r"No module named '([\w.]+)'|cannot import name '[^']*' from '([\w.]+)'", text or ""):
        mod = (m.group(1) or m.group(2) or "").split(".")[0]
        if mod in stems:
            return mod
    return ""


def _library_finding(script: Path, key: str, word) -> dict | None:
    """The library finding of one participant script (library_state of its folder), or None: judged in a folder the
    writer put the library in, and beside a script read as a served contract (`word` not None)."""
    try:
        put = str(script.parent.resolve()) in _LIB_PUT
    except OSError:
        put = False
    if not put and word is None:
        return None
    state = library_state(script.parent)
    if not state:
        return None
    return {"why": "library", "files": state, "block": "", "line": None, "served": "", "now": ""}


def library_findings(specs: list, served_of=None, variants_of=None, written=None, prepared=None) -> list:
    """The gate's library part alone, for a coupling tool whose participants need not carry a served contract
    (couple_precice): one finding per participant whose folder holds a library copy that is not the server's, in the
    gate's form; [] when there is none."""
    out = []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        for script in _scripts_of(spec):
            try:
                text = script.read_text(errors="replace")
            except OSError:
                continue
            key, word, how = contract_of(script, text, served_of, variants_of, written, prepared)
            f = _library_finding(script, key or "", word if key else None)
            if f is None:
                continue
            out.append({"name": spec.get("name"), "script": str(script),
                        "file": ", ".join(n for n, _ in f["files"]),
                        "contract": f"{key}" + (f" '{word}'" if word else " (base)") if key else "(no served contract)",
                        "how": how, "finding": f,
                        "restore": library_restore(script.parent, key or "", word, script)})
    return out


# ── the gate the coupling tools call ─────────────────────────────────────────


def _scripts_of(spec: dict) -> list:
    """The participant script a spec's command runs: the first existing .py among its arguments,
    relative to work_dir -- or, for a shell line (`bash -c "cd <dir> && <python> <script>.py"`,
    measured in 2 of 246 recorded specs), among that line's words, relative to its last `cd`."""
    import shlex
    cmd = spec.get("command") or []
    if isinstance(cmd, str):
        cmd = cmd.split()
    cmd = [str(c) for c in cmd]
    wd = Path(str(spec.get("work_dir", ".")))
    words = cmd[1:]
    if len(cmd) >= 3 and Path(cmd[0]).name in ("bash", "sh", "zsh") and cmd[1] in ("-c", "-lc"):
        try:
            words = shlex.split(cmd[2])
        except ValueError:
            words = cmd[2].split()
    out = []
    for i, a in enumerate(words):
        if a == "cd" and i + 1 < len(words):
            d = Path(words[i + 1])
            wd = d if d.is_absolute() else wd / d
        elif a.endswith(".py"):
            p = Path(a) if Path(a).is_absolute() else wd / a
            if p.is_file():
                out.append(p)
    return out[:1]


def gate(specs: list, served_of=None, variants_of=None, written=None, prepared=None) -> list:
    """One finding per participant whose script does not carry its served contract:
    {'name', 'script', 'contract', 'finding', 'restore'}; [] when every script does,
    or names no code a contract is served for."""
    served_of = served_of or _served
    out = []
    for spec in specs:
        if not isinstance(spec, dict):
            continue
        for script in _scripts_of(spec):
            try:
                text = script.read_text(errors="replace")
            except OSError:
                continue
            key, word, how = contract_of(script, text, served_of, variants_of, written, prepared)
            if not key:
                continue
            words = (variants_of or _variants)(key)
            where = script.name
            if word is None:
                # THE VARIANT IS NOT READABLE: the script carries next to nothing of any of its code's contracts, so
                # no variant's block is quoted as missing (measured: openPASO's own shipped 4C heat participant was
                # judged against the FSI solid contract, the one it carried 19 % of, and told its line
                # `def eval_expr(e, x):` was missing)
                cov = {}
                for w in words:
                    for _what, served, _c in _candidates(key, w, served_of):
                        cov[w] = max(cov.get(w, 0.0), judge_text(text, served)["coverage"])
                if not cov:
                    continue
                f = {"why": "unreadable", "coverage": cov, "block": "", "line": None, "served": "", "now": ""}
            else:
                cands = _candidates(key, word, served_of)
                if not cands:
                    continue
                _what, served, comps = max(cands, key=lambda c: judge_text(text, c[1])["coverage"])
                r = judge_text(text, served)
                f = r["finding"]
            if f is None and word is not None:
                for name, ctext in comps:
                    cp = script.parent / name
                    if cp.is_file():
                        rc = judge_text(cp.read_text(errors="replace"), ctext, cc=True)
                        if rc["finding"] is not None:
                            f, where = rc["finding"], name
                            break
            # THE PARTICIPANT LIBRARY BESIDE IT IS THE SERVER'S (_library_finding): the script imports that copy first
            restore = ""
            if f is None:
                f = _library_finding(script, key, word)
                if f is not None:
                    where = ", ".join(n for n, _ in f["files"])
                    restore = library_restore(script.parent, key, word, script)
            if f is None:
                continue
            if word is None:
                var = (", variant=<the one for your physics: "
                       + " | ".join(repr(w) for w in words) + ">")
            else:
                var = f", variant='{word}'" if word else ""
            out.append({
                "name": spec.get("name"), "script": str(script), "file": where,
                "contract": (f"{key}" + (f" '{word}'" if word else " (base)") if word is not None
                             else f"{key} (variant not readable from the file)"), "how": how,
                "finding": f,
                "restore": restore or (f"write_participant_contract(solver='{key}'{var}, "
                                       f"path='{script}', overwrite=True)")})
    return out


def refusal(findings: list) -> str:
    """The one-paragraph refusal the coupling tools return when the gate finds something."""
    parts = []
    for g in findings:
        f = g["finding"]
        if f["why"] == "library":
            # THE LIBRARY'S FILES ARE OPENPASO'S: the participant itself is not judged changed, and the call that mends
            # it writes the library again and leaves the participant as it is
            said = "; ".join(f"{n} is " + ("missing" if st == "missing" else
                                           "not openPASO's module as served (its sha256 differs)" if st == "changed"
                                           else f"{st}, which Python imports in place of openPASO's module")
                             for n, st in f["files"])
            parts.append(f"participant {g['name']}: beside {Path(g['script']).name} ({Path(g['script']).parent}), "
                         f"{said}. The script imports openPASO's participant library from its own folder first (Python "
                         f"puts a script's folder first on its import path), so those files must be the library as "
                         f"served. "
                         + (f"Write them there again in one call: {g['restore']} -- it moves a changed copy aside "
                            f"first and leaves the participant as it is." if g.get("restore") else
                            "Write them there again with write_participant_contract(solver=<this side's code>, "
                            "path=<its participant script>, variant=<its variant>), which leaves a participant that "
                            "carries the contract as it is."))
            continue
        what = {"unreadable": ("it carries next to nothing of any contract of its code ("
                               + ", ".join(f"{w or 'base'}: {c:.0%}" for w, c in f.get("coverage", {}).items())
                               + " of its served statements), so it was not written from one, and which one it "
                               "should carry cannot be read from it"),
                "missing": (f"its served block {f['block'][:110]!r} (line {f['line']} of the served "
                            f"text, starting `{f['served'][:90]}`) is missing: {f.get('kept', '')} "
                            f"are left as served"),
                "threshold": (f"a served check's threshold was changed in {f['block'][:90]!r}: "
                              f"`{f['served'][:140]}` became `{f['now'][:140]}`"),
                "sign": (f"a sign was changed in the served block {f['block'][:90]!r}: "
                         f"`{f['served'][:140]}` became `{f['now'][:140]}`")}[f["why"]]
        parts.append(f"participant {g['name']}: {g['file']} ({g['script']}) does not carry the served "
                     f"{g['contract']} contract ({g['how']}): {what}. "
                     + ("Change that line back to the served one, or restore the whole contract in one call: "
                        if f["why"] in ("threshold", "sign") else "Restore it in one call: ")
                     + f"{g['restore']} -- it moves your file aside first, so your hole code is kept "
                     f"in the moved copy; put it back hole by hole with fill_hole(path='{g['script']}', "
                     f"hole=k, code=...).")
    return ("NOTHING RAN. " + " ".join(parts)
            + (" The served blocks are the handshake, the flux recovery and the checks this coupling's "
               "verdict rests on; the holes and EDIT THIS BLOCK are yours, and a fix goes there."
               if any(g["finding"]["why"] != "library" for g in findings) else ""))


# ── the holes of a served text, mapped ───────────────────────────────────────
_GENERIC_PARAS = ("Build the mesh", "What openPASO does document", "Assemble and solve here",
                  "Write here the part of the solve", "THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE.")


def _uncomment(line: str, cc: bool) -> str:
    s = line.strip()
    for mark in (("//", "/*", "*") if cc else ("#",)):
        if s.startswith(mark):
            s = s[len(mark):]
            break
    return s.strip().strip("─").strip()


def _paragraphs(lines: list, cc: bool) -> list:
    out, cur = [], []
    for ln in lines:
        if _RULE.match(ln):
            continue
        s = _uncomment(ln, cc)
        if not s:
            if cur:
                out.append(" ".join(cur))
                cur = []
            continue
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def _leave_behind(text: str) -> tuple:
    """({hole number: [names]} when the closing list names them per hole, [all names])."""
    lines = text.splitlines()
    at = next((i for i, ln in enumerate(lines) if "LEAVE BEHIND" in ln and ln.lstrip().startswith("# ──")), -1)
    if at < 0:
        return {}, []
    per, names = {}, []
    hole = None
    for ln in lines[at + 1:]:
        if not ln.lstrip().startswith("#"):
            break
        m = re.match(r"^#\s+hole (\d+):\s*(.*)$", ln.strip(), re.I)
        if m:
            hole = int(m.group(1))
            per.setdefault(hole, [])
            body = m.group(2)
        else:
            body = ln.strip()[1:] if hole is not None else ""
            # a name row sits 3-6 columns in; a deeper row continues the words of the row above
            m2 = re.match(r"^#\s{3,6}([A-Za-z_]\w*)(\s|$)", ln) if hole is None else None
            if m2:
                names.append(m2.group(1))
                continue
        if hole is not None:
            # "gridView (a simplex grid view), space (P1 Lagrange on it)": a name, then its words
            for nm in re.findall(r"(?:^|,|\))\s*([A-Za-z_]\w*)\s*(?=\(|,|$)", body.strip()):
                if nm not in per[hole]:
                    per[hole].append(nm)
    for h in per.values():
        names += [n for n in h if n not in names]
    return per, names


# ── a hole's own statement: "Uses" and "Leaves", in words ────────────────────
# ONE FORM FOR EVERY CONTRACT. A hole's contract is stated where the hole is: the comment block right above it, from
# its "Uses:" line (a C++ program's from its "HOLE k OF n --" line), and the hole's own lines where they are words (a
# door scaffold's hole is a comment). "Uses:" names what the hole may use; "Leaves:" puts each name the hole leaves in
# backticks, followed by its words: what kind of object it is, its size or order where the served lines index it,
# what it holds when the hole ends, which role's lines read it. The Leaves paragraph ends at a blank comment line, at
# "The lines after it" (a C++ statement's checks), at the banner or at a door scaffold's closing bar.
_STATED_FROM = re.compile(r"^(Uses:|HOLE \d+ OF \d+ --)")
_LEAVES_END = re.compile(r"\bThe lines after it\b|\bTHE SOLVE ITSELF IS YOURS\b|\bHOLE \d+ OF \d+ (?:IS YOURS|COMES)"
                         r"|\bSOLVE ─ openPASO DOES NOT SERVE THIS\b")
_LEFT_NAME = re.compile(r"`([A-Za-z_]\w*)`")


def _statement_start(block: list, cc: bool):
    """The index in `block` (the comment lines right above a hole) where the hole's own statement starts: its last
    "Uses:" line, or the "HOLE k OF n --" line right above that; None when it has none."""
    said = [_uncomment(ln, cc) for ln in block]
    u = next((i for i in range(len(said) - 1, -1, -1) if said[i].startswith("Uses:")), None)
    if u is None:
        return next((i for i in range(len(said) - 1, -1, -1) if _STATED_FROM.match(said[i])), None)
    return u - 1 if u and re.match(r"^HOLE \d+ OF \d+ --", said[u - 1]) else u


def hole_statement(text: str, k: int, cc: bool = False) -> dict:
    """Hole k's own statement in a served text: {'uses': its Uses words, 'leaves': [(name, its words), ...] in the
    order the Leaves paragraph names them, 'stated': True}; {'stated': False} when the hole states no Leaves."""
    lines = text.splitlines()
    regions = _regions(lines, _line_kinds(text, cc))
    if not 1 <= k <= len(regions):
        return {"stated": False}
    a, b = regions[k - 1]
    mark = "//" if cc else "#"
    c = a - 1
    while c >= 0 and lines[c].strip() and lines[c].lstrip().startswith(mark):
        c -= 1
    above = lines[c + 1:a]
    first = _statement_start(above, cc)
    first = len(above) if first is None else first
    words = ""
    for ln in above[first:] + lines[a:b + 1]:
        s = "" if _RULE.match(ln) else _uncomment(ln, cc)
        words += (s + " ") if s else "\n"
    m = re.search(r"\bLeaves:(.*?)(?:\n|$)", words, re.S)
    if not m:
        return {"stated": False}
    body = m.group(1)
    end = _LEAVES_END.search(body)
    body = " ".join((body[:end.start()] if end else body).split())
    u = re.search(r"\bUses:(.*?)(?=\bLeaves:|\n|$)", words, re.S)
    found = list(_LEFT_NAME.finditer(body))
    leaves = [(f.group(1), body[f.end():found[i + 1].start() if i + 1 < len(found) else len(body)].strip(" ,;:.")
               ) for i, f in enumerate(found)]
    return {"stated": True, "uses": " ".join(u.group(1).split()) if u else "", "leaves": leaves}


def hole_map(text: str, cc: bool = False) -> list:
    """[{'hole': k, 'lines': 'a-b', 'says': <its contract in words>, 'leave_set': [names]}] for the
    marked holes of a served text as written, in order. `lines` are the hole's banner lines in that
    text; `says` is the hole's own statement and banner (hole_statement), without the paragraphs
    every hole repeats; `leave_set` is what this hole must leave set: the names its Leaves statement
    puts in backticks (for a text whose holes state none: the contract's own per-hole list when it
    has one, else the names of the closing list the served lines after this hole use first)."""
    lines = text.splitlines()
    kinds = _line_kinds(text, cc)
    regions, i = [], 0
    while i < len(lines):
        if kinds[i] == "hole":
            j = i
            while j + 1 < len(lines) and kinds[j + 1] == "hole":
                j += 1
            regions.append((i, j))
            i = j + 1
            continue
        i += 1
    per_hole, all_names = _leave_behind(text)
    sts = statements(text, cc) or []
    first_use = {}
    for nm in all_names:
        pat = re.compile(rf"(?<![\w.]){re.escape(nm)}\b")
        for st in sts:
            if pat.search(st[2]) and regions and st[0] > regions[0][1]:
                first_use[nm] = st[0]
                break
    out = []
    for k, (a, b) in enumerate(regions, 1):
        # the "(yours)" block right before the hole: comment lines back to the last code line
        c = a - 1
        while c >= 0 and lines[c].strip() and (lines[c].lstrip().startswith("//" if cc else "#")):
            c -= 1
        before = lines[c + 1:a]
        stated = _statement_start(before, cc)
        if not cc and any(("(yours)" in ln or "THE HOLE" in ln or re.search(r"── HOLE \d", ln)) for ln in before[:1]):
            pass                                          # the "(yours)" block, which ends in the hole's statement
        elif stated is not None:
            before = before[stated:]                      # the hole's own statement (hole_statement)
        elif not cc:
            before = []
        paras = _paragraphs(before, cc) + _paragraphs(lines[a:b + 1], cc)
        keep = []
        for p in paras:
            for g in _GENERIC_PARAS:
                if p.startswith(g):
                    p = p[len(g):].strip() if g.startswith("THE SOLVE ITSELF") else ""
            p = re.sub(r"^SOLVE\s*─?\s*openPASO DOES NOT SERVE THIS\s*", "", p)
            if p and p not in keep:
                keep.append(p)
        says = " ".join(keep)
        m = re.search(r"LEAVE BEHIND:\s*((?:[A-Za-z_]\w*\s*,\s*)*[A-Za-z_]\w*)\s*\.", says)
        st = hole_statement(text, k, cc)
        if st["stated"]:
            leave = [n for n, _w in st["leaves"]]
        elif k in per_hole:
            leave = per_hole[k]
        elif m:
            leave = re.findall(r"[A-Za-z_]\w*", m.group(1))
        else:
            nxt = regions[k][0] if k < len(regions) else len(lines)
            leave = sorted(n for n, at in first_use.items() if b < at < nxt)
        out.append({"hole": k, "lines": f"{a + 1}-{b + 1}", "says": says, "leave_set": leave})
    return out


# ── one hole replaced, nothing else ──────────────────────────────────────────


def _regions(lines: list, kinds: list) -> list:
    out, i = [], 0
    while i < len(lines):
        if kinds[i] == "hole":
            j = i
            while j + 1 < len(lines) and kinds[j + 1] == "hole":
                j += 1
            out.append((i, j))
            i = j + 1
            continue
        i += 1
    return out


def _anchor(lines: list, at: int, step: int, n: int = 2, kinds=None) -> list:
    """Up to `n` non-blank lines next to index `at` going in direction `step`, nearest first.

    With `kinds` (the served text's): only SERVED lines, and only those next to `at` -- a hole's
    or EDIT THIS BLOCK's lines are the caller's to change, so an anchor that ran into them stopped
    matching once the neighbouring hole was filled (measured: every second hole of a pair that one
    served line separates could not be filled after the first). When the nearest line is not a
    served one, that line alone: going forward it is the next hole's banner or EDIT THIS BLOCK's
    head, which a fill keeps; going back into EDIT THIS BLOCK its closing line; going back into a
    hole, none (the caller's code follows the banner there)."""
    out, i = [], at
    while 0 <= i < len(lines) and len(out) < n:
        if lines[i].strip():
            if kinds is not None and kinds[i] != "served":
                if not out and (step > 0 or kinds[i] == "free"):
                    out.append(lines[i].rstrip())
                break
            out.append(lines[i].rstrip())
        i += step
    return out


def _find_seq(lines: list, seq: list, start: int, backwards: bool = False):
    """Index (in `lines`) of the line matching seq[0], where the non-blank lines going the same way
    match the rest of `seq`; scanning from `start` on. When no place matches the whole `seq` (a line
    of the caller's own between two served lines), the first line matching seq[0] alone."""
    for i in range(start, len(lines)):
        if lines[i].rstrip() == seq[0] and _anchor(lines, i, -1 if backwards else 1, len(seq)) == seq:
            return i
    for i in range(start, len(lines)):
        if lines[i].rstrip() == seq[0]:
            return i
    return None


def locate_hole(script: str, served: str, k: int, cc: bool = False):
    """(first line, last line) -- 0-based, inclusive -- of hole k's body in `script` as it stands
    (its banner and whatever the caller put there), found between the served lines around the hole
    in `served`; or (None, the reason)."""
    s_lines, f_lines = served.splitlines(), script.splitlines()
    s_kinds = _line_kinds(served, cc)
    regions = _regions(s_lines, s_kinds)
    if not 1 <= k <= len(regions):
        return None, (f"this contract has {len(regions)} hole(s), numbered 1 to {len(regions)}"
                      if regions else "this contract has no marked hole")
    a, b = regions[k - 1]
    before = _anchor(s_lines, a - 1, -1, kinds=s_kinds)
    after = _anchor(s_lines, b + 1, 1, kinds=s_kinds)
    # hole k-1's own end bounds where hole k can start
    lo = 0
    if k > 1:
        prev, why = locate_hole(script, served, k - 1, cc)
        if prev is None:
            return None, why
        lo = why + 1
    if before:
        i = _find_seq(f_lines, before, lo, backwards=True)
        if i is None:
            return None, f"the served line right before hole {k}, `{before[0].strip()[:90]}`, is not in the file as served"
        start = i + 1
    else:
        start = lo
    if after:
        j = _find_seq(f_lines, after, start)
        if j is None:
            return None, f"the served line right after hole {k}, `{after[0].strip()[:90]}`, is not in the file as served"
        end = j - 1
    else:
        end = len(f_lines) - 1
    return start, end


# SETTING (decides a refusal of fill, never a verdict): fill refuses code that carries a run of _RUN_MIN or more
# consecutive served statements of _COPY_CHARS or more characters that occur once in the served text ("the code
# carries served lines of this contract ...: pass only what hole k asks for"). Chosen, not derived: an ordinary line of
# the language the served text also uses is shorter or served more than once (measured, copied_served_run).
_RUN_MIN = 3
_COPY_CHARS = 24


def copied_served_run(served: str, mine: list, cc: bool = False, provided=None) -> list:
    """The longest run of the caller's statements `mine` that are, in order, consecutive statements of
    one served block -- a pasted piece of the contract -- when it holds _RUN_MIN or more statements of
    _COPY_CHARS or more characters that occur ONCE in the served text, else []. Any served statement at the block's
    next place extends a run (a pasted `else:` or a twice-served line does not break it), but only those
    long, once-served ones count: an ordinary line of the language the served text also uses (measured:
    `for (const auto &cell : dof_handler.active_cell_iterators())`, refused 16 times in recorded fills of
    deal.II hole 3) is no copy. Nor is a statement that only binds a name of its own from names the hole's "Uses:"
    list provides (`provided`, _hole_uses) and names the caller's code bound before it (_binds_provided).
    """
    return _copied_run(served, mine, cc, provided)["run"]


def _copied_run(served: str, mine: list, cc: bool = False, provided=None) -> dict:
    """copied_served_run with where the run lies: {'run': [statements], 'block': its served block's index or None,
    'first'/'last': the places in that block of its first and last statement}."""
    everywhere: dict = {}
    for st in statements(served, cc) or []:
        everywhere[st[2]] = everywhere.get(st[2], 0) + 1
    where: dict = {}
    for b, blk in enumerate(served_blocks(served, cc)):
        for j, st in enumerate(blk["sts"]):
            where.setdefault(st[2], []).append((b, j))
    exempt = _binds_provided(mine, set(provided or ()), cc) if provided else set()
    best, best_n, at = [], 0, (None, None, None)
    runs: dict = {}                                  # (block, place) of the last statement -> (count, run, first)
    for i, st in enumerate(mine):
        weight = 1 if (len(st) >= _COPY_CHARS and everywhere.get(st) == 1 and i not in exempt) else 0
        nxt: dict = {}
        for b, j in where.get(st, []):
            n, run, first = runs.get((b, j - 1), (0, [], j))
            cand = (n + weight, run + [st], first)
            if (b, j) not in nxt or cand[0] > nxt[(b, j)][0]:
                nxt[(b, j)] = cand
            if cand[0] > best_n:
                best_n, best, at = cand[0], cand[1], (b, first, j)
        runs = nxt
    if best_n < _RUN_MIN:
        return {"run": [], "block": None, "first": None, "last": None}
    return {"run": best, "block": at[0], "first": at[1], "last": at[2]}


# The language's own words a binding's right-hand side may hold besides the names it binds from (_binds_provided):
# literals and keywords, never a name of the program.
_CC_WORDS = frozenset(("true", "false", "nullptr", "this", "sizeof", "const", "static_cast", "const_cast",
                       "reinterpret_cast", "dynamic_cast", "double", "float", "int", "unsigned", "signed", "long",
                       "short", "bool", "char", "auto", "void"))
_PY_WORDS = frozenset(("True", "False", "None", "and", "or", "not", "in", "is", "if", "else", "lambda", "for"))
_IDENT = re.compile(r"^[A-Za-z_]\w*$")


def _binds_provided(mine: list, provided: set, cc: bool) -> set:
    """The places in `mine` (statement texts, tokens joined by spaces) of the statements that only bind a name of their
    own: a declaration with an initializer (C++: `<type> <name> = <expression> ;`; Python: `<name>[, <name>] =
    <expression>`) whose expression holds no name but those `provided` (the hole's Uses list), those the caller's code
    declared before it (a loop variable too), members and qualified names, literals and the language's own words.
    Such a statement re-derives a binding the hole needs from its inputs; it is no piece of a served block re-typed."""
    import builtins
    allowed = set(provided)
    out = set()
    for i, st in enumerate(mine):
        toks = st.split(" ")
        if "=" not in toks:
            continue
        e = toks.index("=")
        lhs, rhs = toks[:e], toks[e + 1:]
        if cc:
            if lhs[:2] == ["for", "("]:                # a loop header: its variable is the caller's from here on
                if len(lhs) >= 3 and _IDENT.match(lhs[-1]):
                    allowed.add(lhs[-1])
                continue
            if not rhs or rhs[-1] != ";" or len(lhs) < 2 or not _IDENT.match(lhs[-1]):
                continue
            if any(t in ("(", ")", "[", "]", ".", "->", "{", "}") for t in lhs):
                continue
            names = [lhs[-1]]
            rhs = rhs[:-1]
            own = _CC_WORDS
        else:
            if not lhs or not _IDENT.match(lhs[0]) or not all(_IDENT.match(t) or t == "," for t in lhs):
                continue                               # (a keyword argument `f ( a = 1 )` binds nothing here)
            names = [t for t in lhs if _IDENT.match(t)]
            own = _PY_WORDS | set(dir(builtins))
        allowed.update(names)                          # declared by the caller's code, whatever it is bound from
        if "=" in rhs or not rhs:
            continue
        ok = True
        for j, t in enumerate(rhs):
            if t.startswith(("\"", "'")) or not _IDENT.match(t) or t in own:
                continue
            if j and rhs[j - 1] in (".", "->", "::"):
                continue                               # a member or a qualified name
            if j + 1 < len(rhs) and rhs[j + 1] == "::":
                continue                               # a namespace or a class qualifying a name
            if t not in allowed or t in names:
                ok = False
                break
        if ok:
            out.add(i)
    return out


def _hole_uses(served: str, k: int, cc: bool = False) -> set:
    """The names hole k's own "Uses:" list provides: the identifiers of the served program that the list names outside
    its parentheses, read from the comment block right before the hole and its banner; empty when the hole has none."""
    lines = served.splitlines()
    regions = _regions(lines, _line_kinds(served, cc))
    if not 1 <= k <= len(regions):
        return set()
    a, b = regions[k - 1]
    c = a - 1
    while c >= 0 and lines[c].strip().startswith("//" if cc else "#"):
        c -= 1
    said = " ".join(_uncomment(ln, cc) for ln in lines[c + 1:b + 1])
    m = re.search(r"\bUses:\s*(.*?)(?:\bLeaves:|$)", said, re.S)
    if not m:
        return set()
    body, prev = m.group(1), None
    while prev != body:
        prev, body = body, re.sub(r"\([^()]*\)", " ", body)
    code = {t for st in (statements(served, cc) or []) for t in re.findall(r"[A-Za-z_]\w*", st[3])}
    import keyword
    words = _CC_WORDS if cc else set(keyword.kwlist)      # the language's own words are no name a list provides
    return (set(re.findall(r"[A-Za-z_]\w*", body)) & code) - words


def _served_lines_now(script: str, served: str) -> dict:
    """{line index in `served`: line index in `script`} for the lines the two share in order (difflib on the lines):
    where a served line stands in the file as it is now, the holes filled."""
    sm = difflib.SequenceMatcher(None, served.splitlines(), script.splitlines(), autojunk=False)
    out = {}
    for x, y, n in sm.get_matching_blocks():
        for d in range(n):
            out[x + d] = y + d
    return out


def _copied_why(script: str, served: str, k: int, info: dict, cc: bool) -> str:
    """The served-lines refusal of fill: the served block the run copies, its lines in the file as it stands (else in
    the served text), and the run's most distinctive statement (the longest of those served once)."""
    run = info["run"]
    blocks = served_blocks(served, cc)
    blk = blocks[info["block"]] if info.get("block") is not None and info["block"] < len(blocks) else None
    counts: dict = {}
    for st in statements(served, cc) or []:
        counts[st[2]] = counts.get(st[2], 0) + 1
    once = [x for x in run if counts.get(x) == 1]
    quote = max(once or run, key=len)
    where = ""
    if blk is not None:
        sts = blk["sts"][info["first"]:info["last"] + 1]
        lo, hi = min(st[0] for st in sts), max(st[0] for st in sts)
        # the statement quoted as the served text writes it where it stands on one line (its comment left out)
        at = max((st for st in sts if counts.get(st[2]) == 1), key=lambda st: len(st[2]), default=None)
        if at is not None:
            quote = at[2]
            code_part = re.split(r"\s//|^//" if cc else r"\s#|^#", served.splitlines()[at[0]], maxsplit=1)[0]
            if "".join(code_part.split()) == "".join(at[2].split()):
                quote = code_part.strip()
        now = _served_lines_now(script, served)
        name = re.sub(r"^\s*(#|//)\s*", "", blk["name"]).strip("─ ").strip()
        where = (f" of the served block {name[:100]!r}, "
                 + (f"lines {now[lo] + 1}-{now[hi] + 1} of the file as it stands" if lo in now and hi in now else
                    f"lines {lo + 1}-{hi + 1} of the served text"))
    return (f"the code carries served lines of this contract: {len(run)} statements in a row{where} (e.g. "
            f"`{quote[:100]}`). Those lines are in the file already, served: pass only what hole {k} asks for, "
            f"without them")


def fill(script: str, served: str, k: int, code: str, cc: bool = False):
    """(the script with hole k's body replaced by its banner and `code`, '') or (None, the reason).
    No served line is touched: only the lines between the hole's served neighbours change."""
    start, end = locate_hole(script, served, k, cc)
    if start is None:
        return None, end
    s_lines = served.splitlines()
    a, b = _regions(s_lines, _line_kinds(served, cc))[k - 1]
    banner = s_lines[a:b + 1]
    pad = next((ln[:len(ln) - len(ln.lstrip())] for ln in banner if ln.strip()), "")
    body = [ln.rstrip() for ln in (code or "").replace("\t", "    ").splitlines()]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    if not body:
        return None, "the code is empty: pass the hole's own code"
    # the caller's code, carrying a served block of this contract, is a re-typed contract
    mine = statements("\n".join(ln.strip() if cc else ln for ln in _dedent(body)), cc) or []
    # (statements that only bind names the hole's Uses list provides are not counted: _binds_provided)
    info = _copied_run(served, [st[2] for st in mine], cc, _hole_uses(served, k, cc))
    run = info["run"]
    if run or any(_BANNER.match(ln) and "(served)" in ln for ln in body):
        return None, (_copied_why(script, served, k, info, cc)
                      if run else "the code carries a served banner of this contract: pass only what hole "
                                  f"{k} asks for")
    code_lines = [pad + ln if ln.strip() else "" for ln in _dedent(body)]
    f_lines = script.splitlines()
    # NO SERVED BLOCK IS EVER INSIDE THE SPAN A FILL REPLACES: a span that holds one was found in the
    # wrong place, and replacing it would delete served lines.
    s_kinds = _line_kinds(served, cc)
    heads = {ln.rstrip() for ln, kd in zip(s_lines, s_kinds) if kd == "served" and _BANNER.match(ln)}
    inside = [ln.strip() for ln in f_lines[start:end + 1] if ln.rstrip() in heads]
    if inside:
        return None, (f"hole {k}'s served neighbours are not where they were served: the served block "
                      f"`{inside[0][:90]}` would be inside it")
    # the hole's body starts at its banner: a line of the caller's own between the served line before
    # the hole and the banner is not the body, and stays
    start = next((i for i in range(start, end + 1) if f_lines[i].rstrip() == banner[0].rstrip()), start)
    # a door scaffold's hole is marked at both ends: the code goes between the two marks
    if len(banner) > 1 and _DOOR_SOLVE in banner[-1]:
        new = f_lines[:start] + banner[:-1] + code_lines + banner[-1:] + f_lines[end + 1:]
    else:
        new = f_lines[:start] + banner + code_lines + f_lines[end + 1:]
    return "\n".join(new) + "\n", ""


def _scope_names(fn) -> tuple:
    """(stores {name: [lines]}, loads [(line, name)], declared global/nonlocal) of one function's own
    scope: nested functions, classes, lambdas and comprehensions are their own scopes and are left out."""
    import ast
    stores, loads, declared = {}, [], set()
    nested = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp,
              ast.DictComp, ast.GeneratorExp)

    comps = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

    def visit(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, comps):
                # a comprehension's own targets (and those of one nested in it) are its own, and a lambda
                # in it reads its names only when called; every other name it reads is this scope's
                # (measured: `[Y0 + j * hy for j in ...]` read the function's `hy` before the hole set it)
                own, inner = set(), []

                def _comp(n):
                    for c in ast.iter_child_nodes(n):
                        if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                            continue
                        if isinstance(c, ast.comprehension):
                            own.update(t.id for t in ast.walk(c.target) if isinstance(t, ast.Name))
                        if isinstance(c, ast.Name) and isinstance(c.ctx, ast.Load):
                            inner.append((c.lineno, c.id))
                        _comp(c)
                _comp(ch)
                loads.extend((ln, nm) for ln, nm in inner if nm not in own)
                continue
            if isinstance(ch, nested):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    stores.setdefault(ch.name, []).append(ch.lineno)
                continue
            if isinstance(ch, (ast.Global, ast.Nonlocal)):
                declared.update(ch.names)
            elif isinstance(ch, ast.Name):
                if isinstance(ch.ctx, ast.Store):
                    stores.setdefault(ch.id, []).append(ch.lineno)
                elif isinstance(ch.ctx, ast.Load):
                    loads.append((ch.lineno, ch.id))
            elif isinstance(ch, (ast.Import, ast.ImportFrom)):
                for al in ch.names:
                    stores.setdefault((al.asname or al.name).split(".")[0], []).append(ch.lineno)
            visit(ch)
    a = getattr(fn, "args", None)
    for arg in (list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs) + [x for x in (a.vararg, a.kwarg) if x]
                if a is not None else []):
        stores.setdefault(arg.arg, []).append(fn.lineno)
    visit(fn)
    return stores, loads, declared


def _catches_name_error(handler) -> bool:
    """A try's handler that catches a NameError (bare, Exception, BaseException, NameError, UnboundLocalError) and
    lets the run go on (it neither raises again nor exits)."""
    import ast
    t = handler.type
    names = ([t] if not isinstance(t, ast.Tuple) else list(t.elts)) if t is not None else []
    if not (t is None or any(getattr(x, "id", getattr(x, "attr", "")) in
                             ("Exception", "BaseException", "NameError", "UnboundLocalError") for x in names)):
        return False
    # a handler that raises again or exits does not let the run go on
    for n in ast.walk(ast.Module(body=list(handler.body), type_ignores=[])):
        if isinstance(n, ast.Raise):
            return False
        if isinstance(n, ast.Call):
            f = n.func
            nm = getattr(f, "attr", None) or getattr(f, "id", None)
            if nm in ("exit", "_exit", "quit", "abort") or nm == "SystemExit":
                return False
    return True


def _branch_free_loads(scope, tree, caught=None) -> set:
    """{(line, name)} of the names `scope` (a function, or the module) reads with no branch between the read
    and the scope -- no if, no conditional expression, no except, else or match arm, no later operand of an
    and/or -- so a run of the scope reaches them (loop bodies count as reached). A read on one branch only
    (a line for the other side's role) is left out: the run may never reach it. So is a read inside a try
    whose handler catches a NameError (bare, Exception, BaseException, NameError): the run goes on past it.
    `caught`, a set, receives the reads left out for that reason alone. An augmented assignment (`f += ...`) reads
    its target before it binds it (development round 2: a served `f += ...` after the hole stopped a run on f)."""
    import ast
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node
    out = set()
    for node in ast.walk(scope):
        if not (isinstance(node, ast.Name) and (isinstance(node.ctx, ast.Load) or (
                isinstance(parent.get(node), ast.AugAssign) and parent[node].target is node))):
            continue
        cur, ok, in_try = node, True, False
        while cur is not scope and cur in parent:
            up = parent[cur]
            if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)) and up is not scope:
                ok = False
                break
            if isinstance(up, ast.If) and cur is not up.test:
                ok = False
                break
            if isinstance(up, ast.IfExp) and cur is not up.test:
                ok = False
                break
            if isinstance(up, (ast.ExceptHandler,)) or (isinstance(up, ast.Try) and (cur in up.orelse)):
                ok = False
                break
            if (type(up).__name__ in ("Try", "TryStar") and cur in up.body
                    and any(_catches_name_error(h) for h in up.handlers)):
                in_try = True
            if type(up).__name__ in ("Match", "match_case"):
                ok = False
                break
            if isinstance(up, ast.BoolOp) and up.values and cur is not up.values[0]:
                ok = False
                break
            cur = up
        if ok and not in_try:
            out.add((node.lineno, node.id))
        elif ok and caught is not None:
            caught.add((node.lineno, node.id))
    return out


# ── A NAME THE HOLE'S CODE READS THAT NOTHING BINDS BEFORE THE READ RUNS ─────────────────────────────────────────────
# Development round 2 (16-17 Nov 2026): 15 of the round's 20 NameErrors were raised in a participant file whose hole
# the agent had filled (InnerProduct, Sym, TestFunction, Identity, DirichletBC, FOURC_BIN read before the line that
# binds it, and names of the agent's own). One rule for every Python contract, Python's own name resolution read
# without running anything: a name the hole's code reads must be bound when the read runs -- at module level in the
# order of the statements; inside a function by the function's own scope, the scopes around it, and the module as it
# stands when a module statement first calls the function.

_COMPS = ("ListComp", "SetComp", "DictComp", "GeneratorExp")
_MODULE_DUNDERS = frozenset({"__name__", "__file__", "__doc__", "__spec__", "__loader__", "__package__",
                             "__builtins__", "__cached__", "__annotations__"})


def _scope_table(tree):
    """({scope node: {"binds": {name: [lines]}, "globals": set, "nonlocals": set, "parent": scope}}, {id(node): scope})
    for Python's scopes (module, function, lambda, class, comprehension): what each binds, and where each node is read.
    Annotations are left out (not the code's data)."""
    import ast
    table, owner = {}, {}

    def new(scope, parent):
        table[scope] = {"binds": {}, "globals": set(), "nonlocals": set(), "parent": parent}

    def bind(scope, name, line):
        table[scope]["binds"].setdefault(name, []).append(line)

    def non_comp(scope):
        while type(scope).__name__ in _COMPS:
            scope = table[scope]["parent"]
        return scope

    def args_of(a):
        return list(a.posonlyargs) + list(a.args) + list(a.kwonlyargs) + [x for x in (a.vararg, a.kwarg) if x]

    def walk(node, scope):
        owner[id(node)] = scope
        kind = type(node).__name__
        if kind in ("FunctionDef", "AsyncFunctionDef", "Lambda"):
            if kind != "Lambda":
                bind(scope, node.name, node.lineno)
                for d in node.decorator_list:
                    walk(d, scope)
            for dflt in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                walk(dflt, scope)
            new(node, scope)
            for a in args_of(node.args):
                bind(node, a.arg, node.lineno)
            for st in (node.body if kind != "Lambda" else [node.body]):
                walk(st, node)
            return
        if kind == "ClassDef":
            bind(scope, node.name, node.lineno)
            for x in list(node.decorator_list) + list(node.bases) + [k.value for k in node.keywords]:
                walk(x, scope)
            new(node, scope)
            for st in node.body:
                walk(st, node)
            return
        if kind in _COMPS:
            new(node, scope)
            for i, g in enumerate(node.generators):
                walk(g.iter, scope if i == 0 else node)      # the first iterable is read in the enclosing scope
                for t in ast.walk(g.target):
                    owner[id(t)] = node
                    if isinstance(t, ast.Name):
                        bind(node, t.id, t.lineno)
                    else:
                        for ch in ast.iter_child_nodes(t):
                            walk(ch, node)
                for c in g.ifs:
                    walk(c, node)
            for part in ([node.key, node.value] if kind == "DictComp" else [node.elt]):
                walk(part, node)
            return
        if kind == "Global":
            table[scope]["globals"].update(node.names)
            return
        if kind == "Nonlocal":
            table[scope]["nonlocals"].update(node.names)
            return
        if kind in ("Import", "ImportFrom"):
            for al in node.names:
                if al.name != "*":
                    bind(scope, (al.asname or al.name).split(".")[0], node.lineno)
            return
        if kind == "Name":
            if isinstance(node.ctx, ast.Store):
                bind(scope, node.id, node.lineno)
            return
        if kind == "NamedExpr":
            if isinstance(node.target, ast.Name):
                bind(non_comp(scope), node.target.id, node.target.lineno)
                owner[id(node.target)] = scope
            walk(node.value, scope)
            return
        if kind == "AnnAssign":
            walk(node.target, scope)
            if node.value is not None:
                walk(node.value, scope)
            return
        if kind == "AugAssign":                 # it reads its target first, then binds it
            walk(node.value, scope)
            if isinstance(node.target, ast.Name):
                owner[id(node.target)] = scope
                bind(scope, node.target.id, node.target.lineno)
            else:
                walk(node.target, scope)
            return
        if kind == "ExceptHandler" and node.name:
            bind(scope, node.name, node.lineno)
        if kind in ("MatchAs", "MatchStar") and getattr(node, "name", None):
            bind(scope, node.name, node.lineno)
        if kind == "MatchMapping" and getattr(node, "rest", None):
            bind(scope, node.rest, node.lineno)
        for ch in ast.iter_child_nodes(node):
            walk(ch, scope)

    new(tree, None)
    for st in tree.body:
        walk(st, tree)
    return table, owner


def _dynamic_module_bindings(tree) -> bool:
    """True where the file binds names in a way a reading cannot follow: exec(...), or a write through globals() or
    vars() (globals()[k] = ..., globals().update(...), globals().setdefault(...))."""
    import ast
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Name) and f.id == "exec":
                return True
            if (isinstance(f, ast.Attribute) and f.attr in ("update", "setdefault", "__setitem__")
                    and isinstance(f.value, ast.Call) and getattr(f.value.func, "id", None) in ("globals", "vars")):
                return True
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                if (isinstance(t, ast.Subscript) and isinstance(t.value, ast.Call)
                        and getattr(t.value.func, "id", None) in ("globals", "vars")):
                    return True
    return False


def _timeline(tree, table, owner):
    """Python's evaluation order of the code that runs as the module runs -- module statements, the bodies of classes
    defined there and of their comprehensions (not function, lambda or generator-expression bodies, which run when they
    are called or consumed): ({id(read node): time}, {(id(scope), name): [(time, line), ...]} of the bindings,
    {function name: [(time, line, call node), ...]} of the calls by name, {id(augmented target): the time of its
    own binding}, [the times of the star imports]). Within a statement: an assignment's value
    before its targets, a with item's expression before its `as` target and both before the body, a for's iterable
    before its target, a walrus's value before its target, a call's function and arguments before the call, a
    comprehension's first iterable, then its targets and conditions, then its element; left to right otherwise."""
    import ast
    t = [0]
    reads, binds, calls, aug_bind, stars = {}, {}, {}, {}, []

    def tick():
        t[0] += 1
        return t[0]

    def non_comp(scope):
        while type(scope).__name__ in _COMPS:
            scope = table[scope]["parent"]
        return scope

    def bind(scope, name, line):
        tm = tick()
        binds.setdefault((id(scope), name), []).append((tm, line))
        return tm

    def target(e, scope):
        if isinstance(e, ast.Name):
            bind(scope, e.id, e.lineno)
        elif isinstance(e, (ast.Tuple, ast.List)):
            for x in e.elts:
                target(x, scope)
        elif isinstance(e, ast.Starred):
            target(e.value, scope)
        elif isinstance(e, ast.Attribute):
            expr(e.value, scope)
        elif isinstance(e, ast.Subscript):
            expr(e.value, scope)
            expr(e.slice, scope)

    def comp(e, scope):
        cs = e if e in table else scope
        for i, g in enumerate(e.generators):
            expr(g.iter, scope if i == 0 else cs)
            target(g.target, cs)
            for c in g.ifs:
                expr(c, cs)
        for part in ([e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]):
            expr(part, cs)

    def expr(e, scope):
        if e is None:
            return
        if isinstance(e, ast.Name):
            if isinstance(e.ctx, ast.Load):
                reads[id(e)] = tick()
            return
        if isinstance(e, ast.NamedExpr):
            expr(e.value, scope)
            if isinstance(e.target, ast.Name):
                bind(non_comp(scope), e.target.id, e.target.lineno)
            return
        if isinstance(e, ast.Lambda):
            for d in list(e.args.defaults) + [x for x in e.args.kw_defaults if x is not None]:
                expr(d, scope)
            return                                               # its body runs when it is called
        if isinstance(e, ast.GeneratorExp):
            expr(e.generators[0].iter, scope)
            return                                               # the rest runs when it is consumed
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.DictComp)):
            comp(e, scope)
            return
        if isinstance(e, ast.IfExp):
            expr(e.test, scope)
            expr(e.body, scope)
            expr(e.orelse, scope)
            return
        if isinstance(e, ast.Dict):
            for k, v in zip(e.keys, e.values):
                expr(k, scope)
                expr(v, scope)
            return
        if isinstance(e, ast.Call):
            expr(e.func, scope)
            for a in e.args:
                expr(a, scope)
            for k in e.keywords:
                expr(k.value, scope)
            if isinstance(e.func, ast.Name):
                calls.setdefault(e.func.id, []).append((tick(), e.lineno, e))
            return
        for ch in ast.iter_child_nodes(e):
            if isinstance(ch, ast.expr):
                expr(ch, scope)
            elif isinstance(ch, (ast.keyword, ast.comprehension, ast.arguments)):
                for g in ast.iter_child_nodes(ch):
                    if isinstance(g, ast.expr):
                        expr(g, scope)

    def stmts(body, scope):
        for s in body:
            stmt(s, scope)

    def stmt(s, scope):
        kind = type(s).__name__
        if kind in ("FunctionDef", "AsyncFunctionDef"):
            for d in s.decorator_list:
                expr(d, scope)
            for d in list(s.args.defaults) + [x for x in s.args.kw_defaults if x is not None]:
                expr(d, scope)
            for d in s.decorator_list:                           # a decorator is called as the definition ends
                if isinstance(d, ast.Name):
                    calls.setdefault(d.id, []).append((tick(), d.lineno, d))
            bind(scope, s.name, s.lineno)
            return
        if kind == "ClassDef":
            for x in list(s.decorator_list) + list(s.bases) + [k.value for k in s.keywords]:
                expr(x, scope)
            cs = s if s in table else None
            if cs is not None:
                for implicit in ("__module__", "__qualname__"):
                    bind(cs, implicit, s.lineno)
                stmts(s.body, cs)
            for d in s.decorator_list:
                if isinstance(d, ast.Name):
                    calls.setdefault(d.id, []).append((tick(), d.lineno, d))
            bind(scope, s.name, s.lineno)
            return
        if kind == "Assign":
            expr(s.value, scope)
            for tg in s.targets:
                target(tg, scope)
            return
        if kind == "AnnAssign":
            if s.value is not None:
                expr(s.value, scope)
                target(s.target, scope)
            return
        if kind == "AugAssign":
            if isinstance(s.target, ast.Name):
                reads[id(s.target)] = tick()                     # it reads its target first
            else:
                target(s.target, scope)
            expr(s.value, scope)
            if isinstance(s.target, ast.Name):
                aug_bind[id(s.target)] = bind(scope, s.target.id, s.target.lineno)
            return
        if kind in ("For", "AsyncFor"):
            expr(s.iter, scope)
            target(s.target, scope)
            stmts(s.body, scope)
            stmts(s.orelse, scope)
            return
        if kind in ("While", "If"):
            expr(s.test, scope)
            stmts(s.body, scope)
            stmts(s.orelse, scope)
            return
        if kind in ("With", "AsyncWith"):
            for it in s.items:
                expr(it.context_expr, scope)
                if it.optional_vars is not None:
                    target(it.optional_vars, scope)
            stmts(s.body, scope)
            return
        if kind in ("Try", "TryStar"):
            stmts(s.body, scope)
            for h in s.handlers:
                expr(h.type, scope)
                if h.name:
                    bind(scope, h.name, h.lineno)
                stmts(h.body, scope)
            stmts(s.orelse, scope)
            stmts(s.finalbody, scope)
            return
        if kind in ("Import", "ImportFrom"):
            for al in s.names:
                if al.name != "*":
                    bind(scope, (al.asname or al.name).split(".")[0], s.lineno)
                else:
                    stars.append(tick())                         # it may bind any name, from here on
            return
        if kind == "Match":
            expr(s.subject, scope)
            for case in s.cases:
                for p in ast.walk(case.pattern):
                    if type(p).__name__ == "MatchValue":
                        expr(p.value, scope)
                    if type(p).__name__ in ("MatchAs", "MatchStar") and getattr(p, "name", None):
                        bind(scope, p.name, p.lineno)
                    if type(p).__name__ == "MatchMapping" and getattr(p, "rest", None):
                        bind(scope, p.rest, p.lineno)
                expr(case.guard, scope)
                stmts(case.body, scope)
            return
        if kind == "Delete":
            for tg in s.targets:
                if not isinstance(tg, ast.Name):
                    target(tg, scope)
            return
        for ch in ast.iter_child_nodes(s):                        # Expr, Return, Raise, Assert, ...
            if isinstance(ch, ast.expr):
                expr(ch, scope)

    stmts(tree.body, tree)
    return reads, binds, calls, aug_bind, stars


def unbound_reads(script: str, first: int, last: int) -> list:
    """[(line, name, bound later at (a line, or None), (the function, the line of its first call) or None, caught)]:
    every name the code on lines `first`..`last` of `script` reads that nothing binds before the read runs -- in no
    scope Python looks the name up in, and no builtin. Order is Python's evaluation order (_timeline), within a line
    and a statement too. Code that runs as the module runs is read in that order; a function, lambda or
    generator-expression body runs later: a read in a module-level function that no branch separates from its entry
    runs at the first call of the function by name in that order, from a call site that no branch separates from the
    module's top level (_call_reached; one inside a try whose handler catches NameError does not count: the run goes
    on past it); a call site in a loop that binds the name reaches that binding, as a read in such a loop does; and
    every other deferred read counts every binding of the module. A read in a loop that also binds the name counts as
    bound (an earlier pass may have bound it). Implicit names count:
    builtins, the module's dunders, a class body's __module__ and __qualname__, __class__ in a function defined in a
    class. A star import, or a binding no reading can follow (exec, a write through globals(), a name a function
    declares global), leaves the names it could bind unnamed. `caught`: the read sits in a try whose handler catches
    the NameError and lets the run go on."""
    import ast
    import builtins
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return []
    if _dynamic_module_bindings(tree):
        return []
    table, owner = _scope_table(tree)
    reads, binds, calls, aug_bind, star_times = _timeline(tree, table, owner)
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[id(ch)] = node
    known = set(dir(builtins)) | _MODULE_DUNDERS
    stars = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)]
    via_global = set()
    for sc, info in table.items():
        if sc is not tree:
            via_global |= info["globals"] & set(info["binds"])
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.AsyncFor, ast.While))]
    fn_kinds = ("FunctionDef", "AsyncFunctionDef", "Lambda")
    aug = {id(n.target) for n in ast.walk(tree) if isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name)}

    def up_to(node, stop):
        """The ancestors of `node` up to (not including) `stop`."""
        cur = node
        while id(cur) in parent and parent[id(cur)] is not stop:
            cur = parent[id(cur)]
            yield cur

    def catching_try_between(node, stop) -> bool:
        cur = node
        while id(cur) in parent:
            up = parent[id(cur)]
            if up is stop or type(up).__name__ in fn_kinds + ("ClassDef",):
                return False
            if type(up).__name__ in ("Try", "TryStar") and cur in up.body and any(
                    _catches_name_error(h) for h in up.handlers):
                return True
            cur = up
        return False

    def branch_free(node, fn) -> bool:
        """No branch between the read and its function's entry (_branch_free_loads' rule): no if or conditional
        expression arm, no except or else arm, no match arm, no later operand of an and/or, no nested function,
        lambda, class or generator expression; loop bodies count as reached."""
        cur = node
        while id(cur) in parent and cur is not fn:
            up = parent[id(cur)]
            if up is fn:
                return True
            k = type(up).__name__
            if k in fn_kinds + ("ClassDef", "GeneratorExp"):
                return False
            if (k == "If" and cur is not up.test) or (k == "IfExp" and cur is not up.test):
                return False
            if k == "ExceptHandler" or (k in ("Try", "TryStar") and cur in up.orelse) or k in ("Match", "match_case"):
                return False
            if k == "BoolOp" and up.values and cur is not up.values[0]:
                return False
            cur = up
        return cur is fn

    first_call = {}                              # function name -> (time, line, call node) of its first call
    for fname, evs in calls.items():
        ok = [(tm, ln, node) for tm, ln, node in evs
              if not catching_try_between(node, tree) and _call_reached(node, parent)]
        if ok:
            first_call[fname] = min(ok, key=lambda e: e[0])
    mod_key = id(tree)
    out, said = [], set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and (isinstance(node.ctx, ast.Load) or id(node) in aug)):
            continue
        if id(node) not in owner or not first <= node.lineno <= last or (node.lineno, node.id) in said:
            continue
        name, sc = node.id, owner[id(node)]
        if name in known:
            continue
        # the scopes Python looks the name up in, innermost first; whether the read runs as the module runs. A class
        # body is seen only by code directly in it; a function defined in a class has the implicit __class__
        bound, to_module, deferred, fns, cur, passed = False, False, False, [], sc, False
        while cur is not tree:
            info, kind = table[cur], type(cur).__name__
            if kind in _COMPS or kind == "Lambda":
                if name in info["binds"]:
                    bound = True
                    break
                deferred = deferred or kind in ("GeneratorExp", "Lambda")
                passed = True
            elif kind in ("FunctionDef", "AsyncFunctionDef"):
                deferred = True
                fns.append(cur)
                if name in info["globals"]:
                    to_module = True
                    break
                if name in info["binds"] or name in info["nonlocals"]:
                    bound = True                     # its own (an UnboundLocalError is the other finding's)
                    break
                passed = True
            elif kind == "ClassDef":
                if not passed:                               # read directly in the class body
                    if name in ("__module__", "__qualname__"):
                        bound = True
                        break
                    tm = reads.get(id(node))
                    cevs = binds.get((id(cur), name), [])
                    if (tm is not None and any(b < tm for b, _ln in cevs)) or (tm is None and cevs):
                        bound = True
                        break
                elif name == "__class__" and fns and table[fns[-1]]["parent"] is cur:
                    bound = True
                    break
            cur = info["parent"]
        if bound or name in via_global:
            continue
        evs = sorted(binds.get((mod_key, name), []))
        if id(node) in aug:                                       # an augmented assignment binds after its own read
            evs = [e for e in evs if e[0] != aug_bind.get(id(node))]
        run, at = None, None
        if not deferred:                                          # runs as the module runs, in evaluation order
            at = reads.get(id(node))
            if at is None:
                continue
            if any(st < at for st in star_times) or any(b < at for b, _ln in evs):
                continue
            span = [lp for lp in loops if lp.lineno <= node.lineno <= getattr(lp, "end_lineno", lp.lineno)]
            if any(lp.lineno <= ln <= getattr(lp, "end_lineno", lp.lineno) for lp in span for _b, ln in evs):
                continue
        else:
            if stars:
                continue
            top = fns[-1] if fns else None
            while top is not None and table[top]["parent"] is not tree:
                top = table[top]["parent"]
            fc = (first_call.get(top.name) if top is not None and type(top).__name__ in ("FunctionDef",
                                                                                         "AsyncFunctionDef")
                  and table[top]["parent"] is tree else None)
            if fc is None or not branch_free(node, top):          # it runs at a time this reading does not follow
                if evs:
                    continue
            else:
                at = fc[0]
                run = (top.name, fc[1])
                if any(b < at for b, _ln in evs):
                    continue
                # a call site in a loop that binds the name reaches that binding, as a read in such a loop does
                cl = fc[2].lineno
                if any(lp.lineno <= cl <= getattr(lp, "end_lineno", lp.lineno)
                       and any(lp.lineno <= ln <= getattr(lp, "end_lineno", lp.lineno) for _b, ln in evs)
                       for lp in loops):
                    continue
        later = next((ln for b, ln in evs if at is not None and b > at), None)
        said.add((node.lineno, name))
        out.append((node.lineno, name, later, run, _caught_read(node, parent, fn_kinds)))
    return sorted(out)


def _call_reached(node, parent) -> bool:
    """No branch separates a call site from the module's top level (the mathematical review of batch 12, confirmation on
    c49da2bd: a first call on a branch not taken named code that runs): no if arm or conditional expression arm, no
    except or else arm of a try, no match arm or guard, no later operand of an and/or, no assert message, no
    comprehension element or later generator filtered by an if. Loop bodies count as reached, as for every read; the
    calls this is asked about run as the module runs (_timeline), so a class body, a decorator and a default count as
    reached too."""
    cur = node
    while id(cur) in parent:
        up = parent[id(cur)]
        k = type(up).__name__
        if (k == "If" and cur is not up.test) or (k == "IfExp" and cur is not up.test):
            return False
        if k == "ExceptHandler" or (k in ("Try", "TryStar") and cur in up.orelse):
            return False
        if k in ("match_case",) or (k == "Match" and cur is not up.subject):
            return False
        if k == "BoolOp" and up.values and cur is not up.values[0]:
            return False
        if k == "Assert" and cur is up.msg:
            return False
        if k in _COMPS:
            gens = list(up.generators)
            idx = next((i for i, g in enumerate(gens) if g is cur), None)
            if (idx is None and any(g.ifs for g in gens)) or (idx is not None and any(g.ifs for g in gens[:idx])):
                return False
        cur = up
    return True


def _caught_read(node, parent, fn_kinds) -> bool:
    """The read sits in a try (within its own function, or at module level) whose handler catches the NameError."""
    cur = node
    while id(cur) in parent:
        up = parent[id(cur)]
        if type(up).__name__ in fn_kinds + ("ClassDef",):
            return False
        if type(up).__name__ in ("Try", "TryStar") and cur in up.body and any(
                _catches_name_error(h) for h in up.handlers):
            return True
        cur = up
    return False


def contract_modules(served: str) -> list:
    """The modules a served Python contract imports from, in its order (`import M`, `from M import ...`; a relative
    import left out): where the hole check looks for a name the code reads unbound."""
    import ast
    try:
        tree = ast.parse(_parseable(served))
    except SyntaxError:
        return []
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [al.name for al in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            mods.append(n.module)
    return list(dict.fromkeys(mods))


def _catches_import_error(handler) -> bool:
    """Whether an except clause catches an ImportError: bare, or naming ImportError, ModuleNotFoundError, Exception or
    BaseException (alone or in a tuple)."""
    import ast
    t = handler.type
    if t is None:
        return True
    names = [e for e in (t.elts if isinstance(t, ast.Tuple) else [t])]
    return any((isinstance(e, ast.Name) and e.id in ("ImportError", "ModuleNotFoundError", "Exception",
                                                     "BaseException"))
               or (isinstance(e, ast.Attribute) and e.attr in ("ImportError", "ModuleNotFoundError"))
               for e in names)


def _suppresses_import_error(item) -> bool:
    """Whether a with item is contextlib.suppress(...) of an ImportError (ImportError, ModuleNotFoundError, Exception or
    BaseException among its arguments)."""
    import ast
    c = item.context_expr
    f = c.func if isinstance(c, ast.Call) else None
    if not ((isinstance(f, ast.Attribute) and f.attr == "suppress") or (isinstance(f, ast.Name) and f.id == "suppress")):
        return False
    return any((isinstance(a, ast.Name) and a.id in ("ImportError", "ModuleNotFoundError", "Exception", "BaseException"))
               or (isinstance(a, ast.Attribute) and a.attr in ("ImportError", "ModuleNotFoundError")) for a in c.args)


def _run_in(body) -> set:
    """The ids of the nodes a block runs when it runs: its statements' nodes, not the bodies of the functions and classes
    it defines (those run when called, outside the block)."""
    import ast
    out, todo = set(), list(body)
    while todo:
        n = todo.pop()
        out.add(id(n))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        todo.extend(ast.iter_child_nodes(n))
    return out


def hole_imports(script: str, first: int, last: int) -> list:
    """Every import statement on lines first..last (1-based) as [(line, statement text, module, name or None)]: `import
    M` and `import M as x` give (M, None), `from M import N` gives (M, N) per name, `from M import *` gives (M, None). A
    relative import is left out (it resolves against a package, not the interpreter's path), and so is an import a
    block written for it to fail runs: in the body of a try (or try/except*) whose handler catches the ImportError, or
    under contextlib.suppress of it; an import in a function defined there runs when the function is called, outside
    that protection, and is read."""
    import ast
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return []
    caught = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Try, getattr(ast, "TryStar", ast.Try))) and any(
                _catches_import_error(h) for h in n.handlers):
            caught |= _run_in(n.body)
        elif isinstance(n, (ast.With, ast.AsyncWith)) and any(_suppresses_import_error(it) for it in n.items):
            caught |= _run_in(n.body)
    lines = script.splitlines()
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, (ast.Import, ast.ImportFrom)) or not first <= n.lineno <= last or id(n) in caught:
            continue
        text = " ".join(ln.strip() for ln in lines[n.lineno - 1:(getattr(n, "end_lineno", None) or n.lineno)])
        if isinstance(n, ast.Import):
            out += [(n.lineno, text, al.name, None) for al in n.names]
        elif n.module and not n.level:
            out += [(n.lineno, text, n.module, None if al.name == "*" else al.name) for al in n.names]
    return sorted(out, key=lambda q: (q[0], q[1], q[2], q[3] or ""))


def _unbound_text(line: int, name: str, later, run, caught: bool, binds_it: list, more=()) -> str:
    where = f" when line {run[1]} first calls {run[0]}()" if run else ""
    also = f" (and the same way at line{'s' if len(more) > 1 else ''} {', '.join(map(str, more))})" if more else ""
    head = (f"your code reads {name} at line {line}{also}, and {name} is bound only after that read runs{where} (line "
            f"{later})" if later is not None else
            f"your code reads {name} at line {line}{also}, and nothing binds {name} before that read runs{where}, in "
            f"any scope Python looks the name up in, and it is no builtin")
    tail = (", inside a try whose handler catches the NameError, so that block fails there and the run goes on "
            "without what it makes." if caught else ": if that read runs, it stops on a NameError.")
    fix = ""
    if binds_it:
        fix = " " + " or ".join(f"`{imp}`" for imp in binds_it) + " binds it (" + (
            "the module" if len(binds_it) == 1 else "each module") + " this contract imports from)."
    return head + tail + fix


def _cc_code(text: str) -> str:
    """C++ text with its comments and its string and character literals blanked, every newline kept: braces and names
    are then read from code alone, at the lines they stand on."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
            out.append("".join(ch if ch == "\n" else " " for ch in text[i:j]))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _cc_free(name: str):
    """The pattern of `name` as a free identifier of C++ code: not a member (after . or ->) and not a qualified name's
    last part (after ::)."""
    import re
    return re.compile(rf"(?<![\w.:])(?<!->){re.escape(name)}(?!\w)")


def cc_scope_findings(script: str, served: str, k: int, first: int, last: int) -> list:
    """A NAME A HOLE OF A C++ PROGRAM MUST LEAVE, WHICH ITS CODE DOES NOT HOLD AT THE HOLE'S OWN LEVEL (the C++ form
    of "a name the hole must leave set that nothing sets"). Measured on coupled runs with a deal.II side: the code
    of the hole that declares the coefficient and the source was written as one { } block in 32 of 44 recorded fills
    (the first fill of every run of four sets of runs); a name declared inside braces ends at the closing brace, and
    the build stopped lines later, at the first served line that reads it, on "was not declared in this scope" (29 of
    the 32 confirmed by the next build, none contradicted). The hole's own statement says so in words; this names it
    at the fill.
    The rule reads no declaration syntax: a name of the hole's leave set that no served line before the hole holds as
    a free identifier (so the served lines cannot have declared it: C++ declares before it reads) and that the hole's
    code holds at no place outside braces of its own cannot be declared at the hole's level. Held inside such
    braces, it is named, with the first served line after the hole that reads it where one does; held nowhere,
    it is named only where a served line after the hole reads it (a later hole of the agent's may read a name
    of its own choosing). A name the code holds outside its braces in any form draws no finding: the compiler
    judges that."""
    try:
        hm = hole_map(served, True)
        leave = list(hm[k - 1]["leave_set"]) if 0 < k <= len(hm) else []
    except Exception:                                       # noqa: BLE001
        return []
    lines = _cc_code(script).split("\n")
    if not leave or not (0 < first <= last <= len(lines)):
        return []
    before, body, after = lines[:first - 1], lines[first - 1:last], lines[last:]
    inside, outside, depth = {n: [] for n in leave}, {n: [] for n in leave}, 0
    pats = {n: _cc_free(n) for n in leave}
    for i, ln in enumerate(body):
        pos = 0
        for j, ch in enumerate(ln + "\n"):
            if ch in "{}\n":
                seg = ln[pos:j]
                for n, pat in pats.items():
                    if pat.search(seg):
                        (inside if depth > 0 else outside)[n].append(first + i)
                pos = j + 1
                depth += 1 if ch == "{" else -1 if ch == "}" else 0
    out, braced, absent = [], [], []
    for n in leave:
        if outside[n] or any(pats[n].search(ln) for ln in before):
            continue
        read = next((last + 1 + i for i, ln in enumerate(after) if pats[n].search(ln)), None)
        if inside[n]:
            braced.append((n, read, inside[n][0]))          # in braces of its own: gone at their end, whoever reads it
        elif read is not None:
            absent.append((n, read))                        # not there, and a served line reads it
    if braced:
        names = " and ".join(n for n, _r, _l in braced)
        read = min(((r, n) for n, r, _l in braced if r is not None), default=None)
        out.append(f"hole {k} must leave {names} declared at the hole's own level, and your code holds "
                   f"{'them' if len(braced) > 1 else 'it'} only inside braces of its own (line "
                   f"{min(l for _n, _r, l in braced)}): a name declared inside a {{ }} block ends at the block's "
                   f"closing brace, so the build stops at the first line after the hole that reads it"
                   + (f" (line {read[0]} reads {read[1]})" if read else "")
                   + " on \"was not declared in this scope\". Write the declarations with no braces of your own "
                     "around them.")
    for n, read in absent:
        out.append(f"hole {k} must leave {n} declared, and your code holds no name {n}: line {read}, after the "
                   f"hole, reads it, so the build stops there on \"was not declared in this scope\". Declare {n} "
                   f"in this hole's code, at the hole's own level.")
    return out


def hole_code_findings(script: str, served: str, k: int, first: int, last: int, cc: bool = False,
                       resolve=None, importable=None) -> list:
    """What a filled hole's code will stop on at run time, read without running anything (Python only):
    a name the hole must leave set that nothing in the file sets (a NameError where the served lines
    read it), a name the code assigns inside a function that a line of the same function reads
    before any assignment (assigning it makes it local to the whole function: an UnboundLocalError),
    and a name the code reads that nothing binds before the read runs (unbound_reads: a NameError).
    `first`, `last` are the 1-based lines of the hole's code in `script`. `resolve(names, modules)`, where
    given, returns {name: [modules among `modules` that have it]}, read in the code's own interpreter: the
    finding then names the import that binds it, from the modules the served contract imports from.
    Findings, never a refusal: a name made in some way this reading cannot see would be named wrongly, so a
    file that binds names through exec or globals() gets no finding of the third kind. `importable([(module, name or
    None), ...])`, where given, returns {(module, name): what Python raises} for the imports that do not resolve in the
    code's own interpreter (hole_imports reads them on the hole's lines): each is named with what Python raises.
    A C++ program's hole is read for one thing, its own form of the first (cc_scope_findings): a name the hole
    must leave that its code does not hold at the hole's own level."""
    if cc:
        return cc_scope_findings(script, served, k, first, last)
    import ast
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return []
    out = []
    try:
        hm = hole_map(served, cc)
        leave = hm[k - 1]["leave_set"] if 0 < k <= len(hm) else []
    except Exception:                                       # noqa: BLE001
        leave = []
    # the function that holds the hole's code (None: the module)
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
           and n.lineno <= first and (getattr(n, "end_lineno", None) or 0) >= last]
    fn = max(fns, key=lambda n: n.lineno) if fns else None
    mod_stores, _ml, _md = _scope_names(tree)
    # a name a function declares global and assigns is a module name too (measured: a hole that set
    # its names inside a function of its own under `global mp, nid, ...` ran, and was named without this)
    for _f in ast.walk(tree):
        if isinstance(_f, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _st, _lo, _de = _scope_names(_f)
            for _n in _de & set(_st):
                mod_stores.setdefault(_n, []).extend(_st[_n])
    star = any(isinstance(n, ast.ImportFrom) and any(al.name == "*" for al in n.names) for n in ast.walk(tree))
    scope = fn if fn is not None else tree
    caught: set = set()
    sure = _branch_free_loads(scope, tree, caught)
    if not star:
        here = _scope_names(fn)[0] if fn is not None else mod_stores
        for n in leave:
            # only where a served line after the hole reads it on every run of the scope: a read on one
            # branch (the other role's lines) may never run (measured: 45 holes of 154 files that ran to
            # their export were named without this)
            _after = sorted(ln for ln, x in sure if x == n and ln > last)
            _in_try = sorted(ln for ln, x in caught if x == n and ln > last)
            if not _after and _in_try and n not in here and n not in mod_stores:
                out.append(f"hole {k} must leave {n} set, and nothing "
                           + (f"in {fn.name}() or at the top of the file" if fn is not None else "at the top of the file")
                           + f" sets it: line {_in_try[0]}, after the hole, reads it inside a try whose handler "
                             f"catches the NameError, so that block fails there and the run goes on without what "
                             f"it makes. Set {n} in this hole's code"
                           + (f", in {fn.name}() itself." if fn is not None else "."))
                continue
            if not _after:
                continue
            if n not in here and n not in mod_stores:
                out.append(f"hole {k} must leave {n} set, and nothing "
                           + (f"in {fn.name}() or at the top of the file" if fn is not None else "at the top of the file")
                           + f" sets it: line {_after[0]}, after the hole, reads it with no branch before it, so "
                             f"unless the run leaves earlier it stops there on a NameError. Set {n} in this hole's code"
                           + (f", in {fn.name}() itself (a name set inside a function of your own is not "
                              f"seen there)." if fn is not None else "."))
    if fn is not None:
        stores, loads, declared = _scope_names(fn)
        for nm in sorted(set(stores) - declared):
            first_store = min(stores[nm])
            early = sorted(ln for ln, x in loads if x == nm and ln < first_store and (ln, x) in sure)
            if not early:
                continue
            read_here = [ln for ln in early if first <= ln <= last]
            if read_here:
                out.append(f"your code reads {nm} at line {read_here[0]}, with no branch before it, and "
                           f"{fn.name}() assigns {nm} only at line {first_store}: an assignment anywhere in a "
                           f"function makes the name local to all of it, so unless the run leaves earlier that read "
                           f"stops it on an UnboundLocalError. Set {nm} in your code before line {read_here[0]}.")
            elif any(first <= ln <= last for ln in stores[nm]):
                out.append(f"your code assigns {nm} inside {fn.name}(), which makes {nm} local to the whole "
                           f"function, and line {early[0]} of the file reads it before any assignment there, with "
                           f"no branch before it: unless the run leaves earlier it stops there on an "
                           f"UnboundLocalError. Give your variable another name.")
    # A NAME THE CODE READS THAT NOTHING BINDS BEFORE THE READ RUNS (development round 2), with the import that binds
    # it where a module the served contract imports from has it
    reads = unbound_reads(script, first, last)
    found: dict = {}
    if reads and resolve is not None:
        try:
            found = resolve(sorted({r[1] for r in reads}), contract_modules(served)) or {}
        except Exception:                                       # noqa: BLE001 -- the finding stands without it
            found = {}
    groups: dict = {}                                   # one finding per name read the same way, at its first line
    for line, name, later, run, caught in reads:
        groups.setdefault((name, later, run, caught), []).append(line)
    for (name, later, run, caught), lines in sorted(groups.items(), key=lambda kv: min(kv[1])):
        mods = [m for m in (found.get(name) or []) if isinstance(m, str)]
        binds_it = [f"import {name}" if m.split(".")[0] == name else f"from {m} import {name}" for m in mods]
        out.append(_unbound_text(min(lines), name, later, run, caught, list(dict.fromkeys(binds_it)),
                                 sorted(set(lines) - {min(lines)})))
    # AN IMPORT THAT DOES NOT RESOLVE WHERE THE SIDE RUNS (development round 3: abs from ufl, SpatialCoordinate from
    # dune.ufl, Variable from ufl, `import dolfinx` in a DUNE hole, TrialFunction, TestFunction and condense from
    # ngsolve; each cost a run): read in the code's own interpreter, in the side's folder, and named with what Python
    # raises at that line
    return out + hole_import_findings(script, [(first, last)], importable)


def hole_import_findings(script: str, spans, importable) -> list:
    """The imports on the hole lines `spans` [(first, last), ...] (1-based, hole_imports) that do not resolve in the
    side's own interpreter (`importable`, as hole_code_findings takes it), each named with what Python raises at its
    line. The one reading of fill_hole's import check and of the write check of a served contract's holes (development
    round 4, 20 Nov 2026: an import added by edit_file was read by nothing until it raised, C9 s5's
    `from ngsolve import MakeStructured2DMesh`). [] where no import fails or nothing can be read."""
    imps = sorted({q for a, b in spans for q in hole_imports(script, a, b)},
                  key=lambda q: (q[0], q[1], q[2], q[3] or ""))
    if not imps or importable is None:
        return []
    try:
        bad = importable(sorted({(m, nm) for _, _, m, nm in imps}, key=lambda q: (q[0], q[1] or ""))) or {}
    except Exception:                                           # noqa: BLE001 -- no reading, no finding
        bad = {}
    out = []
    for line, text, m, nm in imps:
        why = bad.get((m, nm))
        if why:
            out.append(f"your code imports {nm + ' from ' + m if nm else m} at line {line} (`{text[:120]}`), and in "
                       f"this side's interpreter that import raises {why}: if that line runs, it stops there.")
    return out


def coefficient_vector_writes(script: str, first: int, last: int) -> list:
    """Values AT POINTS written into a GridFunction's coefficient vector on lines first..last (1-based) with no
    from_values(<it>, ...) after them on those lines: [(line, name)], read without running anything
    (_coefficient_writes has which dofs each write fills)."""
    return [(ln, g) for ln, g, _ in _coefficient_writes(script, first, last)]


# A solve or a product turns values into coefficients: a value that comes out of one is not a value at points.
_SOLVE_OR_PRODUCT = re.compile(r"solve|^(dot|matmul|lstsq|inv|pinv|cgs?|l?gmres|bicg(stab)?|minres|qmr|gcrotmk|tfqmr)$",
                               re.I)
# The served NGSolve contracts' functions of points (each states "a function of points (NumPy arrays x, y)").
_POINT_FUNCTIONS = ("lagrange_nodes", "F_SRC", "B_SRC")


def _coefficient_writes(script: str, first: int, last: int) -> list:
    """[(line, name, dofs)] of coefficient_vector_writes, dofs "vertices" where the write's index is a dof number of
    a mesh vertex (fes.GetDofNrs of a vertex: the vertex dofs alone) and "every" otherwise.

    A write is `<g>.vec[...] = <value>`, `<g>.vec.FV().NumPy()[...] = <value>` or `<g>.vec.data = <value>`, <g> a name
    the file binds to a GridFunction(...) call. It is named only where its value is computed from points, read through
    the file's own bindings: the points lagrange_nodes(fes) returns, a mesh vertex's .point, a function called on them,
    or a served function of points (F_SRC, B_SRC); the value keeps that through indexing, arithmetic and conversions,
    and loses it at a solve or a product (@, dot, a *solve*, a Krylov method), whose result is coefficients. A value
    from a solve, a file or another vector is coefficients the caller chose and is not named (the mathematical review
    of 13A: a coefficient vector from scipy's spsolve, or one loaded from a file, is correct code); nor is zero, nor
    anything reading a vector or a matrix (.vec, .mat, .data, Inverse, CreateVector). A nonzero number written into
    every coefficient (<g>.vec[:] = c) is the value at every point of a constant, and is named too. A name stands for
    the binding that reaches it in the file's order: its last assignment above the line that reads it (a loop or
    comprehension target, a with-target, a tuple's element), with every in-place update of it after that (x[i] = ...,
    x += ...), so a name the file reuses is read as it is where it is used. Whether a write of point values is a defect
    depends on the space: NGSolve's H1 basis above degree 1 is hierarchical (the caller decides)."""
    import ast
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return []
    gfs, sets, ups = set(), {}, {}

    def bind(target, value, line, inline=False):
        """target = value on `line`: a name, each name of a tuple, the container of a subscript or an attribute (an
        update of it). `inline`: a comprehension's target, read on its own line."""
        if isinstance(target, (ast.Tuple, ast.List)):
            lagrange = isinstance(value, ast.Call) and _callee(value) == "lagrange_nodes"
            for k, e in enumerate(target.elts):                 # lagrange_nodes: (dofs, points), dofs not points
                bind(e, ast.Constant(None) if lagrange and k == 0 else value, line, inline)
        elif isinstance(target, ast.Starred):
            bind(target.value, value, line, inline)
        elif isinstance(target, ast.Name):
            sets.setdefault(target.id, []).append((line, inline, value))
        elif isinstance(target, (ast.Subscript, ast.Attribute)):
            b = target.value
            while isinstance(b, (ast.Subscript, ast.Attribute)):
                b = b.value
            if isinstance(b, ast.Name):
                ups.setdefault(b.id, []).append((line, value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                bind(t, n.value, n.lineno)
                f = n.value.func if isinstance(n.value, ast.Call) else None
                if isinstance(t, ast.Name) and ((isinstance(f, ast.Name) and f.id == "GridFunction") or (
                        isinstance(f, ast.Attribute) and f.attr == "GridFunction")):
                    gfs.add(t.id)
        elif isinstance(n, ast.AugAssign):
            b = n.target
            while isinstance(b, (ast.Subscript, ast.Attribute)):
                b = b.value
            if isinstance(b, ast.Name):
                ups.setdefault(b.id, []).append((n.lineno, n.value))
        elif isinstance(n, ast.AnnAssign) and n.value is not None:
            bind(n.target, n.value, n.lineno)
        elif isinstance(n, (ast.For, ast.AsyncFor)):
            bind(n.target, n.iter, n.lineno)
        elif isinstance(n, ast.comprehension):
            bind(n.target, n.iter, n.target.lineno, inline=True)
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for it in n.items:
                if it.optional_vars is not None:
                    bind(it.optional_vars, it.context_expr, n.lineno)
        elif isinstance(n, ast.NamedExpr):
            bind(n.target, n.value, n.lineno)

    def reaching(name, line):
        """[(line, value)]: the last assignment of `name` above `line`, and its in-place updates since."""
        s = [(ln, v) for ln, inl, v in sets.get(name, ()) if ln < line or (inl and ln == line)]
        l0 = max((ln for ln, _ in s), default=-1)
        return [(ln, v) for ln, v in s if ln == l0] + [(ln, v) for ln, v in ups.get(name, ()) if l0 <= ln < line]

    def through(walk):
        """walk(e, line) over a name: over what reaches it there, memoised; a name being read counts as False."""
        memo: dict = {}

        def name(e, line, combine):
            key = (e.id, line)
            if key not in memo:
                memo[key] = False
                rs = reaching(e.id, line)
                memo[key] = bool(rs) and combine(walk(v, ln) for ln, v in rs)
            return memo[key]
        return name

    def from_points(v, line):
        if isinstance(v, ast.BinOp) and isinstance(v.op, ast.MatMult):
            return False
        if isinstance(v, ast.Call):
            nm = _callee(v)
            if _SOLVE_OR_PRODUCT.search(nm):
                return False
            if nm in _POINT_FUNCTIONS:
                return True
        if isinstance(v, ast.Attribute) and v.attr == "point":
            return True
        if isinstance(v, ast.Name):
            return _fp_name(v, line, any)
        return any(from_points(c, line) for c in ast.iter_child_nodes(v))
    _fp_name = through(from_points)

    def of_a_vertex(e, line):
        """Whether e (GetDofNrs' argument) is a mesh vertex: NodeId(VERTEX, ...), <mesh>.vertices' element."""
        if isinstance(e, ast.Call) and _callee(e) == "NodeId":
            a0 = e.args[0] if e.args else None
            return (isinstance(a0, ast.Name) and a0.id == "VERTEX") or (isinstance(a0, ast.Attribute)
                                                                       and a0.attr == "VERTEX")
        if isinstance(e, ast.Call) and _callee(e) in ("enumerate", "list", "tuple", "sorted", "reversed") and e.args:
            return of_a_vertex(e.args[0], line)
        if isinstance(e, ast.Attribute):
            return e.attr == "vertices"
        if isinstance(e, ast.Subscript):
            return of_a_vertex(e.value, line)
        if isinstance(e, ast.Name):
            return _ov_name(e, line, all)
        return False
    _ov_name = through(of_a_vertex)

    def vertex_dofs(e, line):
        """Whether the index e is a dof number of a mesh vertex: fes.GetDofNrs(<a vertex>), indexed or int()."""
        if isinstance(e, ast.Call) and _callee(e) == "GetDofNrs":
            return bool(e.args) and of_a_vertex(e.args[0], line)
        if isinstance(e, ast.Call) and _callee(e) == "int" and e.args:
            return vertex_dofs(e.args[0], line)
        if isinstance(e, ast.Subscript):
            return vertex_dofs(e.value, line)
        if isinstance(e, ast.Name):
            return _vd_name(e, line, all)
        return False
    _vd_name = through(vertex_dofs)

    def vector_algebra(v, line):
        if any(isinstance(m, ast.Attribute) and m.attr in ("vec", "mat", "Inverse", "CreateVector", "data")
               for m in ast.walk(v)):
            return True
        return isinstance(v, ast.Name) and _va_name(v, line, all)
    _va_name = through(vector_algebra)

    def number(v, line):
        """The number v is (a literal, or a name every reaching binding of which is that literal), or None."""
        try:
            x = ast.literal_eval(v)
            return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            pass
        if isinstance(v, ast.Name):
            xs = [number(b, ln) for ln, b in reaching(v.id, line)]
            return xs[0] if xs and all(x is not None and x == xs[0] for x in xs) else None
        return None

    def every(ix):
        return isinstance(ix, ast.Slice) and ix.lower is None and ix.upper is None and ix.step is None

    def owner(t):
        """(<g>, index) of a write target <g>.vec[i], <g>.vec.FV().NumPy()[i] or <g>.vec.data (index None); None."""
        if isinstance(t, ast.Subscript):
            b = t.value
            if isinstance(b, ast.Call) and isinstance(b.func, ast.Attribute) and b.func.attr == "NumPy":
                b = b.func.value
                if isinstance(b, ast.Call) and isinstance(b.func, ast.Attribute) and b.func.attr == "FV":
                    b = b.func.value
                else:
                    return None
            if isinstance(b, ast.Attribute) and b.attr == "vec" and isinstance(b.value, ast.Name):
                return b.value.id, t.slice
            return None
        if (isinstance(t, ast.Attribute) and t.attr == "data" and isinstance(t.value, ast.Attribute)
                and t.value.attr == "vec" and isinstance(t.value.value, ast.Name)):
            return t.value.value.id, None
        return None

    calls = sorted((n.lineno, n.args[0].id) for n in ast.walk(tree) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == "from_values" and n.args
                   and isinstance(n.args[0], ast.Name) and first <= n.lineno <= last)
    out = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Assign) or not first <= n.lineno <= last:
            continue
        for t in n.targets:
            o = owner(t)
            if o is None or o[0] not in gfs:
                continue
            g, ix = o
            c = number(n.value, n.lineno)
            if c == 0 or vector_algebra(n.value, n.lineno):
                continue
            if not (from_points(n.value, n.lineno) or (c is not None and ix is not None and every(ix))):
                continue
            if not any(ln > n.lineno and nm == g for ln, nm in calls):
                out.append((n.lineno, g, "vertices" if ix is not None and vertex_dofs(ix, n.lineno) else "every"))
    return sorted(set(out))


def _callee(call) -> str:
    """The name a call calls: f of f(...), the last attribute of a.b.f(...); "" otherwise."""
    f = call.func
    return f.id if type(f).__name__ == "Name" else (f.attr if type(f).__name__ == "Attribute" else "")


def coefficient_write_findings(script: str, spans, degree, statement: str) -> list:
    """One finding per GridFunction and kind of write that the code on the 1-based line spans makes (_coefficient_writes)
    on a side whose space is of `degree` above 1 (NGSolve's H1 basis is hierarchical there); none at degree 1 or where
    the degree is not known. It says which writes it saw: values at points written into dofs at large (a dof on an edge
    or a cell is a coefficient), or at the vertex dofs alone (the order-1 interpolant). `statement`: the served
    statement of how a function known at points enters the space."""
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 2:
        return []
    w: dict = {}
    for first, last in spans:
        for ln, g, kind in _coefficient_writes(script, first, last):
            w.setdefault((g, kind), []).append(ln)
    out = []
    for (g, kind), ls in w.items():
        at = (f"your code writes values into {g}.vec at line {ls[0]}"
              + (f" (and at line{'s' if len(ls) > 2 else ''} {', '.join(map(str, ls[1:]))})" if len(ls) > 1 else ""))
        if kind == "vertices":
            why = (f", values at points written at the vertex dofs alone, with no from_values({g}, ...) after them in "
                   f"that hole, and this side's space is of degree {degree} (config.json): the vertex dofs are point "
                   f"values, but with the edge and cell coefficients left at zero the field is the order-1 interpolant, "
                   f"right as a function, and its error caps the field's L2 order at 2 ({statement}, above hole 1, "
                   f"says how a function known at points enters the space).")
        else:
            why = (f", values at points with no from_values({g}, ...) after them in that hole, and this side's space is "
                   f"of degree {degree} (config.json): above degree 1 NGSolve's H1 basis is hierarchical, a dof on an "
                   f"edge or a cell is the coefficient of a bubble function, not the value at a point, so those values "
                   f"make another function ({statement}, above hole 1, has the measurement).")
        out.append(at + why + f" Write the values at the points lagrange_nodes(fes) returns, then call "
                              f"from_values({g}, dofs); or Set {g} from a CoefficientFunction.")
    return out


def coefficient_statement(served: str) -> str:
    """The name of a served NGSolve contract's statement of how a function known at points enters its space."""
    return "THE BODY FORCE IN YOUR SPACE" if "THE BODY FORCE IN YOUR SPACE" in served else "THE SOURCE IN YOUR SPACE"


def _dedent(lines: list) -> list:
    pads = [len(ln) - len(ln.lstrip()) for ln in lines if ln.strip()]
    m = min(pads) if pads else 0
    return [ln[m:] if len(ln) >= m else ln.lstrip() for ln in lines]


# ── the config keys a served contract reads ──────────────────────────────────


def _last_statement(lines: list):
    """(indentation, opens a block) of the last logical line of `lines` -- the column of its first token, and
    whether its last token is the ':' of a block header -- or None when there is none or it cannot be read."""
    toks = []
    try:
        for t in tokenize.generate_tokens(io.StringIO("\n".join(lines) + "\n").readline):
            toks.append(t)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    skip = (tokenize.NL, tokenize.COMMENT, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
    last, first, prev_sig = None, None, None
    for t in toks:
        if t.type == tokenize.NEWLINE:
            if first is not None:
                last = (first.start[1], prev_sig is not None and prev_sig.type == tokenize.OP and prev_sig.string == ":")
            first, prev_sig = None, None
        elif t.type not in skip:
            first = first or t
            prev_sig = t
    return last


def _hole_indent(before: list, after: list, after_kinds: list) -> int:
    """THE INDENTATION OF THE BLOCK A HOLE IS IN, read from the code around it (a hole's banner need not stand there:
    a hole inside a function or a loop is served with its banner at column 0). After a block header (a statement that
    ends with ':') the hole begins that block: the next code line's indentation where it lies deeper than the header,
    else four columns deeper. Else the hole stands where the next code line stands, when that one is no deeper than
    the statement before the hole (a deeper one would be the body of a block the hole itself opened), and else where
    that statement stands."""
    head = _last_statement(before)
    nxt = next((ln for ln, kd in zip(after, after_kinds)
                if kd != "hole" and ln.strip() and not ln.lstrip().startswith("#")), None)
    n_ind = None if nxt is None else len(nxt) - len(nxt.lstrip())
    if head is None:
        return n_ind or 0
    h_ind, opens = head
    if opens:
        return n_ind if n_ind is not None and n_ind > h_ind else h_ind + 4
    return n_ind if n_ind is not None and n_ind <= h_ind else h_ind


def _parseable(served: str) -> str:
    """The served text with each hole replaced by `pass` at the indentation of the block the hole is in
    (_hole_indent), so it parses. Measured on 12 Nov 2026: with `pass` at the indentation of the hole's first line,
    its banner, 11 served contracts did not parse (a hole inside a function, a loop or a `with` block is served with
    its banner at column 0), config_keys found no key in them, and prepare_coupling wrote no config.json for them."""
    lines = served.splitlines()
    kinds = _line_kinds(served, False)
    out, i = [], 0
    while i < len(lines):
        if kinds[i] == "hole":
            j = i
            while j + 1 < len(lines) and kinds[j + 1] == "hole":
                j += 1
            out.append(" " * _hole_indent(out, lines[j + 1:], kinds[j + 1:]) + "pass")
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) + "\n"


def edit_values_to_set(served: str) -> list:
    """[(NAME, what it is)] for each value of a contract's EDIT block that is served as None -- the script
    stops until it is set -- and that no config key carries (config_keys). Measured on recorded runs: a
    contract checked such a value before its config read and stopped five times on it, and no brief step
    named it."""
    keys = {k.lower() for k in config_keys(served)}
    # A VALUE FOR THE AGENT TO SET is a name served as None that the served code never assigns again; a name the code
    # itself sets later (a coupled side's interface edge, None in the n = 1 case) is none (measured on 7 Nov 2026: the
    # 4C thermoelastic contract's IF = None, set again under "if COUPLED:", was named as one). Where the contract marks
    # an EDIT block ("# ── EDIT THIS BLOCK" to the next rule line of dashes), only that block is read.
    blocks = re.findall(r"^# ── EDIT THIS BLOCK.*?\n(.*?)^# ─{20,}\s*$", served, re.M | re.S)
    text = "\n".join(blocks) if blocks else served
    out = []
    for m in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*=\s*None\b[^\n#]*(?:#\s*(?:<--)?\s*([^\n]*))?$", text, re.M):
        name = m.group(1)
        if name.lower() in keys or len(re.findall(rf"^\s*{re.escape(name)}\s*=(?!=)", served, re.M)) > 1:
            continue
        out.append((name, (m.group(2) or "").strip()))
    return out


def config_keys(served: str) -> list:
    """Every key a served Python contract reads from its config (config.json merged with
    OPENPASO_CONFIG_JSON), in the order it first reads them; [] when it reads none."""
    import ast
    try:
        tree = ast.parse(_parseable(served))
    except SyntaxError:
        return []

    def has_loads(node) -> bool:
        return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "loads"
                   for n in ast.walk(node))

    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assign) and has_loads(n.value):
            names |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "update" \
                and isinstance(n.func.value, ast.Name) and has_loads(n):
            names.add(n.func.value.id)
    changed = True
    while changed:                                     # aliases: _cfg_all = _cfg
        changed = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in names:
                for t in n.targets:
                    if isinstance(t, ast.Name) and t.id not in names:
                        names.add(t.id)
                        changed = True
    found: list = []

    def add(key, at):
        if isinstance(key, str) and key and key not in [k for k, _ in found]:
            found.append((key, at))

    def key_of(node):
        """(constant key, None) or (None, the Name used as the key) for a read of a config name."""
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in names:
            sl = node.slice
            if isinstance(sl, ast.Constant):
                return sl.value, None
            if isinstance(sl, ast.Name):
                return None, sl.id
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr in ("get", "pop", "setdefault") \
                and isinstance(node.func.value, ast.Name) and node.func.value.id in names and node.args:
            a0 = node.args[0]
            if isinstance(a0, ast.Constant):
                return a0.value, None
            if isinstance(a0, ast.Name):
                return None, a0.id
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) \
                and isinstance(node.comparators[0], ast.Name) and node.comparators[0].id in names:
            if isinstance(node.left, ast.Constant):
                return node.left.value, None
            if isinstance(node.left, ast.Name):
                return None, node.left.id
        return None, None

    loops = []                                          # (target names, literal rows, the body nodes)
    for n in ast.walk(tree):
        gens = []
        if isinstance(n, ast.For):
            gens = [(n.target, n.iter, n.body)]
        elif isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = [(g.target, g.iter, [n]) for g in n.generators]
        for target, it, body in gens:
            if isinstance(it, (ast.Tuple, ast.List)) and it.elts:
                tnames = [target.id] if isinstance(target, ast.Name) else \
                    [t.id if isinstance(t, ast.Name) else None for t in getattr(target, "elts", [])]
                loops.append((tnames, it.elts, body))
    for n in ast.walk(tree):
        k, var = key_of(n)
        if k is not None:
            add(k, n.lineno)
        elif var is not None:
            for tnames, rows, body in loops:
                if var not in tnames or not any(n in ast.walk(b) for b in body):
                    continue
                pos = tnames.index(var)
                for row in rows:
                    el = row if len(tnames) == 1 else (row.elts[pos] if isinstance(row, (ast.Tuple, ast.List))
                                                      and len(row.elts) > pos else None)
                    if isinstance(el, ast.Constant):
                        add(el.value, n.lineno)
    keys = [k for k, _ in sorted(found, key=lambda kv: kv[1])]
    # A KEY THE CONTRACT'S HEAD DECLARES FOR ITS HOLES is a key too: the served lines do not read it,
    # the caller's code in a hole does (measured: 4C's thermo-elastic contract declares fourc_bin and
    # fourc_ld there, and its config.json came without the binary the base contract's carries).
    if keys:
        doc = ast.get_docstring(tree) or ""
        m = re.search(r"config\.json[^{\n]*:\s*\{(.*?)\}", doc, re.S)
        keys += [k for k in (re.findall(r'"([A-Za-z_]\w*)"', m.group(1)) if m else []) if k not in keys]
    return keys
