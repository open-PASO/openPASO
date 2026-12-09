"""THE PROBLEM SUPPLIED AT THE SESSION'S START (batch 10Q item 1, 12 Nov 2026; the math referee's fourth pass, D6).

A side's problem is the one the task, or the user, supplies at the start: problem_<s>.json in the session's working
directory (OPENPASO_CELL_WORKDIR), one file per side <s>. openPASO records those files when a session starts -- when its
tools are registered, which is when the server starts -- each with its bytes, their sha256 and its content, and every
check of a result compares the side's config.json, and every problem_<s>.json of that side it finds on disk, with that
record (core.catalogue_inputs.declared_problem_why). Until then the checks compared config.json with the nearest problem
file only, which in the served workflow is the copy prepare_coupling places in the side's own folder; the task's
original was never read, so a result's own folder could state a weakened problem in two files (measured by the referee:
a lower-order march with "regularity": 1.5 in config.json and in the copy, VERIFIED; SK2's field and source both times
1.2, VERIFIED with no note).

WHERE THE RECORD LIVES: in the memory of each process that judges, made when that process starts its session, before
the agent's first action. No process of the agent can change it: a process cannot write another process's memory (the
campaign's jail gives the agent's shell its own PID namespace, so it cannot even name the server; on the product path
the kernel's ptrace rules keep a non-descendant process out). A file could not hold it: the server runs in the same jail
as the agent's shell, with the same two writable places (the cell and the cell's /tmp), and on the product path with the
user's own permissions, so every file the server can write the agent's shell can rewrite. The processes that judge are
openPASO's server (couple_levels, audit_results, prepare_coupling) and, in the campaign's arm with openPASO, the
harness's own process, which runs openPASO's hand-in audit in itself; each records at its session's start
(register_consolidated_tools; the harness's openpaso_mcp_tools_session).

A session started without problem files records none; then the on-disk files are the statement (declared_problem_why
says how they are compared). The first record of a working directory holds: a later call returns it unchanged, so
nothing the agent writes after the start becomes the supplied problem.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

# A PROBLEM FILE'S NAME, problem_<s>.json with <s> the side (the pattern the audit's declared_sides reads)
PROBLEM_NAME = re.compile(r"^problem_(?P<side>[A-Za-z0-9]+)\.json$")


@dataclass(frozen=True)
class Supplied:
    """One supplied problem file as recorded: its name problem_<side>.json, its side <side>, its bytes and their
    sha256, and its content (one JSON object), or None with the reason it cannot be read."""
    name: str
    side: str
    sha256: str
    data: bytes
    content: dict | None
    why: str = ""


# resolved working directory -> {side name, lower case: Supplied}; one entry per working directory, made once
_SESSIONS: dict[str, dict] = {}


def _key(folder) -> str:
    try:
        return str(Path(folder).resolve())
    except OSError:
        return str(Path(folder).absolute())


def read_supplied(path: Path) -> Supplied | None:
    """A problem file's record: its bytes, sha256 and content; None when `path` is no problem_<s>.json file."""
    m = PROBLEM_NAME.match(Path(path).name)
    if not m or not Path(path).is_file():
        return None
    data = Path(path).read_bytes()
    try:
        content = json.loads(data.decode("utf-8") or "{}")
        why = "" if isinstance(content, dict) else "is not one JSON object"
        content = content if isinstance(content, dict) else None
    except (UnicodeDecodeError, ValueError) as exc:
        content, why = None, f"cannot be read as JSON ({type(exc).__name__})"
    return Supplied(name=Path(path).name, side=m.group("side"), sha256=hashlib.sha256(data).hexdigest(), data=data,
                    content=content, why=why)


def record_session(workdir=None) -> dict | None:
    """RECORD THE PROBLEM FILES SUPPLIED IN THE SESSION'S WORKING DIRECTORY (`workdir`, else OPENPASO_CELL_WORKDIR):
    every problem_<s>.json there, as Supplied, keyed by its side in lower case. Made once per working directory: a
    later call returns the first record unchanged. None where no working directory is declared or it is no folder;
    {} where it holds no problem file (a session started without problem files)."""
    wd = workdir if workdir is not None else os.environ.get("OPENPASO_CELL_WORKDIR")
    if not wd or not Path(wd).is_dir():
        return None
    k = _key(wd)
    if k in _SESSIONS:
        return _SESSIONS[k]
    rec = {}
    try:
        for p in sorted(Path(wd).glob("problem_*.json")):
            try:
                s = read_supplied(p)
            except OSError:
                continue
            if s is not None:
                rec[s.side.lower()] = s
    except OSError:
        rec = {}
    _SESSIONS[k] = rec
    return rec


def session_of(folder) -> tuple:
    """(working directory, record) of the session whose record applies to `folder`: the declared working directory's
    (OPENPASO_CELL_WORKDIR) where it was recorded, wherever the folder lies (a session judges every side against what it
    was supplied); else the recorded working directory that holds the folder (a process that judges several sessions,
    such as the harness's); (None, None) where no record applies. A record may be empty: a session started without
    problem files."""
    wd = os.environ.get("OPENPASO_CELL_WORKDIR")
    if wd and _key(wd) in _SESSIONS:
        return Path(_key(wd)), _SESSIONS[_key(wd)]
    f = _key(folder)
    best = None
    for k in _SESSIONS:
        if f == k or f.startswith(k.rstrip(os.sep) + os.sep):
            if best is None or len(k) > len(best):
                best = k
    return (Path(best), _SESSIONS[best]) if best is not None else (None, None)


def supplied_text(workdir, side: str) -> Supplied | None:
    """The recorded problem file of side `side` in the session of `workdir` (prepare_coupling copies from it), or None
    where none is recorded."""
    rec = _SESSIONS.get(_key(workdir)) if workdir else None
    return (rec or {}).get(str(side).lower())


# THE CODE EACH SIDE WAS PREPARED FOR, the session's second record. A side is prepared for a code by the one preparation
# of a side (tools.consolidated._prepare_side), through either door: prepare_coupling for each side it names, with the
# code it names for it; prepare_simulation for the one side of a session that supplies one problem, with the code of the
# call. The record holds from the side's first run (has_run: a run log of the side on disk): a preparation for another
# code before it replaces the record, so a session that looked at another code first, or named its sides the wrong way
# round, is held to the code it prepares last before running; after it, a later call that names another code for the
# side serves that code's knowledge and leaves the record as it is, so a hand-in of the side is that of the code it was
# prepared for, and its run logs are read for that code's own lines (the run-log check, core.consistency.run_log).
# Measured until then: a Kratos side whose runs had succeeded was prepared again for FEniCSx at minute 25 and handed in
# FEniCSx's result, and so did an FEBio side and an NGSolve side; no reply said that the side was prepared for another
# code. And with the first preparation holding whatever followed, a side prepared for FEniCSx and then, before any
# run, for Kratos was held to FEniCSx, and two sides named the wrong way round in a first prepare_coupling call and
# as meant in the second were each held to the other's code: a right result of the codes meant read NOT VERIFIED.
#
# THE RECORD IS ON DISK, WHERE THE SIDE'S config.json LIES: PREPARED_FILE, a small file of openPASO's in the side's
# folder, one JSON object {side name: the key of its code} for each side prepared there, written at the preparation and
# made read-only (a hint only). Not a key of config.json: the problem file's format states the problem's data, the
# side's declarations of how its code discretises and solves it, and the keys a served contract reads
# (core.catalogue_inputs: PROBLEM_KEYS, DECLARATION_KEYS, CONTRACT_KEYS), and the code a side was prepared for is none
# of these. Every process that judges reads that one record: the server's doors and audit_results, the server after a
# restart, and the harness's own audit, which never shares the server's memory (until then the record lived in that
# memory alone, and the harness's audit read no prepared code at all). This process's memory holds what it wrote and
# read back, and answers only for a side no record file holds (one that could not be written). Unlike the problem files
# above, the record lies where the agent's shell can write: a record file rewritten reads as rewritten, in every
# process alike.
PREPARED_FILE = "openpaso_prepared.json"


@dataclass(frozen=True)
class Prepared:
    """One side as prepared: its name as the call named it, the key of its code (fourc, fenics, ...), and the folder it
    was prepared in, resolved."""
    side: str
    code: str
    folder: str


# session -> {side name, lower case: Prepared}: what this process wrote and read back. A session is its declared
# working directory, resolved; a session that declares none knows a side by the folder it was prepared in
_PREPARED: dict[str, dict] = {}


def _prepared_session(workdir=None, folder=None) -> str:
    """The key of the session a preparation belongs to: the working directory (`workdir`, else OPENPASO_CELL_WORKDIR),
    else the side's folder; '' where neither is known."""
    wd = workdir if workdir is not None else os.environ.get("OPENPASO_CELL_WORKDIR")
    if wd:
        return _key(wd)
    return _key(folder) if folder is not None else ""


def read_prepared(folder) -> dict:
    """{side name, lower case: Prepared}: the record file in `folder` (PREPARED_FILE); {} where it holds none or cannot
    be read."""
    q = Path(folder) / PREPARED_FILE
    try:
        d = json.loads(q.read_text(errors="replace") or "{}") if q.is_file() else {}
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    f = _key(folder)
    return {str(s).lower(): Prepared(side=str(s), code=str(c), folder=f) for s, c in d.items()
            if isinstance(c, str) and c.strip()}


def _write_prepared(folder, side: str, code: str, replace: bool = False) -> bool:
    """Add side `side`, prepared for `code`, to the record file in `folder` where it does not name that side yet, or,
    with `replace`, set it to `code` where it does (record_prepared decides which); whether the file names the side
    afterwards."""
    folder = Path(folder)
    if str(side).lower() in read_prepared(folder) and not replace:
        return True
    q = folder / PREPARED_FILE
    try:
        d = json.loads(q.read_text(errors="replace") or "{}") if q.is_file() else {}
    except (OSError, ValueError):
        d = {}
    d = d if isinstance(d, dict) else {}
    d = {k: v for k, v in d.items() if str(k).lower() != str(side).lower()}
    d[str(side)] = str(code)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if q.exists():
            q.chmod(0o644)
        q.write_text(json.dumps(d, indent=1) + "\n")
        q.chmod(0o444)
        return True
    except OSError:
        return False


def _record_folders(root) -> list:
    """The folders whose record files make a session's record: `root` and the folders one and two levels below it that
    hold one (the depth at which a session's sides keep their config.json, result_audit.declared_sides)."""
    root = Path(root)
    out = [root]
    for pat in (f"*/{PREPARED_FILE}", f"*/*/{PREPARED_FILE}"):
        try:
            out += [q.parent for q in sorted(root.glob(pat)) if q.is_file()]
        except OSError:
            continue
    return out


def has_run(p: Prepared, root=None, folder=None) -> bool:
    """WHETHER THE SIDE OF RECORD `p` HAS RUN: a run log of it is on disk (tools.result_audit.side_run_logs) in the
    folder it was prepared in or `folder`, or, by its name, under the session's folder `root`. Where that cannot be read,
    it has (the record holds)."""
    try:
        from tools.result_audit import side_run_logs                    # noqa: PLC0415
        folders = [Path(p.folder)] + ([Path(folder)] if folder is not None else [])
        return bool(side_run_logs(p.side, folders, root=Path(root) if root and Path(root).is_dir() else None))
    except Exception:                                                    # noqa: BLE001
        return True


def record_prepared(side: str, code: str, folder, workdir=None) -> Prepared:
    """RECORD THAT SIDE `side` IS PREPARED FOR `code` in `folder`, in the session of `workdir` (else OPENPASO_CELL_WORKDIR,
    else the folder): its record file there (PREPARED_FILE) names it, and this process's memory holds it. THE RECORD
    HOLDS FROM THE SIDE'S FIRST RUN: where the session's record names the side for another code and the side has not
    run (has_run), the record becomes `code`, in every record file of the session that names the side; where it has
    run, that record is returned, and written into `folder` too where its file does not name the side."""
    k = _prepared_session(workdir, folder)
    held = prepared_sides(workdir, folder).get(str(side).lower())
    replaced = held is not None and held.code != str(code) and not has_run(held, k, folder)
    if replaced:
        p = Prepared(side=held.side, code=str(code), folder=_key(folder))
        for d in (dict.fromkeys([*_record_folders(k), Path(held.folder)]) if k else [Path(held.folder)]):
            if p.side.lower() in read_prepared(d):
                _write_prepared(d, p.side, p.code, replace=True)
    else:
        p = held or Prepared(side=str(side), code=str(code), folder=_key(folder))
    _write_prepared(folder, p.side, p.code, replace=replaced)
    _PREPARED.setdefault(k, {})[str(side).lower()] = p
    return p


def prepared_sides(workdir=None, folder=None) -> dict:
    """{side name, lower case: Prepared}: the sides the session holds prepared -- the record files of the session of
    `workdir` (else OPENPASO_CELL_WORKDIR; a session that declares none: the folder `folder`), in its working directory
    and the folders below it (_record_folders), then a side this process recorded that no file names; {} where none."""
    k = _prepared_session(workdir, folder)
    if not k:
        return {}
    out: dict = {}
    for d in _record_folders(k):
        for s, p in read_prepared(d).items():
            out.setdefault(s, p)
    for s, p in (_PREPARED.get(k) or {}).items():
        out.setdefault(s, p)
    return out


def _record_root(folder) -> str | None:
    """The working directory of the session that applies to `folder`: the declared one (OPENPASO_CELL_WORKDIR), else the
    recorded session -- of its problem files, or of its prepared sides -- that holds the folder; None where none does."""
    wd = os.environ.get("OPENPASO_CELL_WORKDIR")
    if wd:
        return _key(wd)
    f = _key(folder)
    best = None
    for k in list(_SESSIONS) + list(_PREPARED):
        if f == k or f.startswith(k.rstrip(os.sep) + os.sep):
            if best is None or len(k) > len(best):
                best = k
    return best


def prepared_side_of(folder, side: str = "") -> Prepared | None:
    """THE PREPARATION OF THE SIDE WHOSE FILES LIE IN `folder`: side `side` as the record file in that folder names it;
    else as the record of the session that applies to the folder names it (_record_root: the declared working
    directory, else the recorded session that holds the folder); else the one side prepared in that very folder; else,
    in this process's memory, the one side prepared in it. None where no record holds it."""
    f = _key(folder)
    s = str(side).lower()
    here = read_prepared(folder)
    if s and s in here:
        return here[s]
    root = _record_root(folder)
    held = prepared_sides(root) if root else {}
    if s and s in held:
        return held[s]
    mine = list(here.values()) or [p for p in held.values() if p.folder == f]
    if len(mine) == 1:
        return mine[0]
    mem = [p for r in _PREPARED.values() for p in r.values() if p.folder == f]
    return mem[0] if len(mem) == 1 else None


def _forget_all_for_tests() -> None:
    """Tests only: drop every record this process holds (a test that starts a new session in the same process); a
    record file on disk stays where it is."""
    _SESSIONS.clear()
    _PREPARED.clear()
