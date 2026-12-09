"""THE READERS OF A PARTICIPANT'S CONSOLE THAT ARE NO CODE'S OWN: which files of a participant's folder are its consoles,
and the Python stop a console ends with. A participant of any code is read here; the 4C deck checker (fourc_deck_lint)
reads only 4C decks and the consoles a 4C run wrote."""
from __future__ import annotations

from pathlib import Path


def reference_names() -> set:
    """The names of the reference texts openPASO writes beside a participant (coupling_knowledge._REFERENCE_FILES: the
    4C deck skeletons): its own files, never a console or a deck of the side (development round 2: the audit read
    fourc_deck_skeleton_tsi_slab.txt as a 4C console that "ends without a finish", 39 replies in 12 runs)."""
    names: set = set()
    try:
        from tools.coupling_knowledge import _REFERENCE_FILES
        for mod, attr in _REFERENCE_FILES.values():
            names |= {n for n, _t in getattr(__import__(mod, fromlist=[attr]), attr)}
    except Exception:                                   # noqa: BLE001
        pass
    return names


def not_output_names() -> set:
    """The names of the files that are never a code's output, in whatever folder they lie: the runner's and the agent's
    own prose, listed once in the product (blind_eval.evidence.NOT_EVIDENCE, which the evidence reader keeps out).
    Measured (development round 22, KR2 122B seed 3, entries 213 and 219): a single-code result's participant lies in
    the work root beside the runner's record of the session, and the ladder quoted a traceback that record held, from a
    tool's reply, as "the participant itself stopped in Python"."""
    try:
        from blind_eval.evidence import NOT_EVIDENCE
        return set(NOT_EVIDENCE)
    except Exception:                                   # noqa: BLE001
        return set()


def side_logs(side) -> list:
    """The files of a participant's folder that may be its consoles: its *.log, then its *.txt, each in name order,
    without openPASO's reference texts (reference_names) and without the files that are never a code's output
    (not_output_names)."""
    side = Path(side)
    ours = reference_names() | not_output_names()
    return [lg for lg in sorted(side.glob("*.log")) + sorted(side.glob("*.txt")) if lg.name not in ours]


def python_stop_lines(log_text: str) -> str:
    """The last lines of a Python traceback in a captured console (the participant's own stop), or ''."""
    i = log_text.rfind("Traceback (most recent call last)")
    if i < 0:
        return ""
    tail = [l.rstrip() for l in log_text[i:].splitlines()[1:] if l.strip()]
    return " | ".join(tail[-3:])


def python_stops(side) -> dict:
    """{console name: its Python stop (python_stop_lines)} for each console of the folder (side_logs) that holds one."""
    out = {}
    for lg in side_logs(side):
        try:
            tb = python_stop_lines(lg.read_text(errors="ignore"))
        except OSError:
            continue
        if tb:
            out[lg.name] = tb
    return out
