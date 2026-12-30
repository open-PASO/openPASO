"""write_fourc_deck: the caller's composed 4C deck, serialized and written at the caller's path.

Ruled 2026-10-07: openPASO may write the agent's own composed 4C deck, serialized, plus one
provenance line. The body is here; consolidated.py registers it.

What it does: participant_lib.openpaso_fourc_deck.build_deck on the caller's sections against
the installed binary's grammar; the text at `path` inside the task's directory; a
session-journal record (path, sha256, operator, grammar version). It adds no section, key or
value, writes nothing when any defect is found, and names no path of its own.

NO BOX MESH HERE. The box mesher's tables are written only by a participant's own process
(ruled for its hole); whether this tool may write a deck holding them waits for a ruling of
its own, so `mesh` is not an argument of the tool.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

OPERATOR = "serialization of the caller's 4C sections (no content added)"

DOC = """Write YOUR 4C deck, composed as sections, as a checked 4C YAML file at `path`.

`sections`: your deck as a JSON object (or a list of [name, content] pairs) in 4C's own
structure, section name -> content, exactly the keys and values you chose, e.g.
    {"<SECTION NAME>": {"<KEY>": <value>, ...},
     "<CONDITION SECTION>": [{"E": <id>, "NUMDOF": <n>, "ONOFF": [...], ...}],
     "<LEGACY SECTION>": ["<line>", ...]}
Nothing is added but one first-line comment naming the writer and the grammar version.
Checked against the installed 4C's own grammar (`4C -p`), every defect in one reply,
nothing written when there is one: unknown sections and keys, missing required keys,
value types as 4C reads them, a section given twice, ONOFF/VAL/FUNCT lengths against
NUMDOF, FUNCT ids without their section, condition ids the topology does not define,
element and topology lines, and `**` in a function.

`path` is an absolute path inside your working directory ending in .yaml or .yml; an
existing file is replaced only with overwrite=True. In a participant script, run by couple or
couple_levels or from the folder of a participant contract openPASO wrote (that folder holds
the participant library), the same builder is importable: from openpaso_fourc_deck import
build_deck, box_mesh, DeckError; build_deck returns the text and writes no file, and box_mesh
gives a box of QUAD4/HEX8 (degree 1) or QUAD9/HEX27 (degree 2) cells whose sets a condition can name.
"""


def write_fourc_deck(path: str, sections, overwrite: bool = False) -> str:
    from participant_lib.openpaso_fourc_deck import DeckError, _as_pairs, build_deck
    from tools.fourc_deck_lint import binary_and_ld
    from tools.result_audit import resolve_under_cell

    cell = os.environ.get("OPENPASO_CELL_WORKDIR")
    target = resolve_under_cell(path)
    if not target.is_absolute():
        return json.dumps({"written": False, "path": str(path), "error": (
            "a relative path cannot be resolved: this server does not know your working "
            "directory. Pass the ABSOLUTE path of the deck inside your working directory.")})
    from core.path_rules import PathRefused, confine
    try:                              # WRITES ONLY UNDER THE OUTPUT ROOTS (core.path_rules, security rule 3)
        target = confine(target, write=True, what="path")
    except PathRefused as exc:
        return json.dumps({"written": False, "path": str(target), "error": str(exc)})
    if target.suffix not in (".yaml", ".yml"):
        return json.dumps({"written": False, "path": str(target), "error": (
            "a 4C YAML deck is written to a .yaml or .yml file (for example <name>.4C.yaml)")})
    if target.exists() and not overwrite:
        return json.dumps({"written": False, "path": str(target), "error": (
            "the file exists; pass overwrite=True to replace it")})
    binary, ld = binary_and_ld()
    notes: list = []
    try:
        text = build_deck(sections, binary=binary, ld=ld, notes=notes)
    except DeckError as e:
        return json.dumps({"written": False, "path": str(target), "defects": e.defects,
                           "next": "fix every defect named and call again; nothing was written"})
    data = text.encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(target)
    digest = hashlib.sha256(data).hexdigest()
    first_line = text.split("\n", 1)[0]
    try:
        from core.session_journal import get_journal
        # the journal takes a fixed set of event types; a write is a tool success whose
        # details say which file, which bytes and which operation produced them
        get_journal().record("tool_success", "write_fourc_deck", solver="fourc", details={
            "wrote": str(target), "sha256": digest, "bytes": len(data), "operator": OPERATOR,
            "provenance_line": first_line})
    except Exception:                                    # noqa: BLE001 -- never fail the write
        pass
    names = [n for n, _ in _as_pairs(sections)[0]]
    out = {"written": True, "path": str(target), "bytes": len(data), "sha256": digest,
           "sections": names, "provenance_line": first_line}
    if notes:
        out["notes"] = notes
    return json.dumps(out, indent=1)


write_fourc_deck.__doc__ = DOC
