"""Result attestation: make fabrication unreachable, not merely detectable.

WHY THIS EXISTS
---------------
openPASO's verification gate stamps a RUN: it confirms that a solver executed,
produced output files, and that those files are finite (``_stamp_verification``
in ``tools/consolidated.py``). What it did not do is bind a REPORTED NUMBER to
that run. The agent read the artefacts itself and wrote its own answer, so a
plausible invented value passed every gate. Detection was only possible outside
the tool, which means a general user of openPASO — one with nobody checking the
result independently — had no protection at all.

WHY THE OBVIOUS FIX DOES NOT WORK
---------------------------------
Attesting values that appear in the solver's *printed* output is worthless,
and this was demonstrated rather than assumed. The agent authors the solver
script, so it controls everything printed. A real skfem solve whose script
ended with

    print("L2_error = 1.0000e-12")     # hard-coded, unrelated to the solve

produced a genuine run, a genuine log, and a genuine artefact hash — and a
scan of that output happily attested the fabricated number. Binding a value to
a run proves only that a run happened.

WHAT THIS MODULE DOES INSTEAD
-----------------------------
Admissible evidence is the solver's DATA output only — the mesh and the nodal
field it wrote. openPASO reads that data with its own reader and computes the
requested quantity with its own arithmetic. Narration (stdout, logs, and any
plain-text file the agent could author) is never consulted. The agent supplies
a job and a field; it never supplies a number.

WHAT THIS GUARANTEES, AND WHAT IT DOES NOT
-----------------------------------------
Guaranteed: a reported number was computed BY OPENPASO, with its own arithmetic,
from structured field data that existed in the run's work directory inside the
run's execution window, and that has not been altered since (content hash).
Typing a number, printing one from the solver script, reporting a quantity the
data does not support, probing outside the mesh, or citing an artefact written
before or after the run are all refused. This holds for any problem, not only
ones with a manufactured solution.

NOT guaranteed: that the field data itself is the result of genuinely solving
the stated problem. The agent authors the solver script, so a script that
writes fabricated field values produces fabricated data that openPASO will then
faithfully read. An adversary who can derive the expected answer can in
principle emit a plausible field. Defending that requires evidence the data
satisfies the discrete problem — a residual or consistency check — which is
NOT implemented here. Do not describe this module as making fabrication
impossible; it makes fabrication-by-assertion impossible, which is a strictly
weaker and honest claim.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

from .mesh_independence import (compute_global_l2, field_magnitude,
                                probe_field, read_nodal_mesh)
from .quality_checks import components_not_carried


class AttestationError(Exception):
    """Raised when a quantity cannot be computed from a run's own data."""


# Structured field formats a solver writes natively. Deliberately excludes
# .txt/.log/.out/.csv/.json: those are narration or agent-authorable text.
DATA_SUFFIXES = (".vtu", ".vtk", ".pvtu", ".vtp", ".xdmf", ".xmf", ".bp",
                 ".msh", ".vtkhdf")

ATTESTABLE = ("l2_norm", "max_abs", "probe_values")


@dataclass(frozen=True)
class Attestation:
    job_id: str
    quantity: str
    value: float | None
    values: list | None
    source_file: str
    source_sha256: str
    field: str
    n_points: int
    computed_by: str
    created: float
    # EVERY POINT ARRAY, EACH NAMED, when no field is named (no array is chosen: a choice would be an inference): the
    # quantity of each solution array of the file read, by its name; and each array whose quantity could not be
    # computed, with the reason. `value` (`values`) holds the quantity only where exactly one array is attested.
    per_field: dict | None = None
    refused_fields: dict | None = None

    def to_record(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def _sha256(path: Path) -> str:
    """The content hash of the data read: the file's bytes; a .pvtu index (it holds no data) together with the bytes
    of every piece it lists, in its order, so that the hash binds the field read through it."""
    h = hashlib.sha256()
    files = [Path(path)]
    if Path(path).suffix.lower() == ".pvtu":
        files += [f for f, _ in _index_entries(Path(path))]
    for f in files:
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()


# A MESH FILE IS NOT THE RESULT, AND A TAG ARRAY IS NOT A FIELD. Measured 2026-09-29 in the
# web interface: three FEniCSx runs each had their headline numbers "computed by openPASO
# from the run's own data" out of the input mesh -- channel_cyl.msh sorts before
# pressure.vtu, and its first point array is gmsh's own `gmsh:dim_tags` -- so every reply
# carried max_abs 9.055 (a tag number) and told the model to report it. Mesh files go last,
# and bookkeeping arrays (gmsh's tags, VTK's ids and ghost flags) are never a field.
_MESH_SUFFIXES = (".msh",)
_BOOKKEEPING = ("gmsh:", "vtk")


def is_solution_field(name: str) -> bool:
    """False for arrays a mesh writer adds for its own bookkeeping."""
    return not str(name).lower().startswith(_BOOKKEEPING)


def find_data_artefacts(work_dir) -> list[Path]:
    """Solver-written field files only. Never narration. Mesh files last."""
    w = Path(work_dir)
    if not w.is_dir():
        return []
    found = [p for p in w.rglob("*")
             if p.is_file() and p.suffix.lower() in DATA_SUFFIXES]
    return sorted(found, key=lambda p: (p.suffix.lower() in _MESH_SUFFIXES, str(p)))


# THE RESULT OF A SERIES IS ITS LAST ENTRY. A run that writes its field step by step (4C: <name>-vtk-files/<field>-<step>
# -<rank>.vtu with a .pvtu per step and a .pvd collection listing the steps) or level by level (result_level<k>.vtu, or
# one collection per level) leaves a series, and its first file in path order is its earliest entry: a 4C step 0 (the
# initial state, often zero) or the coarsest level. Measured on the recorded folders (8 Nov 2026, batch 10J): in 594 of
# 681 attested folders a later file of the same series sat beside the file read, 547 of them 4C step-0 files (327
# attesting 0.0) and 47 the coarsest level of a level series. So each candidate stands for the LAST entry of its series
# (batch 10L): a piece of a .pvtu for that .pvtu (it holds the step's whole field); an entry of a .pvd collection for
# the last DataSet of the same group and part, in the collection of its name pattern with the highest numbers (one
# collection per level: the finest level's); else the candidate of the same name pattern with the highest numbers. A
# name pattern is the path below the work directory with every digit run read as a number, and two paths of one
# pattern are ordered by their numbers from the first to the last (a level in a folder name before a step in a file
# name). A file of no series is its own last entry.


def _resolved(p: Path) -> Path:
    try:
        return p.resolve()
    except OSError:
        return p


def _rel(p: Path, w: Path) -> str:
    try:
        return str(p.relative_to(w))
    except ValueError:
        return p.name


def _pattern(rel: str) -> tuple[str, tuple]:
    """(the name pattern of a relative path, its numbers in order)"""
    return re.sub(r"\d+", "#", rel), tuple(int(x) for x in re.findall(r"\d+", rel))


def _index_entries(index: Path) -> list:
    """(file, (group, part)) for each file a VTK index lists, in its order: a .pvtu's pieces, a collection's DataSets
    (quality_checks.vtk_index_entries reads them; group and part are a collection's DataSet attributes)."""
    import xml.etree.ElementTree as ET
    from .quality_checks import vtk_index_entries
    try:
        listed = vtk_index_entries(index)
        root = ET.parse(str(index)).getroot()
    except (ValueError, ET.ParseError, OSError):
        return []
    tags = [(el.get("group", ""), el.get("part", "")) for el in root.iter() if el.tag == "DataSet" and el.get("file")]
    return list(zip(listed, tags if len(tags) == len(listed) else [("", "")] * len(listed)))


def series_entries(candidates: list, work_dir) -> dict:
    """{resolved candidate: (the entries of its series from the last to the first, how they were found ("" for a
    file of no series))}, THE RESULT OF A SERIES above. Only files among `candidates` (the run's data artefacts, within
    the run window where one is recorded) are entries; a .pvtu that lists one piece is read as that piece (a data
    file, whose hash binds the field read). Each index is read once, each series built once (a 4C run of 282 files
    and 5 collections: 12 s when every candidate rebuilt its series, measured)."""
    w = Path(work_dir)
    res_cache: dict = {}

    def res(q):
        k = str(q)
        if k not in res_cache:
            res_cache[k] = _resolved(Path(q))
        return res_cache[k]

    pool = {res(c): c for c in candidates}
    pvtu_entries = {res(c): _index_entries(c) for c in candidates if c.suffix.lower() == ".pvtu"}
    piece_of = {}                                        # a .pvtu's pieces stand for the .pvtu
    for idx in candidates:
        for f, _ in pvtu_entries.get(res(idx), ()):
            piece_of.setdefault(res(f), idx)
    in_pvd, pvd_entries, pvd_groups = {}, {}, {}
    for pvd in (sorted(w.rglob("*.pvd")) if w.is_dir() else []):
        ent = [(f, tag, res(f)) for f, tag in _index_entries(pvd)]
        pvd_entries[pvd] = ent
        pvd_groups.setdefault(_pattern(_rel(pvd, w))[0], []).append(pvd)
        for f, tag, rf in ent:
            in_pvd.setdefault(rf, (pvd, tag))
    by_pattern = {}
    for c in candidates:
        key, nums = _pattern(_rel(c, w))
        by_pattern.setdefault(key, []).append((nums, c))

    def _data(f):                                        # a .pvtu of one piece is read as that piece
        pieces = [q for q, _ in pvtu_entries.get(res(f), ())] if f.suffix.lower() == ".pvtu" else []
        if len(pieces) == 1 and res(pieces[0]) in pool:
            return pool[res(pieces[0])]
        return f

    def _ordered(entries):
        seen, out = set(), []
        for f in entries:
            d = _data(f)
            if res(d) not in seen:
                seen.add(res(d))
                out.append(d)
        return out

    built: dict = {}                                     # one series per (collection pattern, part) or name pattern
    out = {}
    for c in candidates:
        whole = piece_of.get(res(c), c)
        if res(whole) in in_pvd:
            pvd, tag = in_pvd[res(whole)]
            key = _pattern(_rel(pvd, w))[0]
            if ("pvd", key, tag) not in built:
                ranked = sorted(pvd_groups[key], key=lambda q: _pattern(_rel(q, w))[1], reverse=True)
                listed = [pool[rf] for q in ranked for f, t, rf in reversed(pvd_entries[q]) if t == tag and rf in pool]
                how = (f"the last DataSet of {_rel(ranked[0], w)}"
                       + (f", the highest numbered of {len(ranked)} collections {key}" if len(ranked) > 1 else ""))
                built[("pvd", key, tag)] = (_ordered(listed), how) if listed else None
            if built[("pvd", key, tag)] is not None:
                out[res(c)] = built[("pvd", key, tag)]
                continue
        key = _pattern(_rel(whole, w))[0]
        series = by_pattern.get(key, [])
        if "#" in key and len(series) > 1:
            if ("name", key) not in built:
                built[("name", key)] = (_ordered([f for _, f in sorted(series, key=lambda t: t[0], reverse=True)]),
                                        f"the highest numbered of the {len(series)} files {key} (# a number)")
            out[res(c)] = built[("name", key)]
        else:
            out[res(c)] = (_ordered([whole]), "")
    return out


def _within_run_window(path: Path, started: float | None,
                       finished: float | None, slack: float = 5.0) -> bool:
    """True if the artefact was written while the run was executing.

    Blocks artefacts authored before or after the solver ran. It does NOT stop
    an agent whose own script writes fabricated data during the run — see the
    limits documented at the top of this module.
    """
    if started is None or finished is None:
        return True                      # no window recorded: cannot enforce
    m = path.stat().st_mtime
    return (started - slack) <= m <= (finished + slack)


def _carried(values):
    """The field's values without the components the file does not carry, and the note that says so ("" when none).

    A COMPONENT THE FILE DOES NOT CARRY is the run gate's one rule (quality_checks.components_not_carried): a component
    non-finite at every point while the field's other components are finite at every point holds no value of the
    result (4C writes NaN for the z displacement of a 2-D structure, so its max_abs and l2_norm were "not finite" and
    nothing was attested; 8 Nov 2026, batch 10J item 4). The quantity is computed from the components the file
    carries, and the attestation says which it left out (in computed_by: a display, not a verdict). A field non-finite
    anywhere else is left as it is: its quantity is not finite and is refused."""
    gone = components_not_carried(values)
    if not gone:
        return values, ""
    a = np.asarray(values, float)
    a = a.reshape(a.shape[0], -1)
    n, m = a.shape
    which = ", ".join(str(j + 1) for j in gone)
    return (np.delete(a, gone, axis=1),
            f"; component{'s' if len(gone) > 1 else ''} {which} of {m} left out: non-finite at every one of its {n} "
            f"points while the field's other components are finite at every point, so the file does not carry "
            f"{'them' if len(gone) > 1 else 'it'} (quality_checks.components_not_carried); the value is that of the "
            f"other components")


def attest_quantity(work_dir, job_id: str, quantity: str, *,
                    field: str = "", probe_points=None,
                    result_file=None,
                    run_started: float | None = None,
                    run_finished: float | None = None) -> Attestation:
    """Compute `quantity` from the run's own data output and attest it.

    quantity: one of ATTESTABLE.
      * l2_norm      — volume-weighted L2 norm of the field over the mesh
      * max_abs      — maximum absolute nodal magnitude
      * probe_values — the field interpolated at `probe_points`

    Raises AttestationError if the run produced no admissible data output, or
    if the quantity cannot be computed from it. A value the run's data does not
    support cannot be reported.
    """
    if quantity not in ATTESTABLE:
        raise AttestationError(
            f"'{quantity}' is not attestable; openPASO computes only {ATTESTABLE}")

    candidates = ([Path(result_file)] if result_file
                  else find_data_artefacts(work_dir))
    candidates = [p for p in candidates if p.is_file()]
    if run_started is not None and run_finished is not None:
        kept = [p for p in candidates
                if _within_run_window(p, run_started, run_finished)]
        if candidates and not kept:
            raise AttestationError(
                f"job {job_id}: no data artefact was written during the run "
                f"itself; files present were authored outside the run window")
        candidates = kept
    if not candidates:
        raise AttestationError(
            f"job {job_id}: the run produced no solver data output "
            f"({'/'.join(DATA_SUFFIXES)}). Nothing can be attested: a number "
            f"not computable from the run's data must not be reported.")

    # each candidate stands for its series (THE RESULT OF A SERIES), in the candidates' order, and the series is read
    # from its last entry back to the last one that holds a nodal field; a file the caller names is read as named
    series, seen = [], set()
    found = {} if result_file else series_entries(candidates, work_dir)
    for path in candidates:
        entries, why = found.get(_resolved(path), ([path], ""))
        key = tuple(_resolved(e) for e in entries)
        if key not in seen:
            seen.add(key)
            series.append((entries, why))

    last_err = ""
    for entries, series_why in series:
        skipped = []                                 # later entries of the series that hold no nodal field
        for path in entries:
            try:
                points, cells, fields = read_nodal_mesh(path)
            except Exception as e:                   # unreadable artefact
                last_err = f"{path.name}: {e}"
                skipped.append(path.name)
                continue
            fields = {k: v for k, v in (fields or {}).items() if is_solution_field(k)}
            if not fields:
                last_err = f"{path.name}: no nodal solution field present"
                skipped.append(path.name)
                continue
            # THE ARRAYS ATTESTED: the one named, or, when none is named, every point array of the file, each by its
            # name (until 11 Nov 2026 the first array in the file's order was read as "the" field: in 226 of 681
            # attested recorded folders that was 4C's boundary flux, not its solution; batch 10, 10L)
            if field:
                if field not in fields:
                    raise AttestationError(
                        f"job {job_id}: {path.name} holds no point array named {field!r} (it holds "
                        f"{', '.join(map(repr, fields))}); nothing is read in its place")
                names = [field]
            else:
                names = list(fields)
            per, refused, notes = {}, {}, []
            for name in names:
                values, left_out = _carried(fields[name])
                try:
                    if quantity == "l2_norm":
                        val, how = compute_global_l2(points, cells, values)
                        out_val = float(val)
                    elif quantity == "max_abs":
                        mag = field_magnitude(values)
                        # numpy's max: a non-finite magnitude at ANY point makes the maximum non-finite, and it is
                        # refused below. (Python's max(), used until 8 Nov 2026, skipped a NaN at every point but the
                        # first: a field with one NaN attested a finite max_abs where its l2_norm was refused; batch
                        # 10J, beside item 4.)
                        out_val = float(np.max(np.abs(mag)))
                        how = "max |field| over the run's own nodal data"
                    else:                                # probe_values
                        if not probe_points:
                            raise AttestationError("probe_values requires probe_points")
                        # a probe the run's mesh does not cover reads NaN (probe_field reads each probe in an own cell
                        # that contains it, and extrapolates nothing): its data does not support that value
                        vals = probe_field(points, values, probe_points, cells)
                        if any(v is None or not math.isfinite(float(v)) for v in vals):
                            raise ValueError("the run's data does not cover every probe point; the requested values "
                                             "are not supported by it")
                        out_val = [float(v) for v in vals]
                        how = "the run's own nodal field read by its own cells"
                except ValueError as exc:
                    refused[name] = str(exc)[:300]
                    continue
                if not isinstance(out_val, list) and not math.isfinite(out_val):
                    refused[name] = f"computed '{quantity}' is not finite"
                    continue
                per[name] = out_val
                if left_out:
                    notes.append(f"array {name}{left_out}")
            if not per:
                why = "; ".join(f"{n}: {r}" for n, r in refused.items())
                raise AttestationError(f"job {job_id}: {why}" if len(refused) == 1 and field else
                                       f"job {job_id}: no point array of {path.name} gives '{quantity}' ({why})")
            try:
                _read = str(path.relative_to(Path(work_dir)))
            except ValueError:
                _read = path.name
            how = (how if len(names) == 1 else
                   f"{how}, for each of the file's {len(names)} point arrays by its name (none was named, so none is "
                   f"chosen)")
            if notes:
                how += "; " + "; ".join(notes)
            if refused and len(names) > 1:
                how += "; " + "; ".join(f"array {n} not attested: {r}" for n, r in refused.items())
            if series_why:
                how += (f"; read from {_read}, the last entry of its series ({series_why})" if not skipped else
                        f"; read from {_read}, the last entry of its series that holds a nodal field ({series_why}; "
                        f"{len(skipped)} later: {', '.join(skipped[:3])}{', ...' if len(skipped) > 3 else ''}, unreadable "
                        f"or without one)")
            else:
                how += f"; read from {_read}"
            one = next(iter(per.values())) if len(per) == 1 and len(names) == 1 else None
            return Attestation(
                job_id=job_id, quantity=quantity,
                value=one if not isinstance(one, list) else None,
                values=one if isinstance(one, list) else None,
                source_file=str(path), source_sha256=_sha256(path),
                field=", ".join(per), n_points=len(points), computed_by=how,
                created=time.time(), per_field=dict(per), refused_fields=dict(refused) or None)

    raise AttestationError(
        f"job {job_id}: no readable field artefact "
        f"({last_err or 'none found'}); nothing can be attested")


def verify_attestation(att: Attestation) -> tuple[bool, str]:
    """Re-check that the attested artefact has not changed since attestation."""
    p = Path(att.source_file)
    if not p.is_file():
        return False, "attested artefact no longer exists"
    if _sha256(p) != att.source_sha256:
        return False, "attested artefact changed after attestation"
    return True, "ok"


def require_attested(value_claimed, att: Attestation | None, *,
                     rel_tol: float = 1e-6, field: str = "") -> tuple[bool, str]:
    """Gate a claimed number against an attestation computed by openPASO.

    A claim with no attestation is refused outright. This is what makes
    fabrication unreachable rather than merely detectable.
    """
    if att is None:
        return False, ("REFUSED: no attestation. A reported value must be "
                       "computed by openPASO from a registered run's data output.")
    ok, why = verify_attestation(att)
    if not ok:
        return False, f"REFUSED: {why}"
    attested = att.value
    if attested is None and field and isinstance((att.per_field or {}).get(field), float):
        attested = att.per_field[field]              # a claim about one of the arrays attested by name
    if attested is None:
        return False, ("REFUSED: attestation carries no scalar value" + (
            f" for one array: it attests {len(att.per_field)} arrays by name ({att.field}); name the array the "
            f"claim is about" if att.per_field and len(att.per_field) > 1 else ""))
    try:
        claimed = float(value_claimed)
    except (TypeError, ValueError):
        return False, "REFUSED: claimed value is not a number"
    if not math.isfinite(claimed):
        return False, "REFUSED: claimed value is not finite"
    # Scale by the LARGER magnitude, with only a tiny floor to avoid division
    # by zero. A floor of 1.0 made every pair of small numbers compare equal:
    # a claim 8x the attested value passed. (Found by attack suite, fixed.)
    denom = max(abs(attested), abs(claimed), 1e-300)
    if abs(claimed - attested) / denom > rel_tol:
        return False, (f"REFUSED: claimed {claimed!r} is not the value openPASO "
                       f"computed from the run's data ({attested!r}, job "
                       f"{att.job_id}, {att.source_file})")
    return True, "attested"
