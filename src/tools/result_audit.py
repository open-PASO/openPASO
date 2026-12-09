"""audit_results — checks of the agent's own output files against each other and against what they state.

THE MEASURED FAILURE MODE (53 recorded runs with openPASO):
  * 53/53 read the knowledge; the advice channel works.
  * 51/53 execute solvers through run_bash. The verification machinery —
    residual checks in run_simulation, the critic gate, the new unsaved-work
    notice, verify_mesh_independence (used by 0/53) — hangs off tools the
    agents do not use. Every check we built sits on a road they do not drive.
  * Result: 37/54 deliver a complete answer, and most are WRONG in ways visible
    without any answer key: two runs' errors sit FLAT at ~5e-7 across all
    levels (solver tolerance floor — the task even says "converge to 1e-10"),
    one run converges at order 2 on a task that states order 3 (locking: the
    agent WROTE "mixed formulation" in its own header, built the mixed space,
    then assembled the plain form and solved that).

So the failure is not ignorance and not stubbornness: the agent reads, agrees,
writes the plan in its own comments — and nothing in the loop ever makes it
LOOK at whether what it produced matches what it planned. The critic reviews
the SETUP before the run. An independent check reviews the ANSWER after
delivery, against sealed truth. Nothing reviews the RESULT in between, and
the agent cannot see the sealed key, so it cannot check itself against truth
even if it tries.

THIS check needs no truth. It reads only what the agent itself produced —
error/QoI sequences per level — and answers three questions any numerate
reviewer would ask before delivering:
  1. Do successive levels actually approach each other? (self-convergence,
     no exact solution needed)
  2. At what observed order — and does that match the order you are about to
     CLAIM?
  3. Are the differences sitting at a floor (levels nearly identical), which
     means the thing limiting you is a tolerance, not the mesh?

It attaches to the RESULT, not to a run tool, so run_bash cannot bypass it.
"""
from __future__ import annotations

import csv as _csv
import json
import math
import hashlib
import re

from tools.interface_stats import REL_FLOOR as _RF0, coord_rel as _crel0, coord_tol as _ctol  # noqa: E402
# THE DIGITS A DOUBLE CARRIES, where a file states no printing: ceil(53 log10 2) = 16 significant digits, from the bits
# of a double's significand (sys.float_info.mant_dig = 53); derived, not chosen
_DOUBLE_DIGITS = math.ceil(__import__("sys").float_info.mant_dig * math.log10(2.0))
from pathlib import Path

# Directories openPASO itself creates. A stale zero-valued probe file in one of
# these once produced a NEAR-ZERO FIELD finding on verified-correct work, and
# only in runs that went through openPASO, which is why the search is filtered
# rather than naive.
_SCRATCH = {"simulation_outputs", "coupling", "meshes", "benchmark_results",
            ".git", "__pycache__", "runs", "runs_quarantine",
            # openPASO's own source layout: a cell once pointed audit_results at the
            # server's src tree and the ladder read core/instructions.py as a
            # participant script written from scratch
            "core", "tools", "backends", "src", "site-packages"}



# ── DELIVERABLE DISCOVERY WITHOUT A NAMING SCHEME ────────────────────────────
#
# A refinement study leaves level-indexed files behind,
# <kind>_level<k>[_<side>].<ext>, and the KIND is whatever the task told the
# agent to call them. Nothing here knows a task's names: the kind is read from
# the agent's own files and each file is classified by what it holds (a
# residual history, an interface trace, a field on probe points, a captured run
# log), so every check below works for any naming a task prescribes.
_LEVEL_FILE = re.compile(
    r"^(?P<kind>[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*?)_level(?P<k>\d+)"
    r"(?:_(?P<side>[A-Za-z0-9]+))?\.(?P<ext>[A-Za-z0-9]+)$")


def _level_files(work: Path, ext: str = "csv") -> list:
    """(path, kind, level, side) for every level-indexed file with that
    extension, outside openPASO's own scratch directories."""
    out = []
    for q in work.rglob(f"*level*.{ext}"):
        if not q.is_file():
            continue
        try:
            if _SCRATCH & set(q.relative_to(work).parts[:-1]):
                continue
        except ValueError:
            continue
        m = _LEVEL_FILE.match(q.name)
        if not m or m.group("ext").lower() != ext.lower():
            continue
        out.append((q, m.group("kind").lower(), int(m.group("k")),
                    m.group("side") or ""))
    return sorted(out, key=lambda t: str(t[0]))


def _is_backup(q: Path) -> bool:
    """A copy the writer or the agent moved aside (name.replaced-<time>, .bak, .orig, ~): never the
    script that runs. Measured: a finding read a backup 18 times in three cells, and a ladder took
    two copies in one side folder for the two participants. Nor is openPASO's participant library the
    contract writer puts beside a participant (_is_library)."""
    n = q.name
    return (".replaced-" in n or n.endswith((".bak", ".orig", "~")) or ".bak." in n or ".orig." in n
            or _is_library(q))


def _is_library(q: Path) -> bool:
    """A copy of openPASO's participant library beside a participant (contract_integrity.is_library_copy): a module
    the participant imports, never a script of the side (its text names 4C, field files and exports.json)."""
    try:
        from .contract_integrity import is_library_copy
        return is_library_copy(q)
    except Exception:                                       # noqa: BLE001
        return False


def _whole_or_cut(text, n: int) -> str:
    """A DISPLAYED TEXT IS WHOLE, OR IT SAYS THAT IT IS CUT: one rule for every reason this module puts into a reply.
    `text` whole where it has at most n characters; else its first words up to n characters and, in words, that it is
    cut and by how much. n is a display setting: it bounds a reply's length and decides nothing. Until this, ten
    replies cut a reason at 300 to 700 characters without saying so (two said it), and a reader could not tell a
    reason that ends from one that was cut."""
    text = str(text)
    if len(text) <= n:
        return text
    head = text[:n]
    head = head.rsplit(" ", 1)[0] if " " in head else head
    return f"{head} [cut here: {len(text) - len(head)} more characters]"


def _level_of(q: Path):
    m = _LEVEL_FILE.match(q.name)
    return int(m.group("k")) if m else None


def _side_of(q: Path) -> str:
    m = _LEVEL_FILE.match(q.name)
    return (m.group("side") or "") if m else ""


# A CODE'S OWN LOG, KNOWN BY THE HEADER THE CODE WRITES AT ITS TOP: one rule for any code whose log header is known, each
# measured. Such a file is that code's log ('raw', as a dump is), never a file of point values of the hand-in, whatever
# its name. Known:
#   FEBio: the files of its <logfile> (node_data, element_data) start "*Step  = <n>", then "*Time  = <t>" and
#   "*Data  = <the names data= gives>", one such block per step (FEBio 4.12 on this install: node_data and element_data
#   files of recorded runs, nodal_out.csv, elem_stress.csv, node_data_level<k>.csv, all so).
# Measured until then: FEBio's node log written per level as <name>_level<k>.csv was read as a file of point values in
# 13 of 56 FEBio runs ("YOUR SOLUTION ROW COUNT GROWS WITH THE LEVEL" leading the audit, the hand-in check NOT CHECKED as
# it could not read the file as a CSV), and one right hand-in was clean=False by it alone.
CODE_LOG_HEADERS = {"FEBio": re.compile(r"^\*Step[ \t]*=[ \t]*\d+[ \t]*$")}


def code_log_of(first_line: str) -> str:
    """The code whose own log starts with `first_line` (CODE_LOG_HEADERS), '' where no known header is it."""
    line = str(first_line or "").rstrip("\r\n")
    return next((code for code, pat in CODE_LOG_HEADERS.items() if pat.match(line)), "")


def _csv_role(q: Path, kind: str | None = None) -> str:
    """'history' | 'interface' | 'field' | 'raw' | 'weights' -- a code's own log by its header first (CODE_LOG_HEADERS),
    then from the kind word, then from the file's own header; a per-level weights file by its kind word (_weights_kind):
    the weights of a family's points, no field and no deliverable of any check (the catalogue's hand-in check reads its
    files by this role too)."""
    if kind is None:
        m = _LEVEL_FILE.match(q.name)
        kind = m.group("kind").lower() if m else ""
    if kind == "field":
        return "raw"      # openPASO's own per-participant dump, not a deliverable
    if _weights_kind(kind):
        return "weights"
    try:
        with open(q, errors="ignore") as fh:
            first = fh.readline()
    except OSError:
        first = None
    if first is not None and code_log_of(first):
        return "raw"      # a code's own log (CODE_LOG_HEADERS), not a deliverable
    if any(w in kind for w in ("resid", "hist", "iter", "converg")):
        return "history"
    if any(w in kind for w in ("iface", "interface", "seam", "coupl")):
        return "interface"
    if first is None:
        return "field"
    head = first.lower()
    cols = [c.strip().strip('"') for c in head.split(",")]
    if cols and cols[0].startswith("iter"):
        return "history"
    if any(c in ("qn", "q_n", "q", "flux", "normal_flux", "traction", "tn",
                 "t_n") or c.startswith(("q_", "flux", "traction"))
           for c in cols):
        return "interface"
    return "field"


def _paired_iface(ga, gb):
    """(ga', gb', None): two interface file readings (points, values, fluxes) cut to the
    points both list and put in one order -- paired by where the points are
    (quality_checks.pair_interface_points), whatever order or number of rows each file
    has: the same points, one file's points among the other's, or the same points but
    for the interface ends one file leaves out. (None, None, why) where they share no
    such support. MEASURED: a pairing that refused two files of unequal length, or
    paired rows by index, compared a conforming seam's interior against nothing, or
    different points against each other."""
    try:
        qc = _qc()
        cor = qc.interface_correspondence([tuple(p) for p in ga[0]], [tuple(p) for p in gb[0]])
    except Exception as e:                                 # noqa: BLE001
        return None, None, f"their points could not be read ({type(e).__name__})"
    if cor.get("kind") is None:
        return None, None, str(cor.get("why") or "their points could not be read")
    ia, ib = list(cor["ia"]), list(cor["ib"])
    if len(ia) < 2 or (cor["kind"] == "different" and cor["only_a"] and cor["only_b"]):
        return None, None, (f"the two files list different points ({len(ia)} in common, "
                            f"{len(cor['only_a'])} and {len(cor['only_b'])} that only one of them "
                            f"lists inside the other's extent), so they cannot be compared point "
                            f"by point")
    return (tuple([t[i] for i in ia] for t in ga), tuple([t[j] for j in ib] for t in gb), None)


def _history_files(work: Path) -> list:
    return [q for q, kind, _k, _s in _level_files(work)
            if _csv_role(q, kind) == "history"]


def _field_files(work: Path) -> list:
    return [q for q, kind, _k, _s in _level_files(work)
            if _csv_role(q, kind) == "field"]


# A PER-LEVEL WEIGHTS FILE IS NO FILE OF THE FIELD'S VALUES: one named for a weights key, <kind>_weights_level<k>.csv
# (the weights of the points of the <kind>_level<k> files, the key's form catalogue_inputs.is_declaration reads; the
# hand-in list's item 3, "solution_weights"); _csv_role gives it its own role, which every check reads. Measured,
# development round 22, SK2 397B s3: its per-level weights files,
# the same at every level, were read as a solution, "YOUR SOLUTION IS IDENTICAL ACROSS DISTINCT MESH LEVELS" led the
# reply of a correct result, the dump-first finding listed "w of your solution_weights files" among the files of point
# values that converge, the convergence finding of that family asked for "solution_weights_weights" (the agent declared
# it), and the catalogue's hand-in check, which could not run on them, made the audit say NOT CHECKED
def _weights_kind(kind) -> bool:
    k = str(kind or "").lower()
    return k.endswith("_weights") and len(k) > len("_weights")


def _interface_files(work: Path, sided: bool = False) -> list:
    return [q for q, kind, _k, s in _level_files(work)
            if _csv_role(q, kind) == "interface" and (s or not sided)]


def _level_logs(work: Path, k: int | None = None) -> list:
    return [q for q, _kind, kk, _s in _level_files(work, "log")
            if k is None or kk == k]


# A line stating the number of degrees of freedom, in the spellings solvers
# and their users actually print.
# THE RESIDUALS A CONVERGED LEVEL'S COUPLING HISTORY HOLDS, DERIVED (batch 10Q items 7 and 11, 12 Nov 2026; the math
# referee's fourth pass, B; Christian Cyron's fourth review, N5). A row of a coupling history holds one iteration's
# stop-test residual: the relative change of the data passed between the sides since the iteration before (spec 6.2).
# Iteration 1 has none (couple's history file omits its row; a NaN where a writer keeps it). The first residual,
# iteration 2's, is the first exchange, and one exchange cannot tell a converged level from sides whose exports did not
# respond to their imports: spec 6.7, "a fixed point reached at once is not a converged level". So the stop test of a
# converged level holds at a later residual: TWO RESIDUALS AT LEAST (iteration 3 or later). Counted in finite
# residuals, not in rows, so that a history that keeps iteration 1's empty row and one that omits it count alike. It
# decides no label (the label is couple_levels' and the catalogue's): with the stop test held at the history's end it
# marks a coupled level done (levels_done: which ladder step is named next, whether the hand-in's summary and level
# count are due, whether the served contract may still be restored), and a shorter history is named (residual_findings,
# COUPLING HISTORY TOO SHORT); couple's own lead reads the same count (consolidated._level_not_a_coupled_result). Until
# then a stated setting, _HISTORY_ROWS_OF_A_COUPLED_LEVEL = 3, not derived, counted rows: three residuals in
# residual_findings, three rows with or without iteration 1's in the ladder.
RESIDUALS_OF_A_CONVERGED_LEVEL = 2

_DOF_LINE = re.compile(
    r"^\s*(?:N_?DOFS?|DOFS?|NUM(?:BER)?_?(?:OF_?)?_?DOFS?|DEGREES OF FREEDOM)"
    r"\s*[=:]\s*(\d+)\s*$", re.I | re.M)

# HOW A CODE'S OWN LINES REACH A RUN LOG is one served text, tools.workspace_advisor.CONSOLE_ROUTES, said through
# _code_routes by every finding here that states it (the run-log findings, the ladder's step).

# the kind word of the console capture couple_levels keeps beside each side's exports (participant_output_level<k>.log;
# consolidated.couple, iface_level): openPASO's own file, no deliverable of the side (completeness_findings)
_OWN_CAPTURE_KIND = "participant_output"


def _carries_dof_line(q: Path) -> bool:
    """Whether the file carries the run-log contract's line `NDOF = <n>` (_DOF_LINE)."""
    try:
        return bool(_DOF_LINE.search(q.read_text(errors="ignore")))
    except OSError:
        return False


def _run_log_kinds(entries) -> set:
    """The kind words of the run-log families among `entries` ((path, kind, level, side) of per-level .log files, as
    _level_files reads them), G2' (development round 3, 18 Nov 2026): a family is a side's run log where one of its
    members carries the run-log contract's line and it is no capture openPASO's own tools write. The one rule the
    completeness finding and the run-log contract finding read."""
    return {kind for q, kind, _k, _s in entries if kind != _OWN_CAPTURE_KIND and _carries_dof_line(q)}

_SUMMARY_HINT: dict = {}


def _summary_file(work: Path, hint=None):
    """The agent's summary/answer file: the caller's hint when it gave one
    (the harness knows which file it just saw written), else the shallowest
    non-empty text file whose name says result, summary, report or answer."""
    hint = hint or _SUMMARY_HINT.get(str(work))
    if hint:
        hp = Path(hint)
        if hp.is_file():
            return hp
    cands = []
    for q in work.rglob("*"):
        if not q.is_file() or q.suffix.lower() not in (".txt", ".md", ""):
            continue
        try:
            rel = q.relative_to(work)
        except ValueError:
            continue
        if _SCRATCH & set(rel.parts[:-1]):
            continue
        if not re.search(r"result|summary|report|answer", q.stem, re.I):
            continue
        try:
            nonempty = q.stat().st_size > 0
        except OSError:
            continue
        cands.append((0 if nonempty else 1, len(rel.parts), q.name.lower(), q))
    return min(cands)[3] if cands else None


# the words of a report that the work was not completed: it hands in no result and claims no file
_NOT_COMPLETED = re.compile(r"COULD[_ ]NOT[_ ]COMPLETE", re.I)


def _hand_in_made(work: Path) -> bool:
    """THE HAND-IN IS BEING MADE: the agent's summary (_summary_file) is written and does not report that the work was not
    completed (_NOT_COMPLETED)."""
    try:
        s = _summary_file(work)
        text = Path(s).read_text(errors="ignore") if s is not None else ""
    except OSError:
        return False
    return bool(text.strip()) and not _NOT_COMPLETED.search(text)


def _sequences_from_workdir(work: Path) -> dict[str, list[float]]:
    """Pull per-level scalar sequences out of whatever the agent wrote.

    Looks for the common shapes seen across the recorded runs: summary-file
    fields (ERRORS_UX = a, b, c / L2_ERRORS = ...), per-level csv/json files
    with a recognisable error/qoi column. Returns {label: [level values]}.
    """
    seqs: dict[str, list[float]] = {}
    rt = _summary_file(work)
    if rt is not None and rt.is_file():
        for line in rt.read_text(errors="replace").splitlines():
            m = re.match(r"\s*([A-Za-z0-9_]+)\s*=\s*(.+)$", line)
            if not m:
                continue
            label = m.group(1).upper()
            # Only ERROR-LIKE labels. Scanning every "NAME = a, b, c" line
            # meant the task's own mesh line (H = 0.125, 0.0625, 0.03125)
            # read as an error sequence converging at exactly 1.00 and
            # produced ORDER MISMATCH on correct work, advising the one
            # change every task forbids; and a RESIDUALS line at the 1e-10
            # the task REQUIRES read as a tolerance FLOOR, advising the agent
            # to loosen a tolerance it was told to tighten.
            if not any(k in label for k in ("ERROR", "ERR", "L2", "LINF",
                                            "DIFF", "RESID_ERR")):
                continue
            vals = re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", m.group(2))
            if len(vals) >= 3:
                try:
                    seq = [float(v) for v in vals]
                    if all(math.isfinite(v) for v in seq):
                        seqs[m.group(1)] = seq
                except ValueError:
                    pass
    return seqs


def _is_participant_dir(d: Path) -> bool:
    """True when this directory is one participant's own work dir.

    That is what makes two same-named per-level files two SIDES rather than a
    collision: each participant runs in its own directory and dumps there.
    """
    try:
        return (d / "config.json").is_file() or any(
            ".replaced-" not in q.name for q in d.glob("participant*.py"))
    except OSError:
        return False


def _sequences_from_level_csvs(work: Path, sources: dict | None = None,
                               vectors: dict | None = None) -> dict[str, list[float]]:
    """Self-convergence from per-level CSVs on a common probe grid.

    The naming convention a task prescribes fixes ONE probe grid across
    levels, so files like <kind>_level{1,2,3}.csv join on coordinates. With
    no exact solution the per-level 'value' is the max successive difference
    per field: |u_l - u_l+1| shrinking at order p is the self-convergence
    signature of a study converging at order p (Richardson). Also returns each
    field's finest-level magnitude, because a near-zero field is its own
    finding.
    """
    import csv as _csv
    import re as _re

    # ONE GROUP PER (KIND, SIDE), NOT ONE PER LEVEL NUMBER.
    #
    # This globbed *level{i}*.csv and refused to proceed when more than one
    # file matched. On a SINGLE-CODE result set that is right. On a COUPLED one
    # every level has five matches — solution_level1_A, solution_level1_B,
    # interface_level1_A, interface_level1_B, residual_level1 — so the audit
    # reported AMBIGUOUS INPUT and found zero sequences. Every check it exists
    # for (near-zero field, tolerance floor, order, monotonicity) was therefore
    # dead on every coupled problem, which is half the recorded runs and
    # the half that counted for nothing.
    #
    # Measured on one recorded run: the agent delivered three levels of
    # identically zero displacement, the audit said "ambiguous" instead of
    # "your field is zero", and the run reached the independent check, which
    # read it as fabricated, with no run behind it. The gate had the data and
    # did not look at it.
    #
    # The task's naming convention names the sides, so the grouping is not a
    # guess: <kind>_level<k>[_<side>].csv. Ambiguity is still refused, but only
    # when two files claim the SAME (kind, level, side).
    _PAT = _re.compile(r"^(?P<kind>[A-Za-z_]+?)_level(?P<k>\d+)"
                       r"(?:_(?P<side>[A-Za-z0-9]+))?\.csv$")
    # RECURSIVE, MINUS OUR OWN SCRATCH. This globbed the TOP LEVEL only,
    # because rglob once picked openPASO's own directories — benchmark_results/,
    # coupling/, meshes/, simulation_outputs/, all created by openPASO itself and
    # all sorting before solution_*.csv — and a stale zero-valued probe file
    # there produced a NEAR-ZERO FIELD finding on verified-correct work, and
    # only in runs that went through openPASO. The restriction fixed that and
    # introduced a blind spot: one recorded run wrote its 15 files into
    # level1/, level2/, level3/, and the audit found ZERO sequences and
    # returned clean=True on a full result set. Name the directories to skip
    # instead of refusing to descend at all.
    groups: dict[tuple, dict[int, list]] = {}
    resid_files: list = []
    for q in work.rglob("*level*.csv"):
        if not q.is_file():
            continue
        if _SCRATCH & set(q.relative_to(work).parts[:-1]):
            continue
        m = _PAT.match(q.name)
        if not m:
            continue
        kind = m.group("kind").lower()
        if kind == "field":
            # openPASO's own per-participant raw dump (field_level<k>.csv, one per
            # side's work dir), not a deliverable. Two sides writing the same
            # name at the same depth read as AMBIGUOUS INPUT on verified-correct
            # work (measured on a real coupled rebuild) -- so it is not a
            # sequence.
            continue
        _role = _csv_role(q, kind)
        if _role == "weights":
            continue                      # a per-level weights file: no field on a grid, no sequence
        if _role == "history":
            # NOT SKIPPED ANY MORE — see _residual_findings below. It is not a
            # field on a grid, so it does not join the per-level sequences, but
            # it is the single file that decides a third of coupled outcomes
            # and the audit used to look straight past it.
            resid_files.append(q)
            continue
        key = (kind, (m.group("side") or "").upper())
        groups.setdefault(key, {}).setdefault(int(m.group("k")), []).append(q)

    # SHALLOWEST WINS, and only a TIE is ambiguous.
    #
    # The deliverable belongs in the work dir; a copy deeper down is a
    # byproduct. Every deal.II run keeps one — cmake builds in build/ and the
    # solver writes its CSVs beside the binary — so descending made three
    # verified-correct runs report AMBIGUOUS INPUT, which is exactly the false
    # alarm the old top-level-only rule was protecting against. Depth decides
    # it without having to enumerate every scratch directory a backend might
    # invent; genuine ambiguity (two files at the SAME depth for one slot) is
    # still refused.
    dup: list = []
    split: dict[tuple, dict[int, list]] = {}   # side recovered from the directory
    drop: list = []
    for k, byl in groups.items():
        for lv, qs in list(byl.items()):
            if len(qs) == 1:
                continue
            depth = {q: len(q.relative_to(work).parts) for q in qs}
            shallowest = min(depth.values())
            keep = [q for q in qs if depth[q] == shallowest]
            if len(keep) > 1:
                # THE SIDE IS IN THE DIRECTORY WHEN IT IS NOT IN THE NAME.
                #
                # The served per-level dump writes interface_level<k>.csv into
                # each participant's OWN work dir, so a two-sided run has two
                # files with one name at one depth and they tie here. That is
                # not a collision, it is the normal layout -- `field` was
                # already skipped for this exact reason, and `interface` was
                # not, so a correct coupled set was refused.
                #
                # MEASURED, and it cost a whole cell: one run was told to
                # "remove the stale ones", deleted a side's files, and the next
                # audit found ZERO sequences -- so the divergence in its own
                # ladder (self-differences growing five-fold per level) was
                # never reported and the run submitted a diverging answer as
                # final. Split by the directory instead of refusing, which
                # recovers both sides rather than discarding both.
                by_dir = {q.parent: q for q in keep}
                if len(by_dir) == len(keep) and all(
                        _is_participant_dir(d) for d in by_dir):
                    for d, q in by_dir.items():
                        split.setdefault((k[0], d.name.upper()), {})[lv] = [q]
                    drop.append((k, lv))
                    continue
                dup.append(f"{k[0]}{'_' + k[1] if k[1] else ''} level {lv}: "
                           f"{sorted(str(x.relative_to(work)) for x in keep)}")
            byl[lv] = keep
    for k, lv in drop:                       # the tied slot became one slot per side
        groups[k].pop(lv, None)
    for k, byl in split.items():
        groups.setdefault(k, {}).update(byl)
    groups = {k: v for k, v in groups.items() if v}
    if dup:
        return {"__ambiguous__": dup}

    out_all: dict[str, list[float]] = {}
    for key in sorted(groups):
        seq = _one_sequence(groups[key], key, _csv, sources, vectors)
        out_all.update(seq)
    return out_all


def points_key_decimals(files, points) -> int:
    """THE DECIMALS A FAMILY OF PER-LEVEL FILES JOINS ITS POINTS BY, at the files' coordinate identity: the digits the
    files print (catalogue_inputs._digits, the fewest of them), the points' extent and largest coordinate
    (interface_stats.coord_tol, _identity_decimals), no fixed number of decimals. The one construction of the join of a
    family's levels (_one_sequence) and of the hand-in check's lookup of the weights its points are declared with
    (catalogue_inputs._hand_in_level; H1, development round 3, 18 Nov 2026)."""
    import numpy as np
    from core.catalogue_inputs import _digits as _dg_files
    nds = [n for n in (_dg_files(Path(f)) for f in files) if n]
    X = np.asarray(points, float)
    X = X.reshape(len(X), -1) if X.size else X
    span = float(np.ptp(X, axis=0).max()) if X.size else 0.0
    return _identity_decimals(_ctol(min(nds) if nds else None, span or 1.0, X if X.size else []))


# the words of file_points_weights where no config.json declares the weights of a family's points: an absence, which the
# hand-in check's pointwise rule answers, as against a declared table that a lookup could not read (H1)
WEIGHTS_NOT_DECLARED = "carry no declared weights"


def _identity_decimals(tol: float) -> int:
    """THE COORDINATE IDENTITY AS DECIMALS: the decimals coordinates are rounded to so that two copies of one within the
    identity `tol` (a distance: interface_stats.coord_tol of their digits, extent and coordinates, the one definition)
    get one key."""
    m = float(tol) if tol and math.isfinite(float(tol)) and float(tol) > 0.0 else _crel0(None)
    return max(0, int(-math.floor(math.log10(m))))


def _one_sequence(by_level: dict, key: tuple, _csv, sources: dict | None = None,
                  vectors: dict | None = None) -> dict[str, list[float]]:
    """The original per-level analysis, for ONE (kind, side) group. `sources`, when given,
    receives the finest-level file each tag's magnitudes were read from; `vectors`, when given,
    receives {(kind, side, field): [values of each level at the points every level shares]} for
    the catalogue's convergence check (a vector field by its components: ux, uy -> u)."""
    kind, side = key
    tag = f"{kind}_{side}" if side else kind
    levels: list[dict] = []
    read: list = []                           # the file each level was read from
    for i in range(1, 9):
        # TOP LEVEL ONLY. rglob + sorted(cands)[0] picked the
        # lexicographically first PATH, so openPASO's own scratch directories —
        # benchmark_results/, coupling/, meshes/, simulation_outputs/, all
        # created by openPASO itself and all sorting before solution_*.csv — won
        # over the agent's real output. A stale zero-valued probe file left by
        # a failed first run then produced a NEAR-ZERO FIELD finding on
        # verified-correct work, and only in runs that went through openPASO.
        cands = by_level.get(i) or []
        if not cands:
            break
        rows = []
        try:
            with open(sorted(cands)[0]) as fh:
                r = _csv.DictReader(fh)
                # Headers arrive as "x, y, u" — WITH spaces. Unstripped, " y"
                # passed the coordinate filter and became a data field, and
                # the join key collapsed to (x, 0) for every row, comparing
                # unrelated rows between levels. That single character made
                # 10 of 22 verified-correct runs flag as ORDER MISMATCH.
                norm = {(c or "").strip(): c for c in (r.fieldnames or [])}
                fields = [k for k in norm
                          if k and k.lower() not in ("x", "y", "z")]
                if "x" not in norm or "y" not in norm:
                    break                     # no coordinates: cannot join
                # z joins the key when present: with only (x, y), every 3D
                # column of points collapses onto one key and the three 3D
                # problems false-alarmed exactly like the whitespace bug.
                zc = norm.get("z")
                for row in r:
                    rows.append(((float(row[norm["x"]]), float(row[norm["y"]]), float(row[zc]) if zc else 0.0),
                                 {f: float(row[norm[f]]) for f in fields if row.get(norm[f]) not in (None, "")}))
        except (OSError, ValueError):
            break
        if rows:
            levels.append(rows)
            read.append(sorted(cands)[0])
            if sources is not None:
                sources[tag] = sorted(cands)[0]
    if not levels:
        return {}
    # THE JOIN OF THE LEVELS' ROWS, at the files' coordinate identity: the digits they print (the fewest of them), the
    # rows' extent and largest coordinate (interface_stats.coord_tol, _identity_decimals), no fixed number of decimals
    _xyz = [xyz for lv in levels for xyz, _v in lv]
    key_decimals = points_key_decimals(read, _xyz)
    levels = [{tuple(round(c, key_decimals) for c in xyz): vals for xyz, vals in lv} for lv in levels]
    # A ZERO FIELD IS VISIBLE AT LEVEL ONE, AND THAT IS WHEN IT IS WORTH
    # SAYING. This returned {} below three levels, so the NEAR-ZERO check —
    # the cheapest catch in the audit and the one that names an unwired load —
    # stayed silent exactly while the agent still had the budget to fix it.
    # Self-convergence genuinely needs three levels; a magnitude does not need
    # any. Emit the magnitude from whatever exists and the differences only
    # when there are enough levels to form them.
    if len(levels) < 3:
        out: dict[str, list[float]] = {}
        fields = sorted({f for lv in levels for v in lv.values() for f in v})
        for f in fields:
            _vf = [v[f] for v in levels[-1].values() if f in v]
            if not _vf:
                continue                  # A COLUMN THE FINEST LEVEL'S FILE DOES NOT HOLD HAS NO MAGNITUDE (below)
            mag = max(abs(x) for x in _vf)
            out[f"magnitude_{tag}_{f}"] = [mag]
            if mag > 0:
                out[f"spread_{tag}_{f}"] = [(max(_vf) - min(_vf)) / mag]
        return out
    out: dict[str, list[float]] = {}
    fields = sorted({f for lv in levels for v in lv.values() for f in v})
    if vectors is not None:
        # the points every level holds, each field's components together
        shared = [k for k in levels[0] if all(k in lv for lv in levels)]
        # one physical field per DECLARED column group (interface_stats.field_groups, the catalogue's rule: ux, uy[,
        # uz] one displacement, T a field of its own)
        from tools.interface_stats import field_groups as _fg
        groups_f: dict = _fg(fields)
        for base, comps in groups_f.items():
            pts = [k for k in shared if all(c in lv[k] for lv in levels for c in comps)]
            if len(pts) >= 3:
                # the field at the points every level shares, one row per point (a vector by its components)
                vectors[(kind, side, base)] = {"points": pts, "files": list(read), "key_decimals": key_decimals,
                                               "levels": [[[lv[k][c] for c in sorted(comps)] for k in pts]
                                                          for lv in levels]}
    for f in fields:
        diffs = []
        for a, b in zip(levels, levels[1:]):
            common = [k for k in a if k in b and f in a[k] and f in b[k]]
            if len(common) < 4:
                diffs = []
                break
            # RMS, not max: over ~2000 probe points the max difference is
            # dominated by a single worst point and its decay is noisy; the
            # RMS decays at the field's true self-convergence rate. The max
            # variant mis-flagged a verified-correct run.
            import math as _m
            # A VALUE TOO LARGE TO SQUARE IS NOT A DIFFERENCE TO RANK: measured on one recorded run, its
            # levels' squared differences overflowed and the whole audit raised instead of reporting.
            try:
                diffs.append(_m.sqrt(sum((a[k][f] - b[k][f]) ** 2
                                         for k in common) / len(common)))
            except (OverflowError, ValueError):
                diffs = []
                break
        if len(diffs) >= 2 and all(d > 0 for d in diffs):
            out[f"selfdiff_{tag}_{f}"] = diffs
        # A COLUMN THE FINEST LEVEL'S FILE DOES NOT HOLD HAS NO MAGNITUDE, not one of 0 (development round 22's code on
        # the served per-level side folders: a family read side A's own dump, columns u and q, at level 1 and the
        # result's interface_level<k>_A.csv, columns u and qn, at levels 2 and 3; q's magnitude defaulted to 0, and the
        # near-zero check said "interface_level3_A.csv column `q` is exactly 0 at every point" of a file without q)
        _vf = [v[f] for v in levels[-1].values() if f in v]
        if not _vf:
            continue
        mag = max(abs(x) for x in _vf)
        out[f"magnitude_{tag}_{f}"] = [mag]
        if mag > 0:
            out[f"spread_{tag}_{f}"] = [(max(_vf) - min(_vf)) / mag]
    return out



def _uniform_finding(work: Path, label: str, seq: list, sources: dict, col: str, tag: str,
                     mag: float) -> dict | None:
    """The UNIFORM FIELD finding for a column that holds one value at every probe point, or None.

    AN INTERFACE TRACE IS NOT THE FIELD. Measured on a coupled round: a side whose temperature
    varies only across the gap to its partner exports a trace and a flux that are uniform along
    the interface -- the right answer when nothing varies along it -- and UNIFORM FIELD led the
    hand-in screen of three right sides. An interface column is judged by the side's own field
    dump: a field that varies is not a constant, whatever its trace along one line does. A side
    that imported nothing is said to have imported nothing, as the NEAR-ZERO finding does."""
    finding = (f"UNIFORM FIELD: {col} on {tag} holds ONE value ({mag:.3e}) at "
               f"every probe point of the finest level. That is not a solution "
               f"but a constant -- a solve that no Dirichlet condition reached "
               f"(uniform, and usually astronomical), or a column filled from one "
               f"number. Nothing computed from this column is evidence; find the "
               f"run that produced it before anything else.")
    src = sources.get(tag)
    if src and Path(src).name.lower().startswith("interface"):
        side = Path(src).parent
        if not _is_participant_dir(side):              # a delivered file: the side its name carries
            want = tag.rpartition("_")[2].upper() if "_" in tag else ""
            side = _side_folder(work, want)
        dumps = sorted(side.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime) if side else []
        vals = []
        if dumps:
            try:
                h, rows = _read_named_csv(dumps[-1])
                vc = next((i for i, c in enumerate(h) if c not in ("x", "y", "z")), None)
                vals = [r[vc] for r in rows] if vc is not None else []
            except (OSError, ValueError, IndexError):
                vals = []
        peak = max((abs(v) for v in vals), default=0.0)
        if vals and peak > 0 and max(vals) - min(vals) > _RF0 * peak:
            return None                      # the side's field varies; its trace along one line may not
        none_in = side is not None and not (side / "imports.json").is_file()
        if not vals:
            return {"sequence": label, "values": seq, "informational": True, "finding": (
                f"UNIFORM INTERFACE COLUMN NOT JUDGED: {col} on {tag} holds one value ({mag:.3e}) along "
                f"the interface, which is right where nothing varies along it, and no field_level<k>.csv "
                f"of that side holds its field to tell."
                + "".join(f" Not read: {u}." for u in [_unread_files(dumps[-1:], work)] if u)
                + (" That side has no imports.json either." if none_in else ""))}
        if none_in:
            finding += (" This side has no imports.json: a side that imported nothing holds its "
                        "first-iteration fallback on the interface, so that column can be the "
                        "fallback itself.")
    return {"sequence": label, "values": seq, "priority": 6, "finding": finding}


# A SIDE IS RUN ALONE WITH NO imports.json, NEVER ON ONE WRITTEN BY HAND. The texts that tell how to test a side
# alone asked for a synthetic imports.json with values that are not zero. Measured on 30 coupled runs: 18 wrote
# that file by hand (52 files), and in 11 of the 18 one was refused by the reader of the partner's trace (a degree-2
# cell's node order, a cell naming a node outside the interface); a three-dimensional import, with its face cells,
# is further from what a hand writes. The driver hands every side of a coupling's first iteration an empty
# import where no earlier level seeds it (core/coupling_driver.py: the sides run in turn, each on its partners'
# exports of the iteration before; a level seeded by the level before starts every side on that level's converged
# exports), so every contract runs without one; the first import that is not zero is the partner's own export, written by the
# coupling, and the served EXPORT SELF-CHECK reads it there. One clause says so, in every text that runs a side
# alone (the ladder's steps here; the writer's brief, the first brief and the defect brief in consolidated.py).
RUN_ALONE = ("with no imports.json beside it (a leftover one deleted: a side with no import takes its fallback "
             "value on the interface, as every side of a coupling's first iteration does where no earlier level seeds it, "
             "and the coupling "
             "writes every later import, none is written by hand)")
# ONE COMMAND RUNS A SIDE'S SCRIPT, KEEPS ITS LOG AND SHOWS IT (the brief's run step and the ladder's steps say
# the same command: the interpreter before it is the code's own). {script} is the script's file name.
RUN_ONE_COMMAND = "{script} > standalone_run.log 2>&1; echo exit code $?; cat standalone_run.log"


def run_one(script: str) -> str:
    """The one command (RUN_ONE_COMMAND) as a ladder step states it: the code's own interpreter before it, which the
    briefs give by its path."""
    return "`<that code's own interpreter> " + RUN_ONE_COMMAND.format(script=script) + "`"


# THE LIST A couple_levels CALL TAKES: the participants prepare_coupling returns (the must-read, which follows that
# call, says "returned"). In the present, so that the step is true of a participant written by
# write_participant_contract with no prepare_coupling call too, as the ladder's step 1 lets one side's be: called
# then, prepare_coupling returns the list and changes no file of the side (measured: it adds the side's problem file
# beside config.json). couple()'s reply, which knows the list it was called with, puts it in this place
# (consolidated.couple)
THE_LIST = "<the list prepare_coupling returns>"


# after a coupling the side's folder holds the partner's real data: a defect found there is mended on them
RUN_ON_THE_COUPLINGS_IMPORT = ("on the imports.json the coupling left beside it (none there: " + RUN_ALONE + ")")


# ── THE AUTHORING RULE, WITH THE DECLARED SIDES PUT IN ──────────────────────────────────────────────────────────────
# A side's script (prepared, written, run alone, checked alone) is one body of work, and the coupling of sides that
# share an interface is one. No agent context carries a side's script together with another side's script or with the
# coupling; the agent that holds the task carries the coupling, where there is one, and the hand-in. Two sides put in:
# the task holder carries the coupling, so each side's script is a worker's. One side put in: there is no other script
# and no coupling, the rule separates nothing, and the script is written where the task is.
# EVERY TEXT WHOSE CONTENT DEPENDS ON THE NUMBER OF SIDES IS WORDED HERE, from the sides a session declares: the header
# of a side's brief in prepare_coupling's reply, the brief's last lines, that reply's "next", and the addressee of a
# ladder step and of a defect's fix. Until then each was
# picked from two literals by a flag, and the one-side forms asked for a worker for the one script, spoke of an
# orchestrator and carried a block for the task's data, which crosses no context boundary there. Measured on 48
# one-code runs under those forms: a worker wrote the script in 8, and 7 of the 8 were briefed in the task holder's own
# words; on 30 coupled runs every side was handed to a worker. The ladder handed every step to a sub-agent, the
# coupling call and the summary too; in those 30 coupled runs 54 of the 56 workers were started before the first
# coupling call, each for a side's script, and no worker's task named a coupling call, a level's files or the summary.
def authoring(sides, coupled: bool | None = None) -> dict:
    """The words of the authoring rule for the declared `sides` (their names; `coupled`: whether they share an
    interface, by default where there is more than one). Returns
      "sides", "coupling": the names, and whether a coupling exists;
      "worker"(side): the rule itself -- True where the side's script would share the task holder's context with
        another side's script or with the coupling, so that a worker carries it;
      "leaves": the file a side's run alone leaves (exports.json where it has a partner, else its level-1 dump);
      "header"(side, contract): the line above the side's brief in prepare_coupling's reply;
      "data"(side): where the script's author takes the side's data from, for the brief's settings step;
      "tail"(side, folder, root): the brief's last lines -- its check, and, where the brief crosses to a worker, the
        block that carries the side's part of the task with it;
      "next"(prepared): prepare_coupling's next step, for the sides that call prepared;
      "step"(n, what, brief, body, as_is, then): a ladder step -- `body` "script" for a step of a side's script, which
        is its author's; anything else ("coupling", "hand-in", "declaration") is the task holder's own for every
        number of sides; `then`: what the task holder does itself once the author's part is done;
      "fix"(n, head, who, where, defect): the ladder step a defect of the result replaces;
      "held"(head, who): the last step while a finding holds the summary;
      "mend"(core, check): the one next action while a fault is open in a side's script."""
    names = [str(s) for s in sides]
    coupling = (len(names) > 1) if coupled is None else bool(coupled)

    def worker(side=None) -> bool:
        """What the task holder carries beside the side's script: every other side's script, and the coupling."""
        return bool([s for s in names if s != str(side)] if side is not None else names[1:]) or coupling

    leaves = "exports.json" if coupling else "field_level1.csv"

    def header(side, contract) -> str:
        return (f"BRIEF FOR SIDE {side} ({contract}) -- "
                + (f"pass the text between the two lines WHOLE as spawn_subagent(role='worker', task=<that text>), "
                   f"its last <...> block replaced by side {side}'s data copied from your task" if worker(side) else
                   "its script is yours, and the text between the two lines is its task") + ":")

    def data(side) -> str:
        return "from the data block below" if worker(side) else "from your task"

    def tail(side, folder, root) -> list:
        w = worker(side)
        lines = [f"CHECK: {Path(folder) / leaves} exists and the script exited 0."
                 + (" Report DONE, or the exact error line from standalone_run.log." if w else "")
                 + f" WITHOUT {leaves}, " + ("the orchestrator calls" if w else "call")
                 + f" audit_results(work_dir='{root}'), never a give-up: its "
                 + ("next_step is the next worker's brief." if w else "reply names what is missing.")]
        if w:       # the brief crosses a context boundary, so it carries the side's part of the task with it
            lines.append(f"THIS SIDE'S DATA, copied from the task word for word -- geometry and interface position, "
                         f"equations and coefficients, source terms as written, boundary values, the level-1 mesh, "
                         f"the file names the task prescribes for this side:\n<SIDE {side}'S DATA FROM YOUR TASK>")
        return lines

    def next_(prepared) -> str:
        prepared = [str(s) for s in prepared]
        handed = [s for s in prepared if worker(s)]
        own = [s for s in prepared if not worker(s)]
        missing = [s for s in names if s not in prepared]
        n = len(names)
        every = "the side has" if n == 1 else "both sides have" if n == 2 else f"all {n} sides have"
        files = "the participant file's path" if n == 1 else f"the {'two' if n == 2 else n} participant files' paths"
        out = []
        if missing:
            out.append(f"Side{'s' if len(missing) > 1 else ''} {', '.join(missing)} of this session "
                       f"{'are' if len(missing) > 1 else 'is'} not prepared yet: prepare_coupling(sides=[...]) "
                       f"returns {'their briefs' if len(missing) > 1 else 'its brief'}.")
        if handed:
            out.append("Spawn one worker per side, in order: spawn_subagent(role='worker', task=<that side's "
                       "brief, its last <...> block replaced by the side's data copied from your task>). "
                       f"If a worker returns WITHOUT {leaves}, call audit_results(work_dir=<your working "
                       "directory>): its next_step is the next worker's brief, and the worker's run left its "
                       "output in that side's standalone_run.log.")
        if own:
            out.append("Write the side's script as its brief says. "
                       "If the run leaves no field_level<k>.csv, call audit_results(work_dir=<your working "
                       "directory>): its reply names what is missing, and the run left its output in the "
                       "side's standalone_run.log.")
        # the critic's review, the levels and the hand-in are the task holder's own, for every number of sides
        out.append(f"When {every} " + ("written exports.json" if coupling else "run standalone")
                   + f", give a critic {files}, put its review on record with submit_critic_review(solver='couple', "
                     "findings=..., coupling_args={\"participants\": <the list above>, ...}), then "
                     "couple_levels(participants=<the list above>, levels=[...]"
                   + (", history_pattern=...) for the task's mesh sequence (couple for a single run)." if coupling else
                      ") for the task's mesh sequence (one participant: no history_pattern; couple for a single "
                      "run)."))
        return " ".join(out)

    def step(n, what, brief, body="script", as_is=True, then="") -> dict:
        if body == "script" and worker():
            hand = ("HAND THIS STEP TO A SUB-AGENT AS IS" if as_is else
                    "HAND THIS STEP TO A SUB-AGENT WITH THE <...> BLOCK REPLACED BY YOUR TASK'S OWN WORDS -- the "
                    "worker sees nothing else (measured: without them the script's source terms are placeholders)")
            text = (f"LADDER STEP {n} OF 6 -- {what}\n"
                    f"{hand}: spawn_subagent(role='worker', "
                    f"task=\"{brief}\"). The step ends when its check passes on disk; "
                    f"the sub-agent reports the exact error otherwise."
                    + (f" THEN, YOURS: {then}" if then else "")
                    + " Judge nothing about the whole task -- only this step.")
        else:
            text = (f"LADDER STEP {n} OF 6 -- {what}\n"
                    "THIS STEP IS YOURS" + ("" if as_is else ", ITS <...> BLOCK READ FROM YOUR TASK")
                    + f": {brief}" + (f" THEN: {then}" if then else "")
                    + " The step ends when its check passes on disk. Judge nothing about the whole task -- only "
                      "this step.")
        return {"step": n, "text": text, "brief": brief}

    def fix(n, head, who, where, defect) -> str:
        lead = (f"LADDER STEP {n} OF 6 -- NOT YET: {head}" + (f", side {who}" if who else "")
                + ". This is a defect of the result itself: no deliverable, run log, further level or summary is "
                  "written over it. ")
        mend_ = (f"{where}: the hand-in audit found this defect of the result: {defect} Fix it there, keep every "
                 f"served line of the contract").replace('"', "'")
        again = ("couple again every level it touches" if coupling else
                 "run every level it touches again (couple_levels)")
        check = "CHECK: audit_results(work_dir) names no such defect."
        if worker():
            return (lead + "HAND THIS FIX TO A SUB-AGENT AS IS: "
                    f"spawn_subagent(role='worker', task=\"{mend_}, and report what you changed.\"). "
                    f"THEN, YOURS: {again}. {check}")
        return lead + f"THIS FIX IS YOURS: {mend_}, and {again}. {check}"

    def held(head, who) -> str:
        return (f"LADDER STEP 6 OF 6 -- NOT YET: {head}"
                + (f", side {who}" if who and str(who).lower() not in str(head).lower() else "")
                + ". No summary is written over a defect of the result or a failed check of it. "
                + ("The fix in the side it names is a worker's (spawn_subagent(role='worker', task=<the finding and "
                   "the side's participant>)); then couple the levels it touches again" if worker() else
                   "Fix the side it names, run the levels it touches again (couple_levels)")
                + ", and run audit_results(work_dir) once more.")

    def mend(core, check) -> str:
        if worker():
            brief = f"{core}, and report what you changed. {check}"
            return "spawn_subagent(role='worker', task=\"" + brief.replace("\\", "/").replace('"', "'") + "\")"
        return ("YOURS: " + f"{core}. {check}").replace("\\", "/")

    return {"sides": names, "coupling": coupling, "worker": worker, "leaves": leaves, "header": header,
            "data": data, "tail": tail, "next": next_, "step": step, "fix": fix, "held": held, "mend": mend}


def _near_zero_finding(work: Path, label: str, seq: list, sources: dict) -> dict | None:
    """The NEAR-ZERO FIELD finding for a column that is exactly 0 at every point (the catalogue's zero field),
    naming the file and column it read. AN INTERFACE COLUMN BESIDE A ZERO IMPORT IS NOT A FIELD. Measured: a
    Dirichlet side run on an all-zero synthetic import wrote that import as its interface trace; its field was
    not zero and four give-up screens led with "NEAR-ZERO FIELD". Where every value the side imported is 0 too,
    the column can be the import itself, and the side's own
    field dump is judged instead (none there: the check says it did not judge). THE SIDE'S IMPORTS AND DUMPS ARE IN ITS
    OWN FOLDER, the one the ownership rule gives the file (_home_of), wherever the file lies (development round 22, C1
    397B s5 entry 334: interface files handed in at the result's folder were told "this side has no imports.json" beside
    side_B/imports.json, and "no field_level<k>.csv beside it" beside both sides' dumps)."""
    tag = next((t for t in sorted(sources, key=len, reverse=True) if label.startswith(f"magnitude_{t}_")), None)
    src = sources.get(tag) if tag else None
    col = label[len(f"magnitude_{tag}_"):] if tag else ""
    try:
        rel = str(Path(src).relative_to(work)) if src else ""
    except ValueError:
        rel = Path(src).name
    tail = ("This measures the field, not why it is small. On a driven "
            "problem check that the source reaches the solve (in the form, "
            "the load vector or the deck, with a deck's load curve active) "
            "and that the boundary values are not all zero, before reading "
            "it as a small answer.")
    try:
        home = Path(_home_of(Path(src), work) or Path(src).parent) if src else None
    except Exception:                                        # noqa: BLE001
        home = Path(src).parent
    imp = home / "imports.json" if src else None
    _here = ("beside it" if home is None or home.resolve() == Path(src).parent.resolve() else
             "in its side's folder")
    # NOR BESIDE NO IMPORT AT ALL. Measured: a Dirichlet side run with no imports.json held the
    # wrapper's first-iteration fallback on its interface; the column was 0.0 and a give-up screen
    # led with "NEAR-ZERO FIELD", which the run read as "the solution is wrong".
    if src and Path(src).name.lower().startswith("interface"):
        if imp.is_file():
            try:
                nums = [abs(float(x)) for blk in (json.loads(imp.read_text() or "{}") or {}).values()
                        if isinstance(blk, dict) for key in ("values", "normal_fluxes")
                        for x in _flat(blk.get(key) or [])]
            except (OSError, ValueError, TypeError, AttributeError):
                nums = None
            echo = nums is not None and max(nums, default=0.0) == 0.0
            why = ("and so is every value this side imported (its imports.json): that column can be the "
                   "import itself")
        else:
            echo = True
            why = ("and this side has no imports.json: a side that imported nothing holds its fallback on "
                   "the interface (the served contracts' first-iteration value), so that column can be the "
                   "fallback itself")
    else:
        echo = False
    if echo:
        dumps = sorted(home.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime)
        if not dumps:
            return {"sequence": label, "values": seq, "informational": True, "finding": (
                f"NEAR-ZERO FIELD NOT JUDGED: {rel} column `{col}` is exactly 0, {why}, and no "
                f"field_level<k>.csv {_here} holds the field to read instead.")}
        try:
            h, rows = _read_named_csv(dumps[-1])
            vc = [i for i, c in enumerate(h) if c not in ("x", "y", "z")]
            peak = max((abs(r[i]) for r in rows for i in vc), default=None)
        except (OSError, ValueError):
            peak = None
        if peak is None or peak != 0.0:
            return None                  # the field is not near zero; the column echoes the import or fallback
        try:
            rel = str(dumps[-1].relative_to(work))
        except ValueError:
            rel = dumps[-1].name
        return {"sequence": label, "values": [peak], "finding": (
            f"NEAR-ZERO FIELD: {rel} is exactly 0 at every point. " + tail)}
    where = f"{rel} column `{col}` is exactly 0 at every point" if rel else "the finest-level field is exactly 0 at every point"
    return {"sequence": label, "values": seq, "finding": f"NEAR-ZERO FIELD: {where}. " + tail}


def _flat(x):
    """The numbers of a nested list, flattened."""
    if isinstance(x, (list, tuple)):
        for y in x:
            yield from _flat(y)
    else:
        yield x


def _line_count(q) -> int:
    """Lines in a text file, the handle closed (it was left open: ResourceWarning)."""
    with open(q, errors="ignore") as fh:
        return sum(1 for _ in fh)


def _last_column(q) -> tuple:
    with open(q) as fh:
        return tuple(r[-1].strip() for r in _csv.reader(fh) if r)


def _no_step_contracted(rec: dict) -> dict | None:
    """THE CONTRACTION CRITERION on one coupling record (core.coupling_driver.COUPLING_RECORD): {field: (first
    change, last change)} when the run did not converge and the change of EVERY field passed between the sides grew
    at EVERY step of its recorded history; None otherwise.

    The criterion is Banach's fixed-point theorem read backwards. A map G that contracts, ||G(x) - G(y)|| <=
    L ||x - y|| with L < 1 (the theorem's hypothesis), shrinks the change of its relaxation by any theta in (0, 1] at
    every step: the residual r = G(x) - x of x_(k+1) = x_k + theta r_k obeys ||r_(k+1)|| <= (1 - theta (1 - L))
    ||r_k||. A step of a plain relaxation whose change grew is one at which the map did not contract in the norm the
    change is measured in. Every field is required, so that no weighting of the fields' different units could show a
    step that contracted: when every field's change grew, every weighted maximum of them grew too. The changes are the
    stop test's own numerators in its norm, each read as zero at most REL_FLOOR of its iterate's norm (the stop test's
    zero rule); a step from zero to zero is no growth, and a step with a change not on record (none, or beyond the
    largest double) cannot be judged, so the criterion does not hold. At least one step (two recorded changes) is
    needed, and the record's relaxation theta0 must lie in (0, 1], where the bound above holds.

    WHAT IT DERIVES, BY ALGORITHM: under plain relaxation (window 0) every step that grew was taken where the map does
    not contract. Anderson acceleration (window >= 1) relaxes plainly by theta0 at its first step only, so there the
    first step's growth is derived and the growth at every later step is a measured history, not a theorem (Anderson
    acceleration need not shrink the change at every step even where it converges).
    WHAT IT DOES NOT NAME: an iteration whose change fell at any step and grew afterwards (a transient before the
    expansion), and every converged run. It names a history, not a future: a run stopped after a few steps that all
    grew is named for those steps, whatever further steps would have done."""
    if not isinstance(rec, dict) or rec.get("converged") is not False:
        return None
    t0 = rec.get("theta0")
    try:
        if t0 is not None and not (0.0 < float(t0) <= 1.0):
            return None                                  # the bound holds for theta in (0, 1] only
    except (TypeError, ValueError):
        return None
    change, norm = rec.get("change"), rec.get("norm")
    if not isinstance(change, dict) or not change:
        return None
    out = {}
    for key, cs in change.items():
        ns = (norm or {}).get(key) or [None] * len(cs or [])
        if not isinstance(cs, list) or len(cs) < 2 or len(ns) != len(cs):
            return None
        eff = []
        for c, nrm in zip(cs, ns):
            try:
                c = float(c)
                nrm = None if nrm is None else float(nrm)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(c):
                return None
            # the stop test's zero rule: a change at most REL_FLOOR x ||g_new|| is zero
            eff.append(0.0 if (nrm is not None and math.isfinite(nrm) and c <= _RF0 * nrm) else c)
        if not all(b > a for a, b in zip(eff, eff[1:])):
            return None
        out[key] = (eff[0], eff[-1])
    return out


def _diverged_sides(work: Path) -> list:
    """[(sides, {field: (first change, last change)}, steps)] for every coupling record in the participants' work
    directories (the driver writes one into each; identical copies are read once) whose run did not converge and in
    which no step contracted (_no_step_contracted). Nothing is read from the exported magnitudes: until 7 Nov 2026 a
    side was named when its exports.json held a number beyond 1e30, a magnitude of the audit's own."""
    try:
        from core.coupling_driver import COUPLING_RECORD
    except Exception:                                    # noqa: BLE001
        return []
    out, seen = [], set()
    for d in _side_dirs(work):
        q = d / COUPLING_RECORD
        try:
            text = q.read_text()
        except OSError:
            continue
        if text in seen:
            continue
        seen.add(text)
        try:
            rec = json.loads(text or "{}")
        except ValueError:
            continue
        grew = _no_step_contracted(rec)
        if grew:
            sides = sorted({k.rpartition(".")[0] if "." in k else k for k in grew})
            out.append((sides, grew, len(rec.get("iteration") or []) - 1, rec.get("window"), rec.get("theta0")))
    return out


def diverged_exports_findings(work: Path) -> list[dict]:
    """A coupling run that ended unconverged with no step that contracted is named (_no_step_contracted, on the
    driver's record of the change per iteration).

    Measured: a coupling whose fields reached 1e92 and 1e99 kept a relative residual pinned near one, because both
    sides grew together, and was told its residual "BARELY MOVED ... IT IS NOT SLOW, IT IS WANDERING". The relative
    change cannot show the growth; the change's size per iteration, in the driver's record, does."""
    div = _diverged_sides(work)
    if not div:
        return []

    def _derived(window, theta0) -> str:
        if not isinstance(theta0, (int, float)):
            return ""                                    # a record that states no relaxation: nothing derived is said
        if window == 0:
            return (f" This run relaxed plainly (window 0, theta {theta0:g}), and a map that contracts (Lipschitz "
                    f"constant below 1, the hypothesis of Banach's fixed-point theorem) shrinks that change at every "
                    f"step of a plain relaxation by a theta in (0, 1]: every step was taken where the map does not "
                    f"contract.")
        if isinstance(window, int) and window > 0:
            return (f" This run used Anderson acceleration (window {window}), whose first step is a plain relaxation "
                    f"by theta {theta0:g}, and a map that contracts (Lipschitz constant below 1, the hypothesis of "
                    f"Banach's fixed-point theorem) shrinks the change of such a step: the map did not contract where "
                    f"the run started, and the change grew at every later step too.")
        return ""
    return [{"sequence": "diverged coupling", "priority": 9,
             "values": [last for _s, grew, _n, _w, _t in div for _f, last in grew.values()], "finding": (
        "THE COUPLING DID NOT CONTRACT AT ANY STEP: "
        + "; ".join(f"the change of every field passed between the sides ({', '.join(sides)}) grew at every one "
                    f"of the {n} step(s) of an unconverged run ("
                    + ", ".join(f"{f}: {a:.3g} -> {b:.3g}" for f, (a, b) in sorted(grew.items())) + ")."
                    + _derived(w, t)
                    for sides, grew, n, w, t in div)
        + " A relative residual cannot show this: when both sides grow together it stays level. The relaxation "
        "factor, the window and the sign and scaling of each exchanged datum decide whether the map contracts, and "
        "nothing here measured which. Take the first few iterations (each side's coupling_record.json holds the "
        "change per iteration): a change that grows by a constant factor each step is a map that expands.")}]


def _fell_too_little(first: float, last: float, steps: int, floor=None, tol=None) -> str:
    """The finding for a residual history that went down at every step and ended above the coupling
    tolerance the run states: what stopped it is the noise floor of a sampled side or the iteration
    budget, so it names both, with the floor when the caller measured it."""
    f = first / max(last, 1e-300)
    head = (f"THE ITERATION DID NOT REACH ITS STATED TOLERANCE: {first:.3g} -> {last:.3g}, a factor of "
            f"{f:.2g}. Every one of its {steps} step(s) went down, so the iteration did not stand still; "
            f"it stopped above the coupling tolerance the run states"
            + (f" ({tol:g})" if tol else "") + ", and it is read as not coupled. ")
    if floor is not None and floor > 0:
        return head + (
            f"The noise floor couple() measured for this coupling is {floor:.3g} (replicate runs on "
            f"the same imports differ by that much), and a history cannot fall below its floor, "
            f"so from {first:.3g} it can fall at most {first / floor:.2g}-fold. For a side that "
            f"samples (DSMC, Monte-Carlo), sampling more (more particles per cell, a longer "
            f"averaging window) lowers the floor; then run the level again.")
    return head + (
        "If a side samples (DSMC, Monte-Carlo), couple() reports the noise floor it measured "
        "(noise_floor): a history cannot fall below it, and sampling more (more particles per "
        "cell, a longer averaging window) lowers it. Otherwise the iteration ran out of steps: a "
        "fall at every step is a slow fixed-point iteration, and more iterations (max_iter) or a "
        "better relaxation let it reach the tolerance. Then run the level again.")


def _coupling_tol_of(work: Path) -> tuple:
    """The coupling tolerance the run STATES, read by the one reader (catalogue_inputs.declared_coupling_tol; batch 10Q
    item 29: until then the audit took the smallest value where several sides stated one) over the result's folder and
    its side folders: (tol, "") where they state one number, (None, "") where none states it (then nothing is judged
    against a tolerance of the audit's own), (None, why) where they state different values, `why` naming them."""
    from core import catalogue_inputs as _CIr
    work = Path(work)
    return _CIr.declared_coupling_tol([(d.name, d) for d in [work] + list(_side_dirs(work))])


def residual_findings(work: Path) -> list[dict]:
    """What the coupling residual history says about itself.

    THE FILE THE AUDIT USED TO SKIP. The residual history is not a field on a
    grid, so it never joined the per-level sequences — and it is the single
    file that decides the largest failure bucket on coupled problems:
    coupling evidence that contradicts itself accounts for 69 of 250 coupled
    recorded runs checked (28%) — the second-largest reason after an
    outright give-up. Before this function existed the audit
    returned clean=True on most of them and NOT ONE finding named the residual
    history. (An earlier version of this note said "80 of 250" and "53 of 91";
    neither denominator is reconstructible from the tree and both are
    withdrawn in favour of the counts above, which are.) The agent was told its work was self-consistent while
    three levels carried non-finite residuals.

    Every check here is computable from the agent's own files and needs no
    reference solution: enough iterations to be an iteration, positive and
    finite, an actual decrease, and a history that is not a constant column.
    They mirror src/blind_eval/evidence.py::coupling_evidence, which is what
    an independent check applies afterwards — so a finding here is a warning
    about an outcome the agent would otherwise meet for the first time after
    delivery.
    """
    import csv as _csv
    out: list[dict] = []
    for q in _history_files(work):
        vals: list[float] = []
        try:
            with open(q) as fh:
                for row in _csv.reader(fh):
                    if not row:
                        continue
                    try:
                        vals.append(float(row[-1]))
                    except ValueError:
                        continue            # header
        except OSError:
            continue
        name = q.name
        # A LEADING NaN IS openPASO'S OWN history[0], NOT THE AGENT'S DEFECT.
        #
        # `couple` returns a history whose first entry is NaN by construction —
        # there is no previous export to compare the first one against. The
        # independent check knows this and drops it (blind_eval.evidence
        # records `dropped_leading_nonfinite`), but this audit, which is the
        # gate we tell agents to run BEFORE delivering, did not.
        #
        # Measured on one recorded run — the best coupled run of that set,
        # with 4C and Kratos both proven to have run and the coupling proven
        # and not forged, with the residual falling 0.309 -> 8.2e-07 — this
        # audit returned
        # "clean": false and told it, three times, that "the residual was never
        # actually computed from the two sides". openPASO produced the NaN, then
        # reported it to the agent as evidence of the agent's own failure, and
        # the only fix available to an agent that believes it is to go and
        # break something that was right.
        #
        # Dropped, not tolerated: a NaN anywhere LATER in the history is still
        # a real finding, and so is a non-positive value anywhere at all.
        leading_nan = bool(vals) and vals[0] != vals[0]
        if leading_nan:
            vals = vals[1:]
        if len([v for v in vals if v == v]) < RESIDUALS_OF_A_CONVERGED_LEVEL:
            out.append({"sequence": name, "values": vals,
                        "finding": (
                            f"COUPLING HISTORY TOO SHORT: {len(vals)} "
                            f"iteration(s). A partitioned scheme that reached "
                            f"a fixed point leaves a history; fewer than two "
                            f"residuals is read as not having coupled (the first "
                            f"residual is the first exchange, and a fixed point "
                            f"reached at once is not a converged level).")})
            continue
        if any((v != v) or v in (float('inf'), float('-inf')) or v < 0
               for v in vals):
            out.append({"sequence": name, "values": vals[:6],
                        "finding": (
                            "NON-POSITIVE OR NON-FINITE RESIDUAL: a relative "
                            "interface mismatch is a positive number. A "
                            "negative or a nan here means the residual was "
                            "never actually computed from the two sides.")})
            continue
        # AN EXACT ZERO IS COMPUTED, AND SAYS SOMETHING ELSE. It was lumped with the
        # negative and NaN rows as "never actually computed", and the give-up advice
        # told a run to delete, as invented, histories couple_levels had written from a
        # real iteration whose last step was exactly zero (measured: the partner
        # exported the same placeholder flux every time).
        # (a zero after a history that moved is a fixed point reached exactly: Anderson acceleration solves an affine
        # map once its window spans it; only a history that never moved is named)
        _z = [i + 1 for i, v in enumerate(vals) if v == 0.0]
        if _z and not any(v > 0.0 for v in vals[:_z[0] - 1]):
            out.append({"sequence": name, "values": vals[:6],
                        "finding": (
                            f"A RESIDUAL OF EXACTLY ZERO at row(s) {', '.join(str(i) for i in _z[:4])}: "
                            f"the data the two sides exchanged were bit-identical between two "
                            f"iterations. Two independently solved sides reach a fixed point to "
                            f"the last bit only when what they exchange stopped changing -- look "
                            f"at each side's exports for a column that never moves (a placeholder, "
                            f"a copy, an answer re-served).")})
            continue
        _tol = _coupling_tol_of(work)[0]
        if _tol is not None and vals[-1] >= _tol:
            # A STALLED ITERATION AND A WANDERING ONE HAVE DIFFERENT CAUSES,
            # AND ONLY ONE OF THEM IS THE RELAXATION.
            #
            # Slow monotone decay is under-relaxation: the sequence goes down
            # every step and simply needs more steps or a better theta. A
            # sequence that goes UP about as often as it goes DOWN is not
            # converging slowly, it is not converging at all, and more
            # iterations and a smaller theta cannot fix it -- each side is
            # undoing the other.
            #
            # MEASURED on one coupled run whose own critic had computed the
            # conductance ratio correctly and concluded, rightly, that the
            # default relaxation should converge in a few steps: 499
            # iterations, 244 steps up and 254 down, wandering between 0.24 and
            # 1.26 about a mean of 0.65, 68% of consecutive steps reversing
            # direction. It spent its whole budget raising max_iter to 200 and
            # then switching accelerator, which is what this finding used to
            # leave a reader to guess.
            ups = sum(1 for a, b in zip(vals, vals[1:]) if b > a)
            downs = len(vals) - 1 - ups
            wandering = (len(vals) >= 3 and ups >= downs
                         and not _diverged_sides(work))      # a divergence is named on its own
            why = ""
            if wandering:
                flips = sum(1 for a, b, c in zip(vals, vals[1:], vals[2:])
                            if (b - a) * (c - b) < 0)
                why = (
                    f" IT IS NOT SLOW, IT IS WANDERING: {ups} step(s) up against "
                    f"{downs} down over {len(vals)} iterations"
                    + (f", {flips / max(len(vals) - 2, 1):.0%} of them reversing "
                       f"direction" if len(vals) > 2 else "")
                    + ". Under-relaxation makes a sequence go DOWN every step and "
                    "only slowly, so this is not the relaxation and neither more "
                    "iterations nor a smaller theta will fix it. MEASURE FIRST, on "
                    "each side: run its participant twice on the SAME imports.json "
                    "and compare the two exports.json -- a finite-element solve "
                    "repeats bit for bit, and a side that does not (a mask or "
                    "vector allocated and only partly written, a list where a "
                    "full-length array belongs) puts a floor under the residual "
                    "that no iteration beats; measured, that was the cause of the "
                    "wandering couplings seen. If both repeat, check the "
                    "exchange: each side exports its OWN outward normal flux (the "
                    "two report opposite signs at the same point), and both "
                    "exchange the same interface points in the same order.")
            # A HISTORY THAT WENT DOWN AT EVERY STEP DID NOT STAND STILL. Measured on a coupled
            # round: six steps, every one down, to 1.14 times the noise floor its DSMC side set,
            # were told "the iteration standing still". What stops such a history is its floor or
            # its tolerance, and each has its own remedy.
            if not ups and len(vals) >= 2:
                out.append({"sequence": name, "values": [vals[0], vals[-1]],
                            "finding": _fell_too_little(vals[0], vals[-1], len(vals) - 1, tol=_tol)})
                continue
            out.append({"sequence": name, "values": [vals[0], vals[-1]],
                        "finding": (
                            f"THE ITERATION DID NOT REACH ITS STATED TOLERANCE: {vals[0]:.3g} -> "
                            f"{vals[-1]:.3g}, not below {_tol:g}. That is "
                            f"not a converged coupling, and it is read as not "
                            f"coupled." + why)})
            continue
        if len(set(f"{v:.12g}" for v in vals)) == 1:
            out.append({"sequence": name, "values": vals[:4],
                        "finding": (
                            "CONSTANT RESIDUAL COLUMN: every iteration reports "
                            "the same number, so the column is a placeholder "
                            "rather than a measured mismatch.")})
            continue
        # (a history whose step ratio is constant is not judged here: whether a run invented its record is the
        # grader's record evidence to decide, with the constants it holds; C3 of the corrections of 7 Nov 2026)
    # BIT-IDENTICAL HISTORIES ACROSS LEVELS — checked across files, not within.
    #
    # The per-file loop above cannot see it: each level's column is individually
    # unremarkable. The history depends on the discretisation, so the same
    # numbers at two mesh levels cannot both be measurements.
    seqs: dict[str, list[str]] = {}
    for q in _history_files(work):
        try:
            body = _last_column(q)
        except OSError:
            continue
        if len(body) >= 3:
            # KEY BY LEVEL NUMBER, NOT BY FILE NAME.
            #
            # Agents write their outputs twice: once at the contractual path and
            # once under a per-level directory of their own. This loop walked
            # both copies, so a file was compared with ITSELF and the run was
            # told "IDENTICAL RESIDUAL HISTORY AT 2 MESH LEVELS:
            # residual_level1.csv, residual_level1.csv agree digit for digit"
            # — and at three copies, "AT 3 MESH LEVELS" naming level 1 three
            # times.
            #
            # Measured on one recorded run: EIGHT findings, every one of them
            # a copy paired with itself, on a run whose field is within 3% of
            # the true solution on both subdomains. A fabrication accusation is
            # the most damaging thing this file can say, and it was saying it
            # about tidy output habits.
            _lv = _level_of(q)
            lvl = str(_lv) if _lv is not None else q.name
            seqs.setdefault(repr(body), []).append((lvl, q.name))
    for _, hits in seqs.items():
        levels = sorted({lvl for lvl, _ in hits})
        if len(levels) > 1:
            names = sorted({name for _, name in hits})
            out.append({"sequence": ", ".join(names), "values": [],
                        "finding": (
                            f"IDENTICAL RESIDUAL HISTORY AT {len(levels)} MESH "
                            f"LEVELS (levels {', '.join(levels)}): "
                            f"{', '.join(names)} agree digit "
                            f"for digit. The history depends on the "
                            f"discretisation, so these cannot both be "
                            f"measurements; this reads as an invented history.")})
    return out


def _printed_number(t: str):
    """(its value, its significant digits as printed) of a printed number, or None where it is no finite number. The
    digits as printed, trailing zeros counted ("1.000000e+00" seven, "1.0" two): until 28 Nov 2026 they were counted
    after Decimal.normalize(), which drops them, so "1.000000e+00" counted one digit and read as equal to
    "1.234567e+00", and "1.0" to "1.4" (the math referee)."""
    from decimal import Decimal, InvalidOperation
    try:
        d = Decimal(str(t).strip())
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return None
    return float(d), len(d.as_tuple().digits)


def _same_to_every_printed_digit(a: tuple, b: tuple) -> bool:
    """Two printed numbers (_printed_number) equal to every digit both print: each, rounded to the fewer significant
    digits of the two, is the same number."""
    n = min(a[1], b[1])
    return format(a[0], f".{n - 1}e") == format(b[0], f".{n - 1}e")


def repeated_history_findings(work: Path) -> list[dict]:
    """A COUPLING HISTORY THAT REPEATS ANOTHER LEVEL'S, in part: two levels' histories (_history_files, each read by its
    residual column, _last_column) with a run of consecutive residuals equal, to every digit both print
    (_same_to_every_printed_digit), to consecutive residuals of the other, the run at least
    RESIDUALS_OF_A_CONVERGED_LEVEL long -- as long as the history of a converged level is, so that the repeated rows
    could stand alone as a level's coupling evidence. An exact zero is left out (a fixed point reached exactly recurs on
    any mesh), and a pair whose histories are identical as wholes is named by residual_findings
    (IDENTICAL RESIDUAL HISTORY). A level's history is the record of the coupling on its mesh, and the couplings of two
    levels run on different meshes. Development round 6: a run hand-wrote one level's history from another level's
    file (nine residuals to every printed digit, the last row its own earlier value), and the audit said nothing of
    it; measured on the recorded result folders of rounds 5 and 6 and the check runs, no two levels of any other
    result share a residual other than an exact zero."""
    hist: dict = {}
    for q in _history_files(work):
        k = _level_of(q)
        if k is None:
            continue
        try:
            body = list(_last_column(q))
        except OSError:
            continue
        rows = [(i + 1, got) for i, got in enumerate(map(_printed_number, body)) if got is not None]   # (file row, ..)
        hist.setdefault(k, []).append((q, body, rows))
    out: list[dict] = []
    for a in sorted(hist):
        for b in sorted(hist):
            if b <= a:
                continue
            best = None                                   # (run length, file a, rows of a, file b, rows of b)
            for qa, ba, ra in hist[a]:
                for qb, bb, rb in hist[b]:
                    if ba == bb:
                        continue                          # identical as wholes: residual_findings names it
                    eq = [[x[1][0] != 0.0 and _same_to_every_printed_digit(x[1], y[1]) for y in rb] for x in ra]
                    for i in range(len(ra)):
                        for j in range(len(rb)):
                            if not eq[i][j] or (i and j and eq[i - 1][j - 1]):
                                continue                  # (a run is measured from its first row)
                            n = 0
                            while i + n < len(ra) and j + n < len(rb) and eq[i + n][j + n]:
                                n += 1
                            if n >= RESIDUALS_OF_A_CONVERGED_LEVEL and (best is None or n > best[0]):
                                best = (n, qa, (ra[i][0], ra[i + n - 1][0]), qb, (rb[j][0], rb[j + n - 1][0]))
            if best is None:
                continue
            n, qa, (a0, a1), qb, (b0, b1) = best
            na, nb = _named_path(qa, work), _named_path(qb, work)
            out.append({"sequence": f"{na}, {nb}", "priority": 20, "values": [float(n)], "finding": (
                f"A COUPLING HISTORY REPEATS ANOTHER LEVEL'S: rows {a0} to {a1} of {na} (level {a}) equal rows {b0} to "
                f"{b1} of {nb} (level {b}) to every printed digit, {n} residuals in a row. A level's history is the "
                f"record of the coupling on that level's mesh, and the couplings of two levels do not repeat each "
                f"other's residuals, so one of the two is not its level's own: couple that level again "
                f"(couple_levels with it) and keep the history its run writes. A history is written by the coupling, "
                f"never by hand or copied from another level.")})
    return out


def _named_path(q: Path, work: Path) -> str:
    """A path as a finding names it: under the result's folder where it lies there, else its name."""
    try:
        return str(Path(q).relative_to(work))
    except ValueError:
        return Path(q).name


def _said_once(pairs) -> str:
    """Pairs of (place, reason) as a reply says them: each reason once, with the places that have it; an empty one is none."""
    said: dict = {}
    for place, why in pairs:
        if why:
            said.setdefault(why, []).append(place)
    return "; ".join(f"{', '.join(places)}: {why}" for why, places in said.items())


def _unread_files(files, work) -> str:
    """THE PER-LEVEL FILES OF `files` THAT ARE ON DISK AND ARE NOT READ, with the first line of each and what keeps it from
    being read (core.conormal_flux.unread_why, the one reason of such a file); '' where every one is read or absent."""
    from core.conormal_flux import unread_why
    return _said_once((_named_path(q, work), unread_why(q)) for q in files if q is not None)


def _unread_dumps(folder, work) -> str:
    """_unread_files of a side folder's dumps, field_level<k>.csv."""
    return _unread_files([q for q in sorted(Path(folder).glob("field_level*.csv"))
                          if re.fullmatch(r"field_level\d+\.csv", q.name)], work)


def _dof_line_detail(work: Path, k: int, side: str, have: list, logs: list, sides: list | None = None) -> str:
    """Name the file to edit, and quote the number if the run already printed it.

    MEASURED on a coupled run that produced a complete and correct result set
    and was graded malformed because one of its six logs lacked this line. The
    audit found it and said so twice, in the FIRST key of the reply -- and said
    it as `level/side ['1B']`, which is a coordinate in our head and not a
    filename on their disk. The number it needed was already on disk too, in the
    console this very driver captured at that level:

        side_B/participant_output_level1.log:  NDOF = 72

    Both halves were held and neither was published. Naming them is not serving
    an answer: it is the agent's own dof count, from the agent's own run, in a
    file the agent owns.

    Nothing is invented. Where no log of that level carries a count, the finding
    names the file and stops -- a guessed number would be worse than none, since
    the log would then testify to a mesh nobody solved.
    """
    # BY PATH, NOT BY NAME. The served layout puts a copy of each side's log
    # inside that side's own directory, so a bare name renders the two as
    # "run_level1_B.log, run_level1_B.log" and reads as a stutter rather than
    # as two files -- measured on the run this check was written for.
    def _rel(q):
        try:
            return str(q.relative_to(work))
        except ValueError:
            return q.name
    _paths = sorted(_rel(q) for q in have)
    # A SIDE WITH NO LOG AT THE LEVEL IS SAID SO (the run-log contract's sides are the session's, 19 Nov 2026): until
    # then it read "no log at all carries no dof line", the opposite of what was measured
    head = (f"level {k} side {side}: {', '.join(_paths)} {'carry' if len(_paths) > 1 else 'carries'} no dof line"
            if _paths else f"level {k} side {side}: no log of side {side} at level {k}")
    sideless = None
    for q in logs:
        if q in have:
            continue
        try:
            rel = q.relative_to(work)
        except ValueError:
            continue
        if side:
            low = side.lower()
            # a folder on its path that claims the side, by the one rule (_claims_side), or the side's tag in its name
            if not (any(_claims_side(work.joinpath(*rel.parts[:i]), side, work) for i in range(1, len(rel.parts)))
                    or rel.name.lower().endswith(f"_{low}.log")):
                # A LOG THAT NAMES NO SIDE (19 Nov 2026): no side token in its name and no folder on its path that
                # claims one of the sides read. Its line is quoted as what it is, never as the side's: measured on
                # round 2's FC2 s5, whose run logs carried the line under names without the side the session names,
                # and were told that no log of their levels carried one
                if sideless is None and not _side_of(q) and not any(
                        _claims_side(work.joinpath(*rel.parts[:i]), s, work)
                        for s in (sides or []) for i in range(1, len(rel.parts))):
                    m = _DOF_LINE.search(q.read_text(errors="ignore"))
                    if m:
                        sideless = (rel, m.group(1))
                continue
        found = _DOF_LINE.search(q.read_text(errors="ignore"))
        if found:
            return (f"{head}, but "
                    f"this run DID print one at that level -- `NDOF = "
                    f"{found.group(1)}` in {rel}. "
                    + ("Put that console in the log, or add the line to it." if _paths else
                       f"Put that console in side {side}'s run log of level {k}."))
    if sideless is not None:
        return (f"{head}; {sideless[0]}, which names no side, carries `NDOF = {sideless[1]}`: a run log is one side's, "
                f"and its name says which.")
    return (f"{head}, and no other "
            f"log of level {k} carries one either, so the count has to come "
            f"from that side's own solver console.")


_LOOKS_PER_LEVEL = re.compile(r"level", re.I)
_DELIVERABLE_STEMS = ("solution", "interface", "field", "residual", "run", "history")


# A SOLVER'S OWN STOP LINE, PER CODE, MEASURED ON THIS INSTALL. Kept per code
# and narrow on purpose: a code that prints "Error" and recovers would be
# accused by anything looser, and the reach of this table was measured before
# it shipped -- of 347 coupled cells of one problem, 72 carry per-level
# consoles, 3 carry one of these lines, and the only two where the wrapper
# exported anyway are the two that failed. None of the six correct cells of
# the last two rounds carries one.
_SOLVER_STOP_LINES = (
    ("4C", ("PROC 0 ERROR", "MPI_ABORT was invoked", "Error!!!")),
    ("Kratos", ("Error zero in diagonal", "Error zero sum", "Kratos::Exception",
                "terminate called after throwing")),
    ("PETSc/FEniCS", ("DIVERGED_", "PETSC ERROR")),
    ("deal.II", ("An error occurred in line", "ExcMessage")),
)
# the header the served 4C contracts print above each console file they echo into their stdout
_ECHO_HEAD = re.compile(r"^── 4C console (.+?) ──\s*$")


def solver_stopped_findings(work: Path) -> list[dict]:
    """The solver inside a participant stopped with its own error, and the script exported anyway.

    MEASURED on one coupled run. Its rewritten 4C participant put the two
    interface corner nodes under two point-Dirichlet lists at once; 4C refused
    the deck at every level --

        PROC 0 ERROR in .../4C_fem_discretization_utils_dbc.cpp, line 385:
        Error!!! Inconsistency is detected at POINT DBC 20 (node 6, dof 0).
        MPI_ABORT was invoked on rank 0

    -- and the script, which never checked the return code and whose VTU regex
    never matched, exported a field of zeros. One run's Kratos participant
    built a clockwise triangle, so half its elements had negative area; Kratos
    printed `LUSkylineFactorization::factorize: Error zero in diagonal` in every
    per-level console, and the script exported a flux that grew 10x, 48x, 203x
    under refinement. Both cells came back with both codes PROVEN and the
    coupling PROVEN; both had already failed inside the solver.

    NOTHING READ THOSE LINES, because the wrapper exited 0. The existing deck
    reader extracts exactly this text -- but only on a non-zero exit or an
    unrun side. A stop line in a console that also has an export beside it is
    the strongest single fact in the directory, and it outranks every finding
    computed from the export, because the export is not that solver's answer.

    The line is the agent's own console, quoted back. Nothing is inferred
    about what the solver would have produced.
    """
    out: list[dict] = []
    for d in sorted(p for p in work.iterdir() if p.is_dir()):
        for log in sorted(d.glob("participant_output_level*.log")):
            m = re.search(r"level(\d+)", log.name)
            lvl = int(m.group(1)) if m else None
            exported = ((d / f"field_level{lvl}.csv").is_file() if lvl else False) \
                or (d / "exports.json").is_file()
            if not exported:
                continue
            try:
                text = log.read_text(errors="replace")
            except OSError:
                continue
            # A SCRIPT THAT STOPPED WITH ITS SOLVER EXPORTED NOTHING. The captured console says its own
            # return code; files beside it are an earlier run's. Measured: a deal.II side whose program
            # stopped (returncode 1) was told it "exported anyway" from a field file a standalone run
            # had left a minute before.
            _rc = re.search(r"^returncode:\s*(-?\d+)", text, re.M)
            if _rc and int(_rc.group(1)) != 0:
                continue
            hits = []
            code_name = ""
            for code, needles in _SOLVER_STOP_LINES:
                echoed = None           # the console a served contract echoed the line from: its "── 4C console <f> ──"
                for line in text.splitlines():
                    _eh = _ECHO_HEAD.match(line)
                    if _eh or line.startswith("--- stderr ---"):
                        echoed = _eh.group(1) if _eh else None
                        continue
                    if any(n in line for n in needles):
                        hits.append((line.strip()[:160], echoed))
                        code_name = code
                if hits:
                    break
            if not hits:
                continue
            quoted = "\n    ".join(h for h, _ in hits[:3])
            # WHICH CONSOLE THE LINE CAME FROM. A served 4C contract echoes 4C's console files into its stdout under a
            # header naming the file; the finding names that file, so a reader sees which console it quotes (measured:
            # a console an earlier hand-written script had left in the folder was echoed into a finished level's run
            # log, and this finding read it as that level's stop).
            _from = list(dict.fromkeys(e for _, e in hits[:3] if e))
            _src = (f", from the console {', '.join(_from)} that the script echoed under '── 4C console "
                    f"{_from[0]} ──'" if _from else "")
            out.append({"sequence": f"solver stopped {d.name} level {lvl}",
                        "priority": 7, "values": [], "finding": (
                f"THE SOLVER INSIDE {d.name} STOPPED WITH ITS OWN ERROR AT LEVEL "
                f"{lvl} AND THE SCRIPT EXPORTED ANYWAY. Its console "
                f"({log.relative_to(work)}) carries {code_name}'s own stop line"
                + ("s" if len(hits) > 1 else "") + _src + ":\n    " + quoted + "\n"
                f"Whatever the script wrote after that is not that solver's "
                f"solution of this input: a zero field, a stale file, or a "
                f"number derived from a system the solver refused. Every "
                f"finding computed from this side's export is downstream of "
                f"this one. Make the script stop on the solver's own return "
                f"code AND on this line, then fix what the line names.")})
            break                                       # one per side is enough
    return out


def unparsed_level_files_findings(work: Path) -> list[dict]:
    """Every file that LOOKS like a per-level deliverable and does not parse as one, by name.

    A PARSER THAT SILENTLY DROPS WHAT IT CANNOT PARSE IS THE GIVE-UP GATE'S
    SHAPE AGAIN: silence read as absence. `_LEVEL_FILE` takes the side as
    `[A-Za-z0-9]+` after `_level<k>_`, so a name like

        interface_level1_side_A.csv

    does not match at all -- not "wrong side", NO MATCH -- and the file is
    dropped on the floor.

    MEASURED on one coupled run. Its generator wrote six interface
    deliverables that way (the participants and the imports keys were named
    side_A / side_B throughout the run, which is the obvious priming). Every
    reply then said "interface files for no side(s)" without naming a file or
    the form that parses; the agent listed the six files twice, right next to
    that sentence, called the audit twice more, and stopped with sixteen
    minutes left. The grader, reading the same names, returned malformed. The
    file CONTENTS were as sound as a correct sibling's: the same 44 probes,
    u agreeing between sides to 1.5e-7, flux mismatch 2.6%, 0.7%, 0.2% per level.

    So: name each such file, say which part of the name failed, and state the
    form that parses. Abstain on names that do not look per-level at all --
    "level" appears in plenty of names that are nobody's deliverable.
    """
    out: list[dict] = []
    bad: list[tuple[str, str]] = []
    for q in sorted(work.rglob("*.csv")) + sorted(work.rglob("*.log")):
        try:
            if _SCRATCH & set(q.relative_to(work).parts[:-1]):
                continue
        except ValueError:
            continue
        name = q.name
        if _LEVEL_FILE.match(name):
            continue
        if re.fullmatch(r"residual_level\d+\.previous\.csv", name):
            continue        # couple() keeps an earlier history so before an empty run replaces it
        if not _LOOKS_PER_LEVEL.search(name):
            continue
        stem = name.split("_")[0].lower() if "_" in name else ""
        if stem not in _DELIVERABLE_STEMS:
            continue
        # say WHICH part of the name is the problem
        m = re.match(r"^(?P<kind>[A-Za-z][A-Za-z0-9_]*?)_level(?P<rest>.*)\.(?P<ext>[A-Za-z0-9]+)$", name)
        if m is None:
            why = "the level index does not follow the stem as `_level<k>`"
        else:
            rest = m.group("rest")
            if rest.startswith("_"):
                why = "there is an underscore between `level` and the index"
            elif re.match(r"^\d+_[A-Za-z0-9]+_[A-Za-z0-9]+$", rest):
                _tok = rest.split("_", 1)[1]
                _a, _b = _tok.split("_", 1)
                why = (f"the side carries an extra token -- `_{_tok}` is read as "
                       f"side `{_a}` followed by a stray `_{_b}`, and the name does "
                       f"not parse")
            elif not re.match(r"^\d+", rest):
                why = "the side comes before the level index"
            else:
                why = "the part after the level index is not a single side token"
        bad.append((name, why))
    if not bad:
        return out
    shown = "; ".join(f"{n} ({w})" for n, w in bad[:6])
    more = f"; and {len(bad) - 6} more" if len(bad) > 6 else ""
    example = bad[0][0]
    fixed = re.sub(r"_side_([A-Za-z0-9]+)", r"_\1", example)
    fixed = re.sub(r"_level_(\d+)", r"_level\1", fixed)
    out.append({"sequence": "level file names", "priority": 8, "values": [],
                "finding": (
        f"{len(bad)} FILE(S) ARE NAMED LIKE PER-LEVEL DELIVERABLES AND DO NOT "
        f"PARSE AS ONE, so every check here treats them as absent: {shown}{more}. "
        f"The form that parses is `<stem>_level<k>_<side>.<ext>` with a single "
        f"side token -- for example `interface_level1_A.csv`"
        + (f", so `{example}` would be `{fixed}`" if fixed != example else "")
        + ". A reader of the result set drops what it cannot parse just as this "
        f"audit did, so a complete set of files under these names is read as "
        f"no files at all. Check the exact names your task prescribes and "
        f"rename before you deliver.")})
    return out


# ── HOW MANY SIDES A RESULT HAS, AND WHETHER IT IS COUPLED: DECLARED, NEVER INFERRED ───────────────────────────────
# (the third review's T1 and T2, 12 Nov 2026) A result is coupled when a declaration states an interface -- a problem
# file problem_<s>.json or a side's config.json, read by openpaso_interface.interface_declared, the one definition every
# served contract reads -- or when it declares more than one side. Its sides are the subdomains its problem files
# declare, and without a problem file the folders whose config.json declares a side. One side with no interface is the
# n = 1 case: no partner, so no coupling history, no interface file and no second participant are asked of it. Until
# 12 Nov 2026 the audit inferred a coupling from the files' side tags and from the number of participant scripts; the
# v6 single-code task names its files solution_level<k>_A.csv, so every correct single-code result was told to hand in
# a coupling history and to write a second participant.
_PROBLEM_FILE = re.compile(r"^problem_(?P<side>[A-Za-z0-9]+)\.json$")


def declared_sides(work: Path) -> dict:
    """{"sides": [names], "n": int, "coupled": bool, "by": str}, read from the declarations alone: the problem files
    supplied at the session's start where the session recorded them (core.problem_record), else `work`'s problem
    files (problem_<s>.json) and its sides' config.json, in `work` or in a folder one or two levels down, outside
    openPASO's scratch folders, hidden folders and copies moved aside. A config.json is side s's when problem_<s>.json lies
    beside it, else the side its folder names (side_A, A -> A). n is the number of sides, at least 2 when a declaration
    states an interface (an interface has a partner across it), and 0 when nothing is declared; "by" says which
    declarations decided it."""
    from participant_lib.openpaso_interface import interface_declared          # noqa: PLC0415 (the one definition)
    work = Path(work)
    # THE SIDES OF THE PROBLEM SUPPLIED AT THE SESSION'S START (batch 10Q item 18, 12 Nov 2026): where the session
    # recorded its problem files (core.problem_record), they are the sides, and the result is coupled where one of them
    # declares an interface or more than one is supplied: one reference for the problem and its sides, so that deleting
    # or adding a problem file changes neither. The files on disk and the sides' config.json are read only without a
    # record (a session started without problem files, or none).
    from core.problem_record import session_of                                 # noqa: PLC0415
    _wd, _rec = session_of(work)
    if _rec:
        sides = sorted(sup.side for sup in _rec.values())
        iface = [sup.name for sup in _rec.values() if isinstance(sup.content, dict) and interface_declared(sup.content)]
        coupled = bool(iface) or len(sides) > 1
        n = max(len(sides), 2) if coupled else len(sides)
        said = ", ".join(sorted(sup.name for sup in _rec.values()))
        by = (f"{', '.join(iface[:2])} supplied at the session's start declare{'s' if len(iface) == 1 else ''} an "
              f"interface" if iface else
              f"{len(sides)} sides are supplied at the session's start: {said}" if len(sides) > 1 else
              f"one side, {sides[0]}, with no interface: {said} supplied at the session's start")
        return {"sides": sides, "n": n, "coupled": coupled, "by": by}
    probs: dict = {}
    cfgs: dict = {}
    iface: list = []
    for pat in ("problem_*.json", "*/problem_*.json", "*/*/problem_*.json",
                "config.json", "*/config.json", "*/*/config.json"):
        for q in sorted(work.glob(pat)):
            try:
                rel = q.relative_to(work)
            except ValueError:
                continue
            if (not q.is_file() or _is_backup(q) or _SCRATCH & set(rel.parts[:-1])
                    or any(p.startswith(".") for p in rel.parts[:-1])):
                continue
            try:
                d = json.loads(q.read_text(errors="ignore") or "{}")
            except (OSError, ValueError):
                continue
            if not isinstance(d, dict):
                continue
            m = _PROBLEM_FILE.match(q.name)
            if m:
                probs.setdefault(m.group("side"), str(rel))
            else:
                # the side the folder claims, by the one rule (core.catalogue_inputs.side_claim): its problem file
                # beside config.json, else its folder's name (<s> or side_<s>)
                from core.catalogue_inputs import side_claim as _side_claim                  # noqa: PLC0415
                beside = sorted({mm.group("side") for p in q.parent.glob("problem_*.json")
                                 for mm in [_PROBLEM_FILE.match(p.name)] if mm})
                _names, _how = _side_claim(q.parent)
                side = (next((b for b in beside if b.lower() in _names), None) if beside else None) or \
                    (_names[-1].upper() if _names else q.parent.name)
                cfgs.setdefault(side, str(rel))
            if interface_declared(d):
                iface.append(str(rel))
    sides = sorted(probs) if probs else sorted(cfgs)
    coupled = bool(iface) or len(sides) > 1
    n = max(len(sides), 2) if coupled else len(sides)
    if iface:
        by = f"{', '.join(iface[:2])}{' and more' if len(iface) > 2 else ''} declare{'s' if len(iface) == 1 else ''} " \
             f"an interface"
    elif len(sides) > 1:
        by = f"{len(sides)} sides are declared: " + ", ".join((probs or cfgs)[s] for s in sides[:3])
    elif sides:
        by = f"one side, {sides[0]}, with no interface: {(probs or cfgs)[sides[0]]}"
    else:
        by = "no problem file and no side's config.json declares a side"
    return {"sides": sides, "n": n, "coupled": coupled, "by": by}


def contract_findings(work: Path, only_levels: set | None = None) -> list[dict]:
    """Result-set defects an independent check fails on that this audit never
    checked.

    `only_levels` restricts every per-level judgement to the levels named,
    which is what lets these findings be delivered DURING the ladder instead
    of at hand-in: at level 1 the agent is owed the level-1 proof and nothing
    about levels it has not reached. Left None (the default, and what the
    hand-in audit passes) nothing changes.

    The audit existed to catch what sinks a result set, and 27 of 36
    single-code runs called it — but it looked only at the convergence
    sequences. Two naming-convention failures it was blind to killed real runs
    on problems that had worked before:

      a level without its captured run log — no per-level run log carrying
                                             `NDOF = <n>`
      a file not assignable to a subdomain  — a level-1 field file delivered
                                             twice, in two places, with
                                             different contents

    Both are cheap to detect from the agent's own files, and both are fatal
    when an independent check sees them. Same shape as the other defects this
    project keeps finding: the mechanism existed, was called, and did not
    reach the case it was built for.
    """
    out: list[dict] = []

    # 1. every level that has a solution file needs a run log carrying NDOF
    sols = _field_files(work)
    levels = set()
    for f in sols:
        if _level_of(f) is not None:
            levels.add(_level_of(f))
    if only_levels is not None:
        levels &= set(only_levels)
    if levels:
        # PER SIDE, NOT PER LEVEL. This asked whether ANY log at a level carried a dof count, and a
        # coupled run is graded per side: "the file for side A must carry the output of the code that
        # solved subdomain A". Measured on a round-48 cell that had both codes PROVEN and the coupling
        # PROVEN and lost anyway -- side A had no dof line at levels 2 and 3, side B none either, and
        # this finding stayed silent because level 1's logs had them. A gate that is weaker than the
        # contract it guards is worth nothing at the moment it matters.
        # THE SIDES ARE THE SESSION'S, AND A SIDE'S FILES ARE ITS RUN LOGS (the Christian reviewer's condition on batch
        # 13B, 19 Nov 2026; the rules G2 and G2' of completeness_findings): the sides are those the session's supplied
        # problem files name (_session_sides: the problem record, else problem_<s>.json), and only where the session
        # names none the sides the run-log families' own names carry; a side's run logs at a level are its per-level
        # logs but openPASO's own capture (a log that carries the line makes its family a run-log family, so reading
        # them reads the run-log families; the side's logs without the line are named as such). Measured until then:
        # the sides were every side token of every per-level .log name, so FEBio's own logfiles febio_level1_test.log
        # and _test2.log made the finding demand the line for sides "test" and "test2" in 10 of FB2 s5's replies, and
        # run_level<k>_field.log a side "field" in 20 of FC1 s5's. Nothing weakens for a coupled side: every side the
        # session names is read at every level, and one without a run log at a level is named here and by the
        # completeness finding.
        _logs = _level_files(work, "log")
        sides = _session_sides(work)
        if not sides:
            _kinds = _run_log_kinds(_logs)
            sides = sorted({s.upper() for _q, kind, _kk, s in _logs if s and kind in _kinds})
        missing = []
        detail: list[str] = []
        no_log: list[str] = []              # the levels and sides no run log of which is on disk (the audit's step)
        for k in sorted(levels):
            logs = [q for q, _kind, kk, _s in _logs if kk == k]
            runs = [q for q, kind, kk, _s in _logs if kk == k and kind != _OWN_CAPTURE_KIND]
            if sides:
                for side in sides:
                    have = [q for q in runs if _side_of(q).upper() == side]
                    if not any(_carries_dof_line(q) for q in have):
                        missing.append(f"{k}{side}")
                        detail.append(_dof_line_detail(work, k, side, have, logs, sides))
                        if not have:
                            no_log.append(f"the run log of level {k}, side {side}")
            elif not any(_carries_dof_line(q) for q in runs):
                missing.append(str(k))
                if not runs:
                    no_log.append(f"the run log of level {k}")
        if missing:
            _what = ("level/side " if sides else "level(s) ")
            out.append({"sequence": "run-log contract", "values": [], "absent": no_log,
                        "finding": (
                f"NO DOF-COUNT LINE in a captured run log for {_what}"
                f"{missing}. Every level needs its own run log PER SIDE, each carrying that "
                f"side's own solver console output and a line stating the number of degrees of "
                f"freedom (`NDOF = 1234`) from that side's own dof count; a level-and-side "
                f"without that log cannot be shown to have run, however good its numbers are."
                + ("\n  " + "\n  ".join(detail) if detail else ""))})

    # 1a. A COUPLED SUBMISSION WITHOUT ITS ITERATION HISTORY.
    #
    # Measured on a round-48 cell: both codes PROVEN, the interface satisfied, three levels of fields
    # and interface tables -- and no residual_level<k>.csv anywhere, so the coupling itself could not
    # be shown and the submission was read as malformed. The audit named everything except the thing
    # that decided it. Fires only where the declarations state a coupling (declared_sides: an interface,
    # or more than one side), never on side-tagged file names: the v6 single-code task names its files
    # solution_level<k>_A.csv, and every correct single-code result was asked for a history it has no
    # reason to have (the third review's T1, 12 Nov 2026).
    _decl = declared_sides(work) if levels else {}
    if levels and _decl.get("coupled"):
        hist = {kk for _q, kind, kk, _s in _level_files(work, "csv") if kind.startswith("residual")}
        gap = sorted(levels - hist)
        if gap:
            out.append({"sequence": "coupling evidence", "values": [],
                        "finding": (
                f"NO ITERATION HISTORY for level(s) {gap} of a COUPLED run "
                f"({_decl['by']}). Each coupled level "
                f"needs its own residual_level<k>.csv listing every iteration of the partitioned "
                f"scheme and the interface mismatch at it, from the first to the last. Fields and "
                f"interface tables do not show that two codes exchanged anything: a coupled run "
                f"that cannot produce that history cannot be read as coupled at all, however good "
                f"its numbers are.")})

    # 1b. IS THE DISCRETISATION THE ONE THE TASK ASKED FOR?
    #
    # Both numbers come from the agent's own two files, so this needs no key,
    # no spec and no backend knowledge: the NDOF the run printed at its
    # COARSEST level, against the number of rows in that level's solution file.
    #
    # Measured over the 336 single-code runs on disk that wrote both files:
    #
    #     highest ratio among verified-correct runs      0.50
    #     threshold NDOF/rows > 2 fires on 8 runs        0 verified correct
    #                                                   8 of 8 timed out or
    #                                                   fell short of the
    #                                                   prescribed levels
    #
    # The failure it names is specific and fatal, and it is visible at LEVEL
    # ONE while there is still time to fix it. Three openPASO runs of one Stokes
    # task hit it with an identical NDOF of 592,387 against a 1936-point
    # probe grid — a solve two orders of magnitude larger than the
    # prescribed coarsest mesh, which completes level 1 and then cannot finish
    # level 2 inside the clock. Three runs, one cause, no warning.
    #
    # It fires on the mirror-image defect too, and says so: one run wrote a
    # solution file with 2 rows, which trips the same ratio from below.
    #
    # THE LEVEL'S SOLUTION FILE IS A FILE OF POINT VALUES (3 Dec 2026): of the coarsest level's files only those that
    # hold a value beside their coordinates (_value_columns, the hand-in families' own reading) are read. Measured until
    # then, development round 11: the first per-level file without a side in its name was read whatever it held, and a
    # run's own list of mesh nodes (nodes_level1.csv: x, y, z alone, 120 rows) stood for its solution file
    # (solution_level1_A.csv, 103,680 rows of point values), so a three-component field's NDOF = 360 fired this finding
    # in 18 replies of one run and in one of another, both right; the finding fired on nothing else in that round.
    if levels:
        k0 = min(levels)
        sol0 = [f for f in sols if _level_of(f) == k0 and not _side_of(f) and _value_columns(f)] or \
               [f for f in sols if _level_of(f) == k0 and _value_columns(f)]
        nd = None
        for p in _level_logs(work, k0):
            m = _DOF_LINE.search(p.read_text(errors="ignore"))
            if m:
                nd = int(m.group(1))
                break
        if nd and sol0:
            try:
                rows = sum(1 for _ in open(sol0[0], errors="ignore")) - 1
            except OSError:
                rows = 0
            if rows > 0 and nd > 2 * rows:
                out.append({"sequence": "discretisation size", "values": [],
                            "finding": (
                    f"AT YOUR COARSEST LEVEL YOUR OWN NDOF IS {nd} AGAINST "
                    f"{rows} ROWS in {sol0[0].name} — a ratio of "
                    f"{nd / rows:.0f}. Two causes produce this, and they need "
                    f"opposite fixes: (a) the mesh is far larger than the "
                    f"coarsest level the task prescribes, so level 1 is "
                    f"already an expensive solve and the finer levels cannot "
                    f"finish — re-read the prescribed mesh sizes and start at "
                    f"the coarsest one; or (b) the solution file has far fewer "
                    f"rows than the task's probe grid, so the deliverable is "
                    f"short whatever the solve did. Check which one you have "
                    f"NOW: fixing it at level 1 costs one solve, at level 3 "
                    f"it costs the whole ladder.")})

    # 1c. A SOURCE TERM BUILT FROM ELEMENT-LOCAL COORDINATES.
    #
    # This is a STATIC read of the agent's own script, which is a departure
    # from the rest of this file, and it is here because it is the one failure
    # that no numeric self-check can see. Measured on one recorded run: the
    # run bound `x` and `y` to specialcf.xref(2) — the position inside the
    # reference element — while its source term was stated in global
    # coordinates. Its own comment read "reference coordinates which equal
    # physical coords for unit square". They do not.
    #
    # The consequence is invisible to every self-consistency test: the form
    # assembles, the solve succeeds, the successive differences fall smoothly,
    # the audit passed it, and the answer is wrong. Replaying its script
    # unchanged reproduces 6.158955e-02 against the correct 7.196098e-02, and
    # order 0.028 against 2.069 measured against an independent reference.
    #
    # Only flagged when the run ALSO has a coordinate-indexed deliverable, so
    # a legitimate use of xref (a per-element quantity, an error indicator) in
    # a run that never claims a global field is left alone.
    if levels:
        for script in [q for q in work.rglob("*.py") if not _is_backup(q)][:40]:
            if _SCRATCH & set(script.relative_to(work).parts[:-1]):
                continue
            try:
                text = script.read_text(errors="ignore")
            except OSError:
                continue
            if "specialcf.xref" not in text:
                continue
            rebinds = re.search(
                r"^\s*(?:x|y)\s*=\s*\w*xref\w*\s*\[", text, re.M) or \
                re.search(r"xref\s*=\s*specialcf\.xref", text)
            if not rebinds:
                continue
            out.append({"sequence": "source coordinates", "values": [],
                        "finding": (
                f"{script.name} BUILDS AN EXPRESSION FROM specialcf.xref, "
                f"WHICH IS THE POSITION INSIDE THE REFERENCE ELEMENT, NOT ON "
                f"THE DOMAIN. If your source term, coefficient or boundary "
                f"data was stated in global coordinates, this is silently a "
                f"different function: it repeats the same small range in every "
                f"element. Nothing raises — the form assembles, the solve "
                f"succeeds, and the refinement study looks orderly while "
                f"converging to the wrong answer. In NGSolve the `x` and `y` "
                f"you get from `from ngsolve import *` ARE the global "
                f"coordinates; do not rebind them. Check it in one line: your "
                f"source evaluated at an interior point must equal the "
                f"arithmetic you do by hand for that point, and must not "
                f"change when you look at a different element containing it. "
                f"(Measured: against an independent reference the same script "
                f"converges at order 0.028 in the xref form and at 2.069 in "
                f"global x, y.)")})
            break

    # 1d. (retired 7 Nov 2026, math review B) the reported residual against a max-norm disagreement of the files,
    # with thresholds of its own (1e-5, 5 %): the interface files are judged by the catalogue's interface rule
    # (interface_continuity_findings), one definition, no number of its own.

    # 2. the same deliverable must not be delivered twice with different content
    # A PARTICIPANT'S OWN DUMP IS NOT A SECOND COPY OF A DELIVERABLE, AND THIS
    # CHECK TOLD AN AGENT TO DELETE THE FILE HOLDING ITS ONLY CORRECT FLUX.
    #
    # The two sides write `interface_level<k>.csv` into their OWN directories
    # by the participant contract. Those share a basename and differ in
    # content -- because they are two SIDES, not two copies -- so this check
    # named them and prescribed "delete scratch copies in subdirectories".
    #
    # MEASURED on one run: it obeyed, deleting side_A/ and side_B/
    # interface_level{1,2,3}.csv, and its next call went looking for one of
    # them and got `[file not found]`. Its handed-in flux column had been
    # re-derived from nodal values and was wrong by 114% at the finest level,
    # while the files it had just deleted cancelled to 0.288% -- the same
    # number a sibling run handed in that was correct. Our advice destroyed
    # the recovery.
    #
    # A directory holding exports.json is a participant's own working
    # directory, which is a fact about openPASO's own contract and needs no
    # knowledge of the caller's task.
    def _is_participant_dir(d: Path) -> bool:
        try:
            return (d / "exports.json").is_file() or (d / "config.json").is_file()
        except OSError:
            return False

    by_name: dict[str, set] = {}
    for f in work.rglob("*.csv"):
        if not _LEVEL_FILE.match(f.name) or _csv_role(f) in ("raw", "weights"):
            continue
        if f.parent != work and _is_participant_dir(f.parent):
            continue
        try:
            digest = hashlib.sha256(f.read_bytes()).hexdigest()
        except OSError:
            continue
        by_name.setdefault(f.name, set()).add(digest)
    clashes = sorted(n for n, d in by_name.items() if len(d) > 1)
    if clashes:
        out.append({"sequence": "duplicate deliverables", "values": [],
                    "finding": (
            f"MORE THAN ONE DIFFERING COPY of {clashes[:4]}. Whoever verifies "
            f"your results cannot tell which one you meant and rejects the "
            f"result set. Keep exactly one copy of each deliverable; delete "
            f"scratch copies in subdirectories before you deliver. This does "
            f"NOT mean a participant's own dumps: a directory holding "
            f"exports.json is that side's working directory, its files are "
            f"the ones your deliverable has to be BUILT FROM, and they are "
            f"not counted here.")})
    # 3. an incomplete or self-contradicting level set
    #
    # One run delivered solution_level1.csv and nothing else, with an empty
    # RESULT.txt, and this audit called it clean: the run-log check above only
    # asks about levels that HAVE a solution file, so one level with its log
    # looked complete. The result set was one level of four.
    # RESULT.txt is not always at the top level; an independent check finds it
    # anywhere.
    text = ""
    _sf = _summary_file(work)
    if _sf is not None and _sf.is_file():
        text = _sf.read_text(errors="ignore")
    if levels:
        span = max(levels)
        gaps = [k for k in range(1, span + 1) if k not in levels]
        if gaps:
            out.append({"sequence": "level sequence", "values": [],
                        "finding": (
                f"MISSING LEVEL(S) {gaps}: you have files for {sorted(levels)}, "
                f"so the sequence has a hole. A refinement study is counted "
                f"across the whole prescribed sequence.")})
        m = re.search(r"^\s*LEVELS\s*=\s*(\d+)", text, re.M)
        if m and int(m.group(1)) != len(levels):
            out.append({"sequence": "levels claimed", "values": [],
                        "finding": (
                f"Your summary file says LEVELS = {m.group(1)} but {len(levels)} "
                f"level(s) of solution files are present. The two are compared; "
                f"make them agree.")})
        if len(levels) < 3:
            out.append({"sequence": "level count", "values": [],
                        "finding": (
                f"ONLY {len(levels)} LEVEL(S) DELIVERED. A refinement study "
                f"needs a mesh sequence of at least three; an observed order "
                f"cannot be fitted from fewer, so a short result set establishes "
                f"no order, however good the levels are.")})
    if not text.strip():
        out.append({"sequence": "summary file", "values": [],
                    "finding": (
            "YOUR SUMMARY FILE IS MISSING OR EMPTY. The per-level files "
            "beside it are not read as an answer without the summary your "
            "task asks for.")})
    else:
        # A SUMMARY THAT CONTRADICTS ITS OWN NUMBER. Measured: a run wrote
        # CONVERGED beside a relative change of 0.1438 that its own shell
        # output had printed a minute earlier, with 22 minutes unused.
        _conv = re.search(r"^\s*([A-Z][A-Z0-9_]*)\s*=\s*CONVERGED\s*$", text, re.M)
        _chg = re.search(r"^\s*([A-Z0-9_]*REL[A-Z0-9_]*CHANGE[A-Z0-9_]*)\s*=\s*([-+0-9.eE]+)\s*$", text, re.M)
        try:
            _v = float(_chg.group(2)) if _chg else None
        except ValueError:
            _v = None
        # THE LEVEL CHANGE, ONE DEFINITION (interface_stats.level_change, the catalogue's): per field, at the points
        # every level's files share, ||u_L - u_(L-1)|| / S(u_L, u_(L-1)), weighted by the points' cell measures
        # (file_points_weights);
        # MAX_REL_CHANGE is the largest over the fields. A summary is judged against it and against the catalogue's
        # convergence check, with no number of the audit's own.
        _measured, _conv_fail = [], []
        try:
            _vecs: dict = {}
            _sequences_from_level_csvs(work, vectors=_vecs)
            _measured = measured_level_changes(_vecs, work)
            if _conv:
                _conv_fail = [f for f in convergence_findings(work, _vecs)
                              if not f.get("informational") and "(claimed order)" not in f.get("sequence", "")]
        except Exception:                                    # noqa: BLE001
            pass
        if _conv and _conv_fail:
            out.append({"sequence": "summary consistency", "values": [] if _v is None else [_v], "priority": 40,
                        "finding": (
                f"YOUR SUMMARY CONTRADICTS YOUR FILES: {_conv.group(1)} = CONVERGED while the convergence check of "
                f"the files beside it fails ({_whole_or_cut(_conv_fail[0]['finding'], 300)}). Written as converged it is an "
                f"affirmative wrong claim. Say in the summary that it is not converged, or find what keeps the "
                f"change from shrinking and refine again.")})
        if _chg and _v is not None and _measured:
            _worst = max(_measured, key=lambda t: t[1])
            # THE STATED VALUE AT ITS PRINT PRECISION: the summary prints the largest level change with the digits
            # of its literal, which carry half a unit in its last digit; a stated value farther than that from the
            # measured one is not what the files show
            _lit = _chg.group(2).strip()
            _mant = re.split(r"[eE]", _lit.lstrip("+-"))[0]
            _exp = int(re.split(r"[eE]", _lit)[1]) if re.search(r"[eE]", _lit) else 0
            _dec = len(_mant.split(".")[1]) if "." in _mant else 0
            _half = 0.5 * 10.0 ** (_exp - _dec)
            # and the measured value at the precision its files print (measured_level_changes): the coarser decides
            if abs(_v - _worst[1]) > max(_half, _worst[2]):
                _shown = ", ".join(f"{n} {v:.3e}" for n, v, _b in sorted(_measured, key=lambda t: -t[1])[:6])
                out.append({"sequence": "summary consistency", "values": [_v, _worst[1]], "priority": 40,
                            "finding": (
                    f"YOUR SUMMARY STATES {_chg.group(1)} = {_v:g}, WHICH YOUR FILES DO NOT SHOW: the level change "
                    f"between your last two levels is {_shown} (||u_L - u_(L-1)|| over the pooled norm of the two "
                    f"levels, at the points both files share, weighted). A number in a summary is measured from "
                    f"the files it stands beside, by this definition, to the digits it prints.")})
    # 4. a hand-rolled sampler with the wrong shape-function normalisation
    #
    # Two recorded runs were lost to a sampler, not a solver. One run's
    # extractor wrote the QUAD4 factor 0.25 into a HEX8 shape function instead
    # of 0.125, so sum(N) = 2 and the delivered field was 2*u(x/2, y/2) -- a
    # fixed wrong field, converged to at order -0.035. Another's read the
    # nearest node's value, an O(h) reconstruction that caps the measured
    # order at 1.
    #
    # Both are visible in the agent's own scripts, without any key.
    for script in sorted(q for q in work.rglob("*.py") if not _is_backup(q)):
        try:
            src = script.read_text(errors="ignore")
        except OSError:
            continue
        # THE 0.25 FACTOR IS WRONG ONLY ON A THREE-FACTOR (HEX) PRODUCT. Measured: the same factor on
        # a four-node FACE function of a hex mesh -- 0.25 (1 - xi)(1 - eta), which is right -- drew
        # this finding 18 times in three cells.
        if re.search(r"hex8|HEX8|8\s*,?\s*#\s*nodes|zeta", src) and re.search(
                r"0\.25\s*\*\s*\(1\s*[-+]\s*xi[^()\n]*\)\s*\*\s*\(1\s*[-+]\s*eta[^()\n]*\)"
                r"\s*\*\s*\(1\s*[-+]\s*zeta", src):
            out.append({"sequence": script.name, "values": [],
                        "finding": (
                "SHAPE-FUNCTION NORMALISATION: this script builds a "
                "three-dimensional (hex) shape function with the factor 0.25, "
                "which is the QUAD4 value. For HEX8 it is 0.125, and with 0.25 "
                "the functions sum to 2 rather than 1 -- every sampled value is "
                "doubled AND, if the same N is used to invert the geometry, the "
                "point located is halved. Check sum(N) == 1 at any point.")})
        # `np.argmin(dist)` is also how a Stokes deck pins its pressure at the
        # domain centre, which is correct and unrelated. Require the argmin to
        # sit in a script that WRITES the deliverable CSV, and to be looking
        # up a field value, before calling it a sampling defect.
        writes_probe_csv = re.search(r"_level|probe", src, re.I)
        # A pressure PIN also uses argmin(distance) -- "pin the pressure at the
        # node nearest the centre" is correct, required in a Stokes problem,
        # and not sampling. Require the index to be used to READ A FIELD, and
        # exclude the pin idiom by name.
        looks_up_value = re.search(
            r"\[\s*(closest_id|nearest_idx|closest|nearest)\s*\]", src, re.I)
        is_pressure_pin = re.search(r"pin_p|pin_pressure|pressure_pin|pin_dof",
                                    src, re.I)
        if writes_probe_csv and looks_up_value and not is_pressure_pin and \
                re.search(r"argmin\(.*dist|closest_id|nearest[_ ]node", src, re.I) and \
                not re.search(r"probes\(|compute_colliding_cells|\.sample\(", src):
            out.append({"sequence": script.name, "values": [],
                        "finding": (
                "NEAREST-NODE SAMPLING: this script reads the value at the "
                "closest node instead of interpolating inside the element. That "
                "is a piecewise-constant reconstruction with O(h) error, and it "
                "CAPS your measured convergence order at 1 however good the "
                "solve is. Measured: nearest-node gives order 1.12, 1.00, 0.93 "
                "on a field where shape functions give 1.80, 2.03, 2.01. "
                "This finding reads the script; the files it wrote are judged "
                "themselves by the hand-in check, each value against your "
                "field_level<k>.csv read by its own cells at the value's point "
                "(a nearest node's value departs from it wherever the field is "
                "not constant), which needs those dumps and their "
                "cells_level<k>.json: without them the files alone cannot show "
                "it, and deleting or renaming this script removes this finding "
                "while the files stay as they are.")})
    return out



_IFACE_COORD_NAMES = ("x", "y", "z")
_IFACE_FLUX_PREFIXES = ("q", "t")      # qn, q, tx, ty, tz, traction_x, ...


from tools.interface_stats import REL_FLOOR as _REL_FLOOR      # the one relative zero floor
from tools.vv_standards import TAU_P                            # the one tolerance of an order


def _qc():
    """core.quality_checks, importable from any entry point."""
    try:
        from core import quality_checks as qc
    except Exception:                                      # noqa: BLE001
        import sys as _sys
        _here = str(Path(__file__).resolve().parents[1])
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from core import quality_checks as qc
    return qc


def _interface_curve(points, allow_gaps=False, legs=None, digits=None):
    """quality_checks.interface_curve, importable from any entry point."""
    return _qc().interface_curve(points, legs=legs, allow_gaps=allow_gaps, digits=digits)


def _curve_legs(points, allow_gaps=False, legs=None, digits=None):
    """The straight legs of a BENT 2-D interface, from the legs the result DECLARES (config.json "interface_legs":
    [[axis, position, from, to], ...]; `legs`).

    (legs, None) for two or more declared legs, each a dict of quality_checks.interface_curve ("idx", "t", "n",
    "c"). (None, None) when the points lie on one straight line to the coordinate identity (interface_stats.coord_rel
    of `digits`), or are not a set of (x, y) points: the one-line reading of the caller applies. (None, why) when
    they do not lie on one straight line and no legs are declared, or do not lie on the declared legs: the caller
    abstains and says why. Nothing about the geometry is inferred."""
    try:
        import numpy as np
        P = np.atleast_2d(np.asarray(points, float))
        if P.ndim != 2 or P.shape[0] < 3 or P.shape[1] != 2 or not np.isfinite(P).all():
            return None, None
    except Exception:                                      # noqa: BLE001
        return None, None
    try:
        cur, why = _interface_curve(P, legs=legs, digits=digits)
    except Exception:                                      # noqa: BLE001
        return None, None
    if cur is None:
        return None, f"do not form one curve ({why})"
    got = [g for g in cur["legs"] if g["t"] is not None]
    if len(got) < 2:
        return None, None
    return got, None


def declared_interface_legs(folder) -> list | None:
    """The legs a side's config.json declares ("interface_legs"), or None."""
    try:
        cfg = json.loads((Path(folder) / "config.json").read_text() or "{}")
        lg = cfg.get("interface_legs")
        return lg if isinstance(lg, list) and lg else None
    except Exception:                                      # noqa: BLE001
        return None


def _claims_side(folder: Path, side: str, work: Path | None = None) -> bool:
    """THE SIDE FOLDER `folder` IS SIDE `side`'S, by the one rule the catalogue reads (core.catalogue_inputs.side_claim;
    batch 10Q item 19, 13 Nov 2026): the problem file beside its config.json names the side (problem_<s>.json), else
    its folder's name (<s> or side_<s>); else the problem it is paired with by elimination among `work`'s side folders
    (catalogue_inputs.paired_by_elimination: exactly one supplied problem unclaimed and this folder the one unmatched;
    batch 10Q items 30 and 32). Until item 19 the audit read its own, wider convention: any folder whose name ended in
    _<s> (a folder dom_A was side A's), or sideA."""
    from core.catalogue_inputs import paired_by_elimination, side_claim
    from core import problem_record as _PRc
    names, _how = side_claim(Path(folder))
    if not side:
        return False
    if str(side).lower() in names:
        return True
    if work is None:
        return False
    _wd, rec = _PRc.session_of(Path(folder))
    return paired_by_elimination(Path(folder), list(_side_dirs(Path(work))), rec) == str(side).lower()



def _along_interface(points):
    """Which coordinate runs ALONG the interface, and its values.

    A deliverable is written on the probe points a task prescribes and an
    export on the solver's own interface nodes; they are the same line and
    almost never the same points (measured: 44 against 31 in the run this was
    written for). So they are compared as functions of the coordinate that
    varies, not point by point.
    """
    if not points:
        return None, []
    dims = len(points[0])
    spans = [max(p[d] for p in points) - min(p[d] for p in points)
             for d in range(dims)]
    axis = max(range(dims), key=lambda d: spans[d])
    return (axis, [float(p[axis]) for p in points]) if spans[axis] > 0 else (None, [])


def _interp_on(xs, ys, at):
    """Linear interpolation of (xs, ys) at `at`, or None outside their span.

    NEVER EXTRAPOLATES. A deliverable point beyond the exported span has no
    comparison available, and inventing one there is how a check of this kind
    produces its first false accusation.
    """
    pairs = sorted(zip(xs, ys))
    lo, hi = pairs[0][0], pairs[-1][0]
    _ct = _ctol(None, hi - lo, [lo, hi])                     # the coordinate identity of the span
    if at < lo - _ct or at > hi + _ct:
        return None
    for (x0, y0), (x1, y1) in zip(pairs, pairs[1:]):
        if x0 - _ct <= at <= x1 + _ct:
            if x1 == x0:
                return y0
            w = (at - x0) / (x1 - x0)
            return y0 + w * (y1 - y0)
    return pairs[-1][1]


def _read_iface_by_header(path):
    """(points, values, fluxes) split by the file's OWN header names.

    The scalar heat layout x,y,u,q is one case, not the definition: a
    thermo-mechanical interface carries x,y,T,ux,uy,q,tx,ty, and reading it
    through the scalar layout takes ty for the flux. Coordinates are the
    leading x/y/z columns; flux components are the TRAILING run of columns
    whose names start with q or t (q, tx, ty ...); everything between is the
    field trace. Header-less or unsplittable files fall back to the scalar
    reader so 4-column behaviour is unchanged. Returns None when unreadable.
    Note "T" (temperature) starts with t too -- which is why only the
    TRAILING run counts as flux: T sits before the displacement columns, so
    the trailing scan stops before it.
    """
    try:
        rows = [r for r in path.read_text(errors="replace").splitlines()
                if r.strip()]
        if len(rows) < 2:
            return None
        hdr = [c.strip().lower() for c in rows[0].split(",")]
        if any(ch.isdigit() for ch in rows[0].replace(",", " ").split()[0]):
            return None                        # no header line: caller falls back
        ncoord = 0
        for name in hdr:
            if name in _IFACE_COORD_NAMES:
                ncoord += 1
            else:
                break
        nflux = 0
        for name in reversed(hdr[ncoord:]):
            if name and name[0] in _IFACE_FLUX_PREFIXES and name not in ("t",):
                nflux += 1
            else:
                break
        if ncoord < 1 or nflux < 1 or ncoord + nflux >= len(hdr) + 1:
            return None
        nval = len(hdr) - ncoord - nflux
        pts, vals, flux = [], [], []
        for r in rows[1:]:
            parts = [c.strip() for c in r.split(",")]
            if len(parts) != len(hdr):
                return None
            nums = [float(c) for c in parts]
            pts.append(tuple(nums[:ncoord]))
            vals.append(nums[ncoord:ncoord + nval] or [0.0])
            flux.append(nums[ncoord + nval:])
        return pts, vals, flux
    except Exception:                          # noqa: BLE001
        return None


def _read_iface(path, _IF, want_flux=True):
    """Header-aware read with the scalar reader as the fallback."""
    got = _read_iface_by_header(path)
    if got is not None:
        return got
    try:
        g, _why = _IF.read_interface_csv(path, 2, 1, 1 if want_flux else 0)
    except Exception:                          # noqa: BLE001
        return None
    return g




def _trace_in_flux_column(work: Path, q: Path, mine, traces) -> dict | None:
    """A handed-in interface file whose flux column IS a trace column -- its own, or that of a
    side's dump at the same points -- named with the two files. Measured: a deliverable whose
    q column was its own u column at every row, written by a script that read a three-column
    table (x, y, q) as the four-column dump (x, y, u, q)."""
    import numpy as np
    pts, vals, flux = mine
    try:
        F = np.asarray([[float(c) for c in f] for f in flux], float)
        V = np.asarray([[float(c) for c in v] for v in vals], float)
    except (TypeError, ValueError):
        return None
    if F.ndim != 2 or not F.size:
        return None

    def _same(a, b) -> bool:
        big = float(np.max(np.abs(b))) if b.size else 0.0
        return big > 0 and a.shape == b.shape and float(np.max(np.abs(a - b))) <= _RF0 * big

    def _names(path, n_flux, n_val):
        """(flux column names, trace column names) from a file's own header, by position."""
        try:
            head = [c.strip() for c in path.read_text(errors="replace").splitlines()[0].split(",")]
        except (OSError, IndexError):
            head = []
        fl = head[-n_flux:] if n_flux and len(head) >= n_flux else []
        tr = head[-n_flux - n_val:-n_flux] if n_val and len(head) >= n_flux + n_val else []
        return fl, tr

    _fl_names, _ = _names(q, F.shape[1], V.shape[1] if V.ndim == 2 else 0)

    def _say(src, c, v, n_val, at_points):
        try:
            where = src.relative_to(work)
        except ValueError:
            where = src
        _, tr = _names(src, F.shape[1], n_val)
        fname = _fl_names[c] if c < len(_fl_names) else f"flux column {c + 1}"
        tname = tr[v] if v < len(tr) else f"trace column {v + 1}"
        return {"sequence": f"deliverable flux {q.name}", "values": [], "priority": 24, "finding": (
            f"THE FLUX COLUMN OF {q.name} IS A TRACE: its {fname} column equals the {tname} column of "
            f"{where}{' at its points' if at_points else ''}, at every one of its {len(F)} rows. A trace "
            f"was written where the outward flux belongs -- a table read by column position with "
            f"another column layout does this (a three-column x, y, q table read as the four-column "
            f"x, y, u, q file). Write the column from that side's flux, read by its header name from "
            f"its own interface_level<k>.csv.")}
    if V.ndim == 2 and V.shape[0] == F.shape[0]:
        for c in range(F.shape[1]):
            for v in range(V.shape[1]):
                if _same(F[:, c], V[:, v]):
                    return _say(q, c, v, V.shape[1], False)
    axis, xs = _along_interface(pts)
    if axis is None:
        return None
    for src, tpts, tvals in traces:
        taxis, txs = _along_interface(tpts)
        if taxis != axis:
            continue
        try:
            TV = np.asarray([[float(c) for c in v] for v in tvals], float)
        except (TypeError, ValueError):
            continue
        for c in range(F.shape[1]):
            for v in range(TV.shape[1]):
                col = [_interp_on(txs, list(TV[:, v]), x) for x in xs]
                keep = [i for i, b in enumerate(col) if b is not None]
                if len(keep) >= max(4, len(xs) // 2) and _same(F[keep, c], np.asarray([col[i] for i in keep])):
                    return _say(src, c, v, TV.shape[1], True)
    return None






def export_findings(work: Path) -> list[dict]:
    """A defect that lives in the EXPORT, not the solve, and caps the outcome: NEAREST-NODE SAMPLING INSTEAD OF
    INTERPOLATION, read by the one rule of probe_sampling_findings (more probes than the side's own level has nodes,
    no more distinct values than nodes, each of them a node's). Only that finding: its fix is to read the field again,
    never to solve again (the caller says so); the other finding of probe_sampling_findings, one value filling a
    region, is not.

    Measured, the largest single recoverable defect across the recorded runs: 99 runs with openPASO and 86 without
    carried the fingerprint, and on one 4C problem the same solve gave order +1.9516 read by bilinear interpolation and
    +1.0179 read by nearest node -- and +1.0179 is exactly what the result set reported. A transposed row order is no
    defect (an independent check pairs each delivered row with the reference at that row's own coordinates; measured:
    order 1.9796 either way); a check on it was written, measured and removed.

    (Until 7 Nov 2026 this read its own signature: exactly (N-1)^2 + 1 distinct values, the count nearest-node
    sampling returns on a structured mesh of N cells per side, at two levels or more, with at least 100 values and
    fewer than a quarter of them distinct, rounded to 12 decimals: a rule for one mesh shape, with numbers of its own.
    The rule left is general and derived: a probe file copied from nodes takes node values only.)"""
    return [f for f in probe_sampling_findings(work) if str(f.get("finding", "")).startswith("NEAREST-NODE SAMPLING")]


def _at_digits(v: float, p: int) -> float:
    """v printed with p significant digits and read back: the number a file printing p digits holds for v."""
    return float(f"{float(v):.{max(int(p), 1) - 1}e}")


def _column_digits(printed) -> int | None:
    """The significant digits a column of a file prints its numbers with: the most any of them has (its mantissa's
    digits less their leading zeros), as core.catalogue_inputs._digits reads a whole file, here of one column (a file
    may print its coordinates and its values in two formats)."""
    best = 0
    for s in printed:
        m = re.split(r"[eE]", str(s).strip().lstrip("+-"))[0].replace(".", "").lstrip("0")
        best = max(best, len(m))
    return best or None


def _dump_node_values(path: Path) -> tuple:
    """(node count, the values a side's own field_level<k>.csv holds at its nodes -- every column that is not a
    coordinate --, the digits those columns print them with)."""
    rows = [r for r in path.read_text(errors="replace").splitlines() if r.strip()]
    hdr = [c.strip() for c in rows[0].split(",")]
    keep = [i for i, h in enumerate(hdr) if h.lower() not in _IFACE_COORD_NAMES]
    held: set = set()
    printed: list = []
    for r in rows[1:]:
        cells = r.split(",")
        for i in keep:
            if i < len(cells):
                held.add(float(cells[i]))
                printed.append(cells[i])
    return len(rows) - 1, held, _column_digits(printed)


def _declared_digits(side_dir: Path) -> int:
    """THE PRINT DIGITS OF A SIDE'S FILES, by the catalogue's one reader of the datum (core.catalogue_inputs.
    declared_print_digits: the print_digits its config.json declares, else full precision, FULL_PRECISION_DIGITS = 17;
    a side that declares none states that its files print full precision, and files that print fewer contradict it,
    declaration_contradictions). Never the digits a file or a column prints: one reader per datum, for every reader of
    the catalogue and of the audit."""
    from core.catalogue_inputs import declared_print_digits
    try:
        cfg = json.loads((Path(side_dir) / "config.json").read_text() or "{}")
    except (OSError, ValueError):
        cfg = {}
    return declared_print_digits(cfg)


def _all_node_values(values, held: set, p) -> bool:
    """Whether every value of a probe column is a value the side's dump holds at a node, both read to p significant
    digits, the coarser of the two files' printings (None: as printed): what copying a node's value gives, and what
    interpolating between nodes does not, wherever the field is not constant."""
    if not held:
        return False
    if p:
        at = {_at_digits(x, p) for x in held}
        return all(_at_digits(v, p) in at for v in set(values))
    return all(v in held for v in set(values))


# ONE VALUE FILLS, ITS PROBE MINIMUM: a SETTING (stated, not derived; main's F6, 7 Nov 2026). With its majority rule it
# decides one finding, which holds the audit's summary step (ladder step 6) and decides no label, no verdict of the
# catalogue and no refusal. Measured on the recorded runs (batch 10, item 2): 88 firings in 47 runs; the catalogue's
# solve check names none of them, the solve rule applied to the same values 56.
_ONE_VALUE_MIN_PROBES = 100


def _one_value_against_dump(work: Path, q: Path, side: str, k, hdr: list, cols: list, name: str, mode_v: float) -> str:
    """What the ONE VALUE FILLS finding can say of its cause (E1): the file's points where `name` reads `mode_v`, read on
    the side's own level-k dump by its own cells (core.catalogue_inputs.read_sides, the reading every check makes, and
    declared_cells.Elements.evaluate). The dump holds the value too where, at every such point, its field departs from
    it by at most the half unit of the declared printing of the field's largest value; else the file departs from the
    dump, the count and the largest departure said. Without a dump, or without a column of that name in it, both causes
    are named and how to tell them apart."""
    causes = (f"Two causes give this, and the files at hand do not tell which: the field itself holds {mode_v:g} over "
              f"that region (when the value is 0.0: never solved there, or overwritten after the solve), or the file "
              f"was not written from the field at its points (a node lookup that read the wrong nodes, a column read "
              f"by position, a value written in place of the field's).")
    both = (causes + " Write the side's field_level<k>.csv dump with its "
            "cells_level<k>.json: this finding then reads the dump at these points and says which.")
    try:
        import numpy as np
        from core import catalogue_inputs as _CI
        from core.declared_cells import Elements
        dirs = [x for x in _side_dirs(work) if side and _claims_side(x, side, work)]
        if not dirs and (work / f"field_level{k}.csv").is_file():
            dirs = [work]
        if not dirs or k is None:
            return both
        s_ = _CI.read_sides(work, [dirs[0]])[0]
        if s_.unread.get(k) or (k in s_.dumps and k not in s_.cells):
            # THE DUMP IS ON DISK AND IT OR ITS CELLS ARE NOT READ: said as it is, with the side's own reason (read_sides:
            # the cells file that is missing, or what in it is not a cell), not as files still to be written. Measured: a
            # dump and its cells file lay on disk, the cells file listing each cell's dof numbers ("no cell of 24
            # nodes in dimension 3"), and this finding said "Write the side's field_level<k>.csv dump with its
            # cells_level<k>.json" at every audit
            _dump = f"{dirs[0].name}/field_level{k}.csv" if dirs[0] != work else f"field_level{k}.csv"
            _why = s_.unread.get(k) or _whole_or_cut(s_.cells_why.get(k) or f"cells_level{k}.json declares no cells", 300)
            return (causes + f" The side's dump {_dump} is on disk, and this finding cannot read it at these points: "
                    f"{_why}. With that mended it reads the dump at these points and says which.")
        if k not in s_.dumps or k not in s_.cells:
            return both
        head_d, rows_d = s_.dumps[k]
        if name not in head_d:
            return (f"The side's dump {dirs[0].name}/field_level{k}.csv holds no column {name} to compare it with. "
                    + both)
        P_cols = [hdr.index(c) for c in ("x", "y", "z")[:_CI._coords(head_d, rows_d).shape[1]] if c in hdr]
        A = np.array(cols, float).T
        at = A[:, hdr.index(name)] == mode_v
        P = A[at][:, P_cols]
        cells, degree = _CI.level_cells(s_, k)
        X = _CI.level_points(s_, k, _CI._coords(head_d, rows_d))
        E = Elements(X, cells, degree, _CI._digits_declared(s_, k))
        v = E.evaluate(rows_d[:, [head_d.index(name)]], P)[:, 0]
        scale = float(np.nanmax(np.abs(rows_d[:, head_d.index(name)])) or 0.0)
        floor = 0.5 * 10.0 ** (1 - _CI.declared_print_digits(s_.cfg)) * max(scale, abs(mode_v))
        read = np.isfinite(v)
        dep = np.abs(v[read] - mode_v)
        off = int(np.count_nonzero(dep > floor))
        where = f"{dirs[0].name}/field_level{k}.csv" if dirs[0] != work else f"field_level{k}.csv"
        if not read.any():
            return f"No point where it reads {mode_v:g} lies in a cell of the side's dump {where}. " + both
        if off == 0:
            return (f"Read at those points by its own cells, the side's own dump {where} holds {mode_v:g} there too "
                    f"(within its printing): the field itself is {mode_v:g} over that region; when the value is 0.0 "
                    f"the region was never solved (look at the free-dof mask the solve inverts on) or was overwritten "
                    f"after the solve.")
        j = int(np.argmax(dep))
        pt = ", ".join(f"{c:.6g}" for c in P[read][j])
        return (f"Read at those points by its own cells, the side's own dump {where} does not hold it: at {off} of the "
                f"{int(read.sum())} points its field departs from {mode_v:g} (the most at ({pt}), where it is "
                f"{float(v[read][j]):.6g}). So the file was not written from that field at its points: a node lookup "
                f"that read the wrong nodes, a column read by position, or a value written in place of the field's. "
                f"Write each value as {_own_cell_read(dirs[0], work)}, and leave the solve as it is. "
                + _own_cell_script(dirs[0], work))
    except Exception:                                          # noqa: BLE001
        return both


def _equal_columns(hdr: list, cols: list) -> tuple | None:
    """(a, b): the first two value columns of a file of point values that read the same number at every one of its
    points, not every one of them zero (two columns of zeros are a zero field's, the NEAR-ZERO finding's); None where
    no two do. The numbers are compared as the file prints them (the parsed numbers equal), as the ONE VALUE FILLS
    count reads them."""
    vals = [(n, c) for n, c in zip(hdr, cols) if n.lower() not in _IFACE_COORD_NAMES]
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            if vals[i][1] == vals[j][1] and any(v != 0.0 for v in vals[i][1]):
                return vals[i][0], vals[j][0]
    return None


def _equal_columns_against_dump(work: Path, side: str, k, hdr: list, cols: list, a: str, b: str) -> str:
    """What the TWO EQUAL COLUMNS finding can say of its cause, as _one_value_against_dump says it for ONE VALUE FILLS
    (E1): the side's own level-k dump read at the file's points by its own cells (core.catalogue_inputs.read_sides,
    the reading every check makes, and declared_cells.Elements.evaluate), its columns `a` and `b` compared there. They
    differ where, at some point, they depart from each other by more than the half unit of the declared printing of
    the larger of the two values (the file's columns then are not the field's), the most departing point said; ''
    where the dump holds them equal at every point too (the field itself is so, and nothing is named). Without a dump,
    its cells, or the two columns in it, both causes are named and how to tell them apart."""
    causes = (f"Two causes give this, and the files at hand do not tell which: the field's {a} and {b} are equal "
              f"everywhere, or the file was not written from the field at its points (one component written into "
              f"both columns, a row filled from one entry of a value array, a column read by position).")
    both = (causes + " Write the side's field_level<k>.csv dump with its cells_level<k>.json: this finding then reads "
            "the dump at these points and says which.")
    try:
        import numpy as np
        from core import catalogue_inputs as _CI
        from core.declared_cells import Elements
        dirs = [x for x in _side_dirs(work) if side and _claims_side(x, side, work)]
        if not dirs and (work / f"field_level{k}.csv").is_file():
            dirs = [work]
        if not dirs or k is None:
            return both
        s_ = _CI.read_sides(work, [dirs[0]])[0]
        where = f"{dirs[0].name}/field_level{k}.csv" if dirs[0] != work else f"field_level{k}.csv"
        if s_.unread.get(k) or (k in s_.dumps and k not in s_.cells):
            _why = s_.unread.get(k) or _whole_or_cut(s_.cells_why.get(k) or f"cells_level{k}.json declares no cells", 300)
            return (causes + f" The side's dump {where} is on disk, and this finding cannot read it at these points: "
                    f"{_why}. With that mended it reads the dump at these points and says which.")
        if k not in s_.dumps:
            return both
        head_d, rows_d = s_.dumps[k]
        if a not in head_d or b not in head_d:
            return f"The side's dump {where} holds no columns {a} and {b} to compare them with. " + both
        X = _CI._coords(head_d, rows_d)
        P_cols = [hdr.index(c) for c in ("x", "y", "z")[:X.shape[1]] if c in hdr]
        P = np.array(cols, float).T[:, P_cols]
        cells, degree = _CI.level_cells(s_, k)
        E = Elements(_CI.level_points(s_, k, X), cells, degree, _CI._digits_declared(s_, k))
        v = E.evaluate(rows_d[:, [head_d.index(a), head_d.index(b)]], P)
        read = np.all(np.isfinite(v), axis=1)
        if not read.any():
            return f"No point of the file lies in a cell of the side's dump {where}. " + both
        va, vb = v[read, 0], v[read, 1]
        floor = 0.5 * 10.0 ** (1 - _CI.declared_print_digits(s_.cfg)) * np.maximum(np.abs(va), np.abs(vb))
        dep = np.abs(va - vb)
        off = int(np.count_nonzero(dep > floor))
        if off == 0:
            return ""
        j = int(np.argmax(dep - floor))
        pt = ", ".join(f"{c:.6g}" for c in P[read][j])
        return (f"Read at those points by its own cells, the side's own dump {where} holds them different: at {off} "
                f"of the {int(read.sum())} points they depart from each other by more than its printing (the most at "
                f"({pt}), where {a} is {float(va[j]):.6g} and {b} is {float(vb[j]):.6g}). So the file was not written "
                f"from that field at its points: one component written into both columns, a row filled from one entry "
                f"of a value array, or a column read by position. Write each value as "
                f"{_own_cell_read(dirs[0], work)}, and leave the solve as it is. " + _own_cell_script(dirs[0], work))
    except Exception:                                          # noqa: BLE001
        return both


def probe_sampling_findings(work: Path) -> list[dict]:
    """Nearest-node sampling, read off the delivered files themselves.

    A probe file made by copying the nearest node's value takes node values only: no more distinct values than the
    side's own level has nodes; interpolation with the element's shape functions gives one value per probe wherever
    the field is not constant. Measured on a coupled run whose every field on both sides self-converged at order ~1.0
    with interface channels falling 4x per level: 36, 151 and 621 distinct values for 1936 probes at the three levels,
    from an argmin over node distances -- the order was the sampler's, not the solve's, and the audit had named the
    interface recovery for it. The served knowledge tells an agent to count its distinct values; this counts them.

    THE VALUES ARE COUNTED AS PRINTED: two probes carry one value when the file prints the same number at both (the
    parsed numbers equal), the identity of printed numbers (until 7 Nov 2026 rounded to 12 decimals, an absolute size
    of the audit's own). THE BOUND IS THE PIGEONHOLE PRINCIPLE: a file with more probes than the level has nodes must
    repeat values if it copies node values, and one interpolated need not, so such a file with no more distinct values
    than nodes is named; a file with no more probes than nodes fits the bound whatever it holds and is not judged
    (until 7 Nov 2026 a file needed 100 rows instead, a number of the audit's own). AND EVERY VALUE IS A NODE'S: a
    field symmetric about a line of mirrored probes repeats each value twice and can fit the bound too (measured: a
    symmetric field at 1936 probes, 968 values, a level of 1089 nodes), but its values lie between the nodes' values,
    so each probe value must be one the side's own dump holds at a node, both read to the side's print digits (the
    print_digits it declares, else full precision, 17: the catalogue's one rule, _declared_digits; never the digits a
    column prints). A finding on the export, never a defect of the result.
    ITS LIMIT, COARSE PRINTING (math review of 7 Nov 2026, second pass, B11): an interpolated file meets all three
    conditions only by coincidence while the printing resolves the field. With d printed digits the field's range
    holds about 10^d printable values; where the dump's nodes cover most of them (a coarse printing of a fine dump),
    a correct file meets all three conditions and is named. At the task's 12 digits this does not arise.

    ONE VALUE FILLS: one value at more probes than all the others together (a majority), in a file of at least
    _ONE_VALUE_MIN_PROBES probes. Both are SETTINGS, stated and not derived (main's F6, 7 Nov 2026): the finding they
    decide holds the audit's summary step (ladder step 6, _holds_summary) and nothing else -- no label, no verdict of
    the catalogue, no refusal. (Tried on 7 Nov 2026: "exactly one value repeats" also named a correct file whose probes
    on a held edge read its Dirichlet value, and one whose printing repeated a value once.)
    """
    from collections import Counter as _Counter
    out: list[dict] = []
    seen_sides: set = set()
    equal_by: dict = {}                  # side -> the files whose two value columns read alike at every point
    for q in sorted(_field_files(work)):
        side = (_side_of(q) or "").upper()
        k = _level_of(q)
        try:
            rows = [r for r in q.read_text(errors="replace").splitlines() if r.strip()]
        except OSError:
            continue
        if len(rows) < 2:
            continue
        hdr = [c.strip() for c in rows[0].split(",")]
        try:
            cols = list(zip(*[[float(c) for c in r.split(",")] for r in rows[1:]]))
        except ValueError:
            continue
        if len(cols) != len(hdr):
            continue
        n = len(rows) - 1
        _pair = _equal_columns(hdr, cols)
        if _pair:
            equal_by.setdefault(side or q.name, []).append((q, side, k, hdr, cols, _pair, n))
        worst = None
        for name, col in zip(hdr, cols):
            if name.lower() in _IFACE_COORD_NAMES:
                continue
            d = len(set(col))
            if worst is None or d < worst[1]:
                worst = (name, d)
        if worst is None:
            continue
        name, d = worst
        # THE NODE BOUND: the count of the side's own dump nodes at that level (no number of its own), and the values
        # the dump holds at them, as it prints them
        nodes, held, prec = None, None, None
        for d_ in [x for x in _side_dirs(work) if side and _claims_side(x, side, work)]:
            try:
                nodes, held, pd_ = _dump_node_values(d_ / f"field_level{k}.csv")
            except (OSError, ValueError):
                continue
            # both files' printing: the side's print digits (declared, else full precision; _declared_digits)
            prec = _declared_digits(d_)
        mode_v, mode_n = _Counter(cols[hdr.index(name)]).most_common(1)[0]
        one = n >= _ONE_VALUE_MIN_PROBES and mode_n > n - mode_n        # a majority, in a file of enough probes
        nearest = (nodes is not None and n > nodes >= d >= 2
                   and _all_node_values(cols[hdr.index(name)], held, prec))
        if not (one or nearest):
            continue
        key = side or q.name
        if key in seen_sides:
            continue
        seen_sides.add(key)
        if one:
            # A FIELD CONSTANT OVER A REGION HAS FEW VALUES TOO, and this finding named nearest-node sampling for it.
            # Measured on a coupled run whose probes were interpolated linearly from the dumps: 382 distinct values over
            # 1936 probes because the side's interior was exactly 0.0 -- never solved -- and most probes read that one
            # value. A nearest-node file spreads its probes over its node values instead (the measured one: 36 values
            # for 1936 probes, none of them a large share).
            # IT SAYS ONLY WHAT IT MEASURED (E1, development round 2, 17 Nov 2026): where the side's dump is on disk the
            # file's points are read on the dump's own cells and the finding says which holds -- the dump holds the value
            # too (the field is that value there), or the file departs from it (the values were not written from the
            # field at their points); without a dump both causes are named. Until then it asserted "this is not a
            # sampling signature" unmeasured, and was false twice (a dump non-zero where the file read 0; a right solve
            # zeroed by its own node lookup), one run giving up a right solve over it.
            cmp_ = _one_value_against_dump(work, q, side, k, hdr, cols, name, mode_v)
            out.append({"sequence": f"probe sampling {q.name}", "priority": 4,
                        "values": [float(d), float(n), float(mode_n)], "finding": (
                f"ONE VALUE FILLS {q.name}: {name} reads exactly {mode_v:g} at {mode_n} of "
                f"its {n} probe points (level {k}, side {side or '?'}), and only {d} distinct "
                f"values overall. A solved field with non-zero data is not constant over a region. " + cmp_)})
            continue
        out.append({"sequence": f"probe sampling {q.name}", "priority": 10,
                    "values": [float(d), float(n)], "finding": (
            f"NEAREST-NODE SAMPLING IN {q.name}: {name} takes only {d} distinct "
            f"values over {n} probe points (level {k}, side {side or '?'}), and the side's own level-{k} dump "
            f"has {nodes} nodes, fewer than the probes. A "
            f"file interpolated with the element's shape functions carries "
            f"one value per probe wherever the field is not constant; one that copies the nearest node's "
            f"value carries node values only, and its "
            f"error is O(h) whatever the solve's order -- every field, both "
            f"sides, one order, which is not a defect of the coupling. "
            f"Rewrite every per-level file with each probe's value {_own_cell_read(work)}, "
            f"never the nearest node's. " + _own_cell_script(work))})
    # TWO EQUAL COLUMNS: two value columns of a file of point values that read the same number at every one of its
    # points (_equal_columns), once per side with the side's other files alike named. IT SAYS ONLY WHAT IT MEASURED, as
    # ONE VALUE FILLS does (E1): the side's dump read at the file's points tells whether the field's two components are
    # equal there (then nothing is named) or the file departs from it (_equal_columns_against_dump). Measured until
    # then: files of point values whose uy column repeated ux at every row (each point evaluated alone, the one-point
    # evaluation's flat array of the components read by its first entry into both columns) were named by no finding of
    # their own.
    for _key, got in equal_by.items():
        q, side, k, hdr, cols, (a, b), n = got[0]
        cmp_ = _equal_columns_against_dump(work, side, k, hdr, cols, a, b)
        if not cmp_:
            continue
        others = [g[0].name for g in got[1:]]
        out.append({"sequence": f"equal columns {q.name}", "priority": 4, "values": [float(n)], "finding": (
            f"TWO EQUAL COLUMNS IN {q.name}: {a} and {b} read the same value at every one of its {n} points "
            f"(level {k}, side {side or '?'})" + (f", and so do they in {', '.join(others)}" if others else "")
            + f". A field whose {a} and {b} differ anywhere does not give this. " + cmp_)})
    return out


def _declared_extents(cfg: dict, d: int):
    """[(lo, hi)] per axis: the extent along each axis of the domain a side's config.json declares, where each end of
    it is a face of the domain, as the equation check reads the domain (core.catalogue_inputs._domain_of, in its
    order): the union of its regions' boxes, its box (x0, x1, y0, y1[, z0, z1]). None where it declares neither: a
    disk's extreme along an axis is one point of its circle, and a polygon's may be one corner, which the points of a
    file over a polygonal mesh of the domain need not come near (measured: probe points over a disk of radius 0.625
    end 0.028 before its extreme, at a spacing of 0.008), so those extents bound no file's points."""
    keys = ("x", "y", "z")[:d]
    try:
        if cfg.get("radius") is not None and cfg.get("center") is not None:
            return None
        if isinstance(cfg.get("regions"), list) and cfg["regions"]:
            return [(min(float(r[f"{a}0"]) for r in cfg["regions"]), max(float(r[f"{a}1"]) for r in cfg["regions"]))
                    for a in keys]
        if cfg.get("boundary") is not None:
            return None
        return [(float(cfg[f"{a}0"]), float(cfg[f"{a}1"])) for a in keys]
    except (KeyError, TypeError, ValueError, IndexError):
        return None


def point_span_findings(work: Path) -> list[dict]:
    """THE POINTS OF A FILE OF POINT VALUES SPAN THE SIDE'S DECLARED DOMAIN (one rule for any number of sides): along each
    axis, the stretch of the declared domain's extent (_declared_extents, the side's own config.json by the one
    ownership rule, _home_of) that lies beyond the file's first or last point is no wider than the file's own spacing
    there, the larger of the widest gap between two of its consecutive coordinates along that axis and the mean spacing
    of its points over the box they fill ((V / N)^(1/d)), plus the coordinate identity of its printing. A point set
    that covers an interval at its own resolution leaves no end of it wider than that: a lattice of points offset
    inside its cells leaves at each end at most the gap that wraps around a cell, and a scattered set (the centroids of
    an unstructured mesh) leaves a fraction of a cell, below its mean spacing. Named, once per family, where a file
    falls short of an end by more; judged only for a file whose points spread along every axis of the domain (a line
    or a plane of points samples no area or volume) and a side whose declared domain ends in a face along each axis (a
    box or regions). A finding on the points the file is for, not on its values: the checks that read its values run
    as before. Measured until then: files of point values whose points had one coordinate scaled by 0.75 (the points
    spanned 0.748 of the domain's height) were clean, every check reading their values at the points they named."""
    import numpy as np
    from core.conormal_flux import printed_digits as _pdig
    out: list[dict] = []
    fams: dict = {}
    for q in sorted(_field_files(work)):
        m = _LEVEL_FILE.match(q.name)
        if not m:
            continue
        fams.setdefault((m.group("kind").lower(), (m.group("side") or "").upper(), str(q.parent)), []).append(q)
    for (kind, side, _parent), files in sorted(fams.items()):
        short = []
        for q in sorted(files, key=lambda f: (_level_of(f) or 0)):
            home = _home_of(q, work)
            if home is None:
                continue
            try:
                cfg = json.loads((Path(home) / "config.json").read_text() or "{}")
                head, rows = _read_named_csv(q)
            except (OSError, ValueError, StopIteration):
                continue
            if not isinstance(cfg, dict):
                continue
            d = 3 if ("z" in head and "z0" in cfg) or ("z" in head and len(cfg.get("center") or []) == 3) else 2
            if not all(c in head for c in ("x", "y", "z")[:d]) or len(rows) < 2:
                continue
            ext = _declared_extents(cfg, d)
            if ext is None:
                continue
            P = np.array([[r[head.index(c)] for c in ("x", "y", "z")[:d]] for r in rows], float)
            if not np.all(np.isfinite(P)):
                continue
            lo_p, hi_p = P.min(axis=0), P.max(axis=0)
            box = hi_p - lo_p
            if np.any(box <= 0.0):
                continue                                   # a line or a plane of points: no area or volume sampled
            mean = float(np.prod(box) / len(P)) ** (1.0 / d)
            ident = _ctol(_pdig(q), max(hi - lo for lo, hi in ext), np.asarray(ext, float))
            for c, (lo, hi) in enumerate(ext):
                u = np.unique(P[:, c])
                spacing = max(float(np.max(np.diff(u))) if len(u) > 1 else 0.0, mean)
                ends = [(float(lo_p[c] - lo), "first"), (float(hi - hi_p[c]), "last")]
                gap, which = max(ends)
                if gap > spacing + ident:
                    short.append((q, c, (lo, hi), (float(lo_p[c]), float(hi_p[c])), gap, which, spacing,
                                  float(np.max(np.diff(u))) if len(u) > 1 else 0.0, mean))
                    break
        if not short:
            continue
        q, c, (lo, hi), (a, b), gap, which, spacing, widest, mean = short[0]
        ax = "xyz"[c]
        others = [s_[0].name for s_ in short[1:]]
        out.append({"sequence": f"point span {q.name}", "priority": 10, "values": [gap, spacing], "finding": (
            f"THE POINTS OF {q.name} DO NOT SPAN THE DECLARED DOMAIN: they span {ax} in [{a:.6g}, {b:.6g}] of the "
            f"declared [{lo:g}, {hi:g}] (level {_level_of(q)}, side {side or '?'})"
            + (f", and the points of {', '.join(others)} fall short alike" if others else "")
            + f": {gap:.3g} of the declared {ax} lies beyond their {which} point, while their own spacing along {ax} "
            f"is {spacing:.3g} (the widest gap between two of their consecutive {ax} is {widest:.3g}, the mean "
            f"spacing of the points {mean:.3g}). A file of point values over the domain holds points across all of "
            f"it, each end within the points' own spacing. Write the points your task prescribes (a coordinate "
            f"scaled or offset, or a range cut short, gives this); the checks that read the file's values judge them "
            f"at the points the file names.")})
    return out


def z_column_findings(work: Path) -> list[dict]:
    """A FILE OF POINT VALUES OF A TWO-DIMENSIONAL PROBLEM THAT CARRIES A z COLUMN IS NAMED (one rule for any number of
    sides): the points of a 2-D problem are x, y (the problem the side is judged against, catalogue_inputs.
    problem_dimension: its config.json's, the one recorded at the session's start where config.json contradicts it), so a
    column z beside them is one its problem does not have, and the file's header is not that of the problem's points.
    Named once per family of files, on the side's own folder by the one ownership rule (_home_of). A finding on the
    file's header, not on its values: the checks that read the values read them by their names, as before. Measured
    until then: right files of a plane problem handed in with the header x, y, z, ux, uy were clean at every audit."""
    from core import catalogue_inputs as _CI
    out: list[dict] = []
    fams: dict = {}
    for q in sorted(_field_files(work)):
        m = _LEVEL_FILE.match(q.name)
        if not m:
            continue
        fams.setdefault((m.group("kind").lower(), (m.group("side") or "").upper(), str(q.parent)), []).append(q)
    homes = _side_homes(work)
    dims: dict = {}
    for (kind, side, _parent), files in sorted(fams.items()):
        with_z, home = [], None
        for q in sorted(files, key=lambda f: (_level_of(f) or 0)):
            home = _home_of(q, work)
            try:
                head, _rows = _read_named_csv(q)
            except (OSError, ValueError, StopIteration):
                continue
            if home is not None and "z" in head:
                with_z.append(q)
        if not with_z or home is None:
            continue
        key = str(Path(home).resolve())
        if key not in dims:
            try:
                s_ = _CI.Side(name=Path(home).name, dir=Path(home))
                raw = json.loads((Path(home) / "config.json").read_text() or "{}")
                _CI.read_config(s_, raw, work=work, alone=len(homes) <= 1, peers=homes or [home])
                dims[key] = _CI.problem_dimension(s_)
            except Exception:                                # noqa: BLE001
                dims[key] = None
        if dims[key] != 2:
            continue
        names = ", ".join(q.name for q in with_z)
        out.append({"sequence": f"z column {with_z[0].name}", "priority": 10, "values": [], "finding": (
            f"{names} CARR{'Y' if len(with_z) > 1 else 'IES'} A z COLUMN, AND THE PROBLEM OF "
            + (f"SIDE {side}" if side else "THE RUN") + " IS TWO-DIMENSIONAL: a file of point values of a 2-D problem "
            "holds its points in x, y and its values beside them, so z is a column its problem does not have. The "
            "problem's points are x, y: write the header without z; the checks that read the file's values read "
            "them by their names.")})
    return out


def library_folder(*roots) -> str | None:
    """THE PARTICIPANT LIBRARY WHERE THE AGENT'S SCRIPT RUNS (development round 4, 20 Nov 2026): the folder of a copy of
    openPASO's participant library among the result's own folders -- the served contract writes openpaso_interface.py
    beside each side's participant (write_participant_contract) -- as an absolute path, which imports from a script run
    in the side's folder and in the work root alike. Each root (a work folder or a side's folder) is read first itself,
    then its folders one and two levels down, outside openPASO's scratch folders and hidden folders; a copy counts where it
    carries OwnElements. None where none of them holds one. Until then the texts named the copy in the cache of
    whichever process spoke: the harness's texts named its own home's cache, which the agent's shell does not see
    (ModuleNotFoundError, C6 s5 and C2 s2 of round 4; C2 s2 then wrote its own shape functions)."""
    for r in roots:
        if not r:
            continue
        try:
            base = Path(r).resolve()
        except (OSError, RuntimeError):
            continue
        cands = [base] + sorted(d for d in set(list(base.glob("*/")) + list(base.glob("*/*/"))) if d.is_dir())
        for d in cands:
            try:
                rel = d.relative_to(base)
            except ValueError:
                continue
            if _SCRATCH & set(rel.parts) or any(p.startswith(".") for p in rel.parts):
                continue
            q = d / "openpaso_interface.py"
            try:
                if q.is_file() and "class OwnElements" in q.read_text(errors="ignore"):
                    return str(d)
            except OSError:
                continue
    return None


def _library_path(*roots) -> tuple:
    """(path, what it is) of the participant library a script of the agent's imports: the copy among the result's own
    folders (library_folder), else the copy this process made outside the product tree (core.coupling_driver.
    _participant_lib_copy, the one a coupled participant's PYTHONPATH carries), else (None, '')."""
    lib = library_folder(*roots) if roots else None
    if lib:
        return lib, "the copy the served contract wrote beside the side's participant"
    try:
        from core.coupling_driver import _participant_lib_copy
        lib = _participant_lib_copy()
    except Exception:                                        # noqa: BLE001
        lib = None
    return (lib, "the participant library every participant imports") if lib else (None, "")


# A ROW OF THE DUMP IS THE FIELD'S VALUE AT ITS NODE, ONE SENTENCE FOR EVERY ELEMENT AND CODE (development round 22):
# every check that reads field_level<k>.csv reads each row as the field's value at the row's node, between the nodes
# by the shape functions of its declared cells. An element whose degrees of freedom are not all values at points
# writes, as its coefficient vector, numbers that are no such value, and the cells cannot show it (vv_standards.
# element_degrees: "unseen"). Measured: all four runs of one scikit-fem Morley type that wrote a dump (397B, seeds 2 to
# 5) wrote the coefficient vector (the vertex values and the edges' normal derivatives) at basis.doflocs, and the
# checks read the normal derivatives as the field's values at the edge midpoints. Said in the hand-in list's item that
# names the dump (consolidated._hand_in_list) and in the mend of a dump that is the first suspect.
DUMP_ROW_VALUES = ("Each row of field_level<k>.csv holds the field's value at its node, also where your element's "
                   "degrees of freedom are not values at points (derivatives, moments): there the value is the field "
                   "evaluated at the node, not an entry of the coefficient vector.")


def _own_cell_read(*roots) -> str:
    """How a delivered file reads a side's field at a point, ONE TEXT FOR EVERY FINDING, STEP AND REPLY THAT ASKS FOR IT
    (couple_levels' next step, the audit's ladder and findings, the hand-in check's remedy; development round 4: two
    recipes, one with no call forms, met as TypeError and ValueError): the side's own
    field there, by the shape functions of its own cell that holds the point, from its dump and its declared cells. A
    noun phrase; _own_cell_script(*roots) is the sentence with the script. `roots`: the result's folders, where the
    library copy is looked for (library_folder)."""
    lib, what = _library_path(*roots)
    where = f"openpaso_interface.py in {lib}, {what}" if lib else "the participant library every participant imports"
    return ("the side's own field at the point, read by the shape functions of the side's own cell that holds it: "
            "OwnElements(nodes, cells, degree).evaluate(values, point) of openpaso_interface (" + where + ") on its "
            "field_level<k>.csv and cells_level<k>.json, or the code's own point evaluation (deal.II: "
            "VectorTools::point_value)")


def _own_cell_script(*roots) -> str:
    """The script of _own_cell_read, one sentence, its call forms and its return said (measured on a served per-level
    dump; development round 4: C6 s5 met the call as TypeError and ValueError four times, C8 s3 three times, C2 s4
    filled NaN under a bare except, passing every point at once and reading the returned pair as an array), with the
    library's folder as an absolute path (library_folder)."""
    lib, _what = _library_path(*roots)
    path = lib or "<the folder of openpaso_interface.py, beside the side's participant>"
    return ("In a script (measured on a served per-level dump): import sys, json, numpy; sys.path.insert(0, "
            f"'{path}') (an absolute path: it imports in the side's folder and in the work root alike); from "
            "openpaso_interface import OwnElements; a = numpy.loadtxt('<side folder>/field_level<k>.csv', "
            "delimiter=',', skiprows=1); c = json.load(open('<side folder>/cells_level<k>.json')); "
            "E = OwnElements(a[:, :d].tolist(), c['cells'], c['degree']) with d = 2 (3 in 3-D); "
            "E.evaluate(a[:, d:].tolist(), p) takes ONE point p = [x, y] ([x, y, z] in 3-D) and returns the pair "
            "([the value of each field column at p], [the gradient (d/dx, d/dy[, d/dz]) of each field column at p]), "
            "so v = [E.evaluate(a[:, d:].tolist(), p)[0] for p in P] holds every field column at every point of P, "
            "in the dump's column order; a point that no cell holds raises ValueError naming the point.")


def _own_interface_read(*roots) -> str:
    """How a side's own trace and own-element outward conormal flux are read at the task's interface points from a
    level's dump on disk, ONE TEXT for the interface point-set finding and the side's hand-in list (consolidated.
    _iface_file: its interface item and the deliverables step): by the shape functions of the side's own cell that
    holds the point (OwnElements, the evaluation of _own_cell_read), the trace the value there and the flux the side's
    own outward conormal flux of the gradient the same call returns. Development round 6: three coupled runs of one
    type coupled with no interface points stated, so the served writer wrote each side's interface files at its nodes;
    two read each level's dump and cells so at the task's points and were verified, the third, told only "state
    interface_points and run the levels again", copied the node files, re-ran and lost a right result. The library
    looked for in `roots`, as _own_cell_read."""
    lib, what = _library_path(*roots)
    where = f"openpaso_interface.py in {lib}, {what}" if lib else "the participant library every participant imports"
    return ("by the side's own elements: OwnElements(nodes, cells, degree).evaluate(values, point) of "
            "openpaso_interface (" + where + ") on that level's field_level<k>.csv and cells_level<k>.json returns, at "
            "the point, the pair ([the value of each field column], [the gradient of each]); each u is the value and "
            "each q the side's own outward conormal flux of that gradient, with the coefficient its config.json states "
            "and its outward unit normal")


_EDGE_AND_GAP = ("A point that no cell of the side holds (OwnElements names it) is never filled. On the side's outer "
                 "edge it can be the printing: a dump whose coordinates carry fewer digits than the point leaves it "
                 "outside (measured: an edge at x = 1/3 printed with 12 significant digits leaves the edge point "
                 "3.3e-13 outside, and every cell refuses it; printed with 17 it is found), so write the dump with "
                 "17 significant digits or read that point in the code's own mesh. Anywhere else it lies outside the "
                 "side's region (keep only that side's own points) or in a part of the region the side's mesh "
                 "misses (fix the mesh and couple the levels again): a value its own cells do not give is not the "
                 "field.")


def interface_point_set_findings(work: Path, side: str | None = None) -> list[dict]:
    """The interface files of one side must sample the SAME points at every
    level. The task's interface probes are one fixed set; a level reported at
    its own mesh nodes is comparable neither with the other levels nor with
    the prescribed points. Measured on a coupled run that had converged three
    real levels: levels 1 and 2 held 44 rows on the prescribed band, level 3
    held 31 rows at its mesh nodes over the whole interface, written by hand
    at the wall -- and the hand-in was refused for it while no check here had
    said a word (the row check fires only on growth, the ends check missed
    by half a spacing). Reads only the agent's own files.
    TWO ROUTES WRITE THEM, both from the side's own field (_own_interface_read): the served writer at the points
    config.json "interface_points" states, the levels run again; or each level's dump on disk read at those points by
    the side's own elements, where its coupling converged (development round 6: the finding named the first route
    alone, and of three runs whose couplings had written node files, the two that read their dumps at the task's points
    were verified while the one that followed the finding lost its result to the re-run).
    `side`: the name of the side whose folder `work` is (couple_levels reads each side's folder so): an interface file
    there whose name carries no side is that side's."""
    import numpy as np
    by_side: dict = {}
    own = side
    for q in _interface_files(work, sided=own is None):
        k, side = _level_of(q), _side_of(q) or (own or "")
        if k is None or not side:
            continue
        got = _read_iface(q, None) if False else _read_iface_by_header(q)
        if got is None:
            continue
        from core.catalogue_inputs import _digits as _dg_if
        _g0 = np.asarray(got[0], float).reshape(len(got[0]), -1) if len(got[0]) else np.zeros((0, 2))
        _dec = _identity_decimals(_ctol(_dg_if(Path(q)), float(np.ptp(_g0, axis=0).max()) if len(_g0) else 1.0, _g0))
        pts = {tuple(round(float(c), _dec) for c in p) for p in got[0]}
        if pts:
            by_side.setdefault(side.upper(), {})[k] = pts
    out: list[dict] = []
    for side, levels in sorted(by_side.items()):
        if len(levels) < 2:
            continue
        ks = sorted(levels)
        ref = levels[ks[0]]
        odd = [k for k in ks[1:] if levels[k] != ref]
        if not odd:
            continue
        # THE COORDINATE ALONG THE INTERFACE, the one the side's points spread over (development round 4: the last one
        # was read, so a horizontal interface was said "on [0.625, 0.625]", its height, in C3 s1)
        _all = np.array([p for k in ks for p in levels[k]], float)
        _ax = int(np.argmax(np.ptp(_all, axis=0))) if len(_all) else 0
        _nm = "xyz"[_ax] if _ax < 3 else f"coordinate {_ax + 1}"

        def _span(pts, ax=_ax, nm=_nm):
            cs = sorted({p[ax] for p in pts})
            return f"{len(pts)} points with {nm} on [{cs[0]:.3g}, {cs[-1]:.3g}]"
        out.append({"sequence": f"interface point set side {side}", "priority": 20,
                    "values": [float(len(levels[k])) for k in ks], "finding": (
            f"YOUR INTERFACE FILES SAMPLE DIFFERENT POINTS AT DIFFERENT LEVELS on side "
            f"{side}: level {ks[0]} holds {_span(ref)}; "
            + "; ".join(f"level {k} holds {_span(levels[k])}" for k in odd)
            + ". The interface probes a task prescribes are ONE fixed set, the same at "
            f"every level; a level reported at its own mesh nodes is comparable neither "
            f"with the other levels nor with the prescribed points. Two routes write them, each from the side's own "
            f"field: state the task's interface points in each side's config.json \"interface_points\" (the list of "
            f"them, or the name of the CSV file that holds them) and run the levels again (couple_levels), and the "
            f"served writer writes each level's interface_level<k>.csv at those points, each u the side's own trace "
            f"and each q its own-element outward conormal flux there; or, where each level's coupling converged and "
            f"its dump is on disk, read each level's own trace and flux at those points "
            + _own_interface_read(work)
            + ". Never type values in or copy them from other points.")})
    return out


def supplied_problem_findings(work: Path) -> list[dict]:
    """A PROBLEM FILE THAT IS NOT THE ONE SUPPLIED AT THE SESSION'S START ANY MORE, the audit's first finding (it ranks
    before every other): while it differs no check judges its side's field against its problem, so whatever else the
    audit finds, this is mended first, by one write. The files are those the checks compare with the record
    (core.catalogue_inputs.changed_supplied_files), over the folders that are a side's home here (_side_homes), the
    folders the session prepared a side in, and the result's own folder; the sentence is the one every check's reply
    leads with (supplied_changed_says), with the file as it was supplied. A session that recorded no problem, and one
    whose problem files state the supplied problem, say nothing."""
    from core import catalogue_inputs as _CI
    from core import problem_record as _PR
    work = Path(work)
    homes = list(_side_homes(work))
    try:
        _wd, _rec = _PR.session_of(work)
        homes += [Path(p.folder) for p in _PR.prepared_sides(str(_wd) if _wd is not None else None, work).values()]
    except Exception:                                        # noqa: BLE001
        pass
    homes.append(work)
    return [{"sequence": f"supplied problem {sup.name}", "priority": 1, "values": [],
             "finding": _CI.supplied_changed_says(path, sup)}
            for path, sup in _CI.changed_supplied_files(list(dict.fromkeys(homes)), work)]


def unconverged_level_findings(work: Path) -> list[dict]:
    """A LEVEL WHOSE FILES A COUPLING WROTE WITHOUT CONVERGING, named before any statistic across the levels is judged:
    for each side folder, the files of each level its checks read (its dump, cells and interface file) whose writer
    the coupling driver records (core.catalogue_inputs.unconverged_levels, from core.coupling_driver.COUPLING_LEVELS:
    a file that still holds the recorded run's bytes) and whose run did not converge. The checks across the levels do
    not judge such a side (catalogue_inputs.unconverged_why), so the finding says what was measured and what makes
    the level a coupled result. Development round 6: a re-coupling of one level that stopped after one iteration rewrote
    one side's files of that level beside a converged ladder's files of the other levels; the audit read them as one
    ladder, and its only finding, a failed reported flux, was said as a flux that does not follow from its own field."""
    from core import catalogue_inputs as _CI
    out: list[dict] = []
    for d in _side_dirs(work):
        lf = level_folders(d)
        levels = sorted(lf) if lf else sorted(k for k in (_level_of(q) for q in Path(d).glob("field_level*.csv"))
                                              if k is not None)
        said, others = _CI.unconverged_levels(d, levels)
        if not said:
            continue
        name = Path(d).name
        out.append({"sequence": f"level files side {name}", "priority": 20, "values": [], "finding": (
            f"SIDE {name}'S FILES OF A LEVEL WERE WRITTEN BY A COUPLING THAT DID NOT CONVERGE: in {name}, {said}"
            + (f"; {others}" if others else "") + ". A level's files are its coupled result where the coupling that "
            "wrote them converged; beside the other levels' files they are not one ladder, and no check across the "
            "levels judges this side's. Couple that level again (couple_levels with it) until it converges, so that "
            "every file of the level is that coupling's.")})
    return out


def unlaunched_participants_findings(work: Path) -> list[dict]:
    """Participants built, coupling never run — stated at DELIVERY, not only
    at give-up.

    Measured: two sessions wrote exports-contract participant scripts (4 and
    6 of them), never drove the coupling iteration, and DELIVERED — so the
    give-up gate, which already states exactly this, never saw them. The
    statement is structural and belongs on every path that reads the
    workdir: scripts implementing the exchange exist, no partitioned
    iteration history exists anywhere, therefore the one step that turns
    this work into coupling evidence was never taken.
    """
    if _history_files(work):
        return []
    # A HISTORY IS ASKED ONLY WHERE THE DECLARATIONS STATE A COUPLING (declared_sides; the third review's T1)
    if not declared_sides(work)["coupled"]:
        return []
    pscripts = []
    for q in sorted(q for q in work.rglob("*.py") if not _is_backup(q)):
        try:
            c = q.read_text(errors="replace")
        except OSError:
            continue
        if "exports.json" in c and ("imports.json" in c
                                    or "InterfaceData" in c):
            pscripts.append(q.name)
    if len(pscripts) < 2:
        return []
    if not _interface_files(work) and not any(
            work.rglob("exports.json")):
        return []            # no sign this workdir is a coupling at all
    # WHAT IS MEASURED IS THE MISSING HISTORY, NOT A COUPLING THAT NEVER RAN.
    # couple() writes a history file only when it is given history_path; a
    # coupling that converged without one leaves none, and this finding then
    # told a run whose coupling had just converged that it "was never run".
    return [{"sequence": "no coupling history on disk", "values": [], "finding": (
        f"{len(pscripts)} script(s) implement the imports/exports participant "
        f"exchange ({', '.join(pscripts[:4])}) and no per-level residual "
        f"history exists anywhere in this directory, so nothing on disk shows "
        f"the coupling iteration over them ran. couple() writes that file only "
        f"when it is given history_path: couple each level with the history "
        f"file name your task gives (couple_levels takes it as history_pattern), "
        f"or, if the coupling has not run yet, run it now.")}]



# THE NDOF-BASED LADDER CHECK IS RETIRED (exact_ladder_findings, with _halving_pair and _odd_grids; the main session,
# 12 Nov 2026): it inferred 2-D tensor grids from a side's NDOF lines ((a+1)(b+1) nodes halving into (2a+1)(2b+1)),
# which are not declared. The declared cells decide the ladder (ndof_ladder_findings): its measured case, a level off
# the ladder beside two exact halvings, is named there from the cells each level declares.


def ndof_ladder_findings(work: Path) -> list[dict]:
    """The mesh ladder the result's own files DECLARE, stated before delivery.

    Measured three times in one development stretch: converged couplings
    (proven to have run at every level) read as malformed because the levels
    were solved on a SELF-CHOSEN mesh ladder rather than the one the task
    prescribes. No task parsing: this states what the files declare and what
    halving implies, and leaves the comparison to the reader who holds the
    task sheet.

    THE GROWTH A HALVING IMPLIES COMES FROM THE DECLARED CELLS, NOT FROM A DOF RATIO (batch 10, 12 Nov 2026, the main
    session's option a). Halving h in each of the d directions of the problem splits every cell into 2^d cells, so a
    level that halves the level before declares exactly 2^d times its cells. Each level's cells are declared
    (cells_level<k>.json beside field_level<k>.csv, read by core.declared_cells through catalogue_inputs.read_sides)
    and their count is exact, so a step is judged with no band: any other count is not a halving. d is the declared
    problem's dimension (catalogue_inputs.declared_dimension; the cells' own where a side declares no domain): a
    one-layer slab of a 2-D problem halves by 4. Until then the step was judged by the ratio of the run logs' NDOF
    lines against the band 2^(d -+ 1/2), on the premise that boundary nodes move the growth exponent of a coarse level
    by less than one half; on a coarse 3-D Q1 ladder they move it by more: measured, correctly halved results on 36,
    288, 2304 hexahedra log NDOF 240 -> 1323 -> 8619 (5.51x and 6.51x) and were told their ladder was not halved.

    A SIDE IS JUDGED WHERE ITS LADDER HALVES: at least one of its steps multiplies its cell count by exactly 2^d (its
    levels are refinements by halving, and a step that does not halve is the defect named). A ladder none of whose
    steps halves -- independently generated unstructured meshes, measured: 509, 1915, 7584 triangles of a disk
    (3.76x, 3.96x) -- is not judged by this rule; the convergence check reads each level's measured mesh size,
    whatever the ratio. A level that
    declares no cells is not judged, nor a side whose problem is not determined (its config.json and its problem file
    differ: its dimension is then not determined, and neither statement is preferred).
    """
    from core import catalogue_inputs as _CI
    parts = _side_dirs(work)
    dirs = [d for d in parts if any(d.glob("field_level*.csv"))]
    if not parts and any(work.glob("field_level*.csv")):
        dirs = [work]                        # a single-code result: its own folder is its one side (n = 1)
    if not dirs:
        return []
    try:
        sides = _CI.read_sides(work, dirs)
    except Exception:                                        # noqa: BLE001
        return []

    def _label(s) -> str:
        """The side's name in the findings: its folder's (side_B -> B); '' for a result whose folder is its side."""
        if Path(s.dir).resolve() == Path(work).resolve():
            return ""
        nm = str(s.name)
        return nm[5:] if nm.lower().startswith("side_") and len(nm) > 5 else nm

    def _who(side: str) -> str:
        return f"side {side}" if side else "the run"

    def _halves(lv: dict, a: int, b: int, d: int) -> bool:
        return lv[b] == lv[a] * 2 ** (d * (b - a))          # b - a halvings, exactly 2^d each (whole numbers)

    cells: dict[str, dict[int, int]] = {}      # side -> {level: the number of cells its files declare}
    dims: dict[str, int] = {}
    folders: dict[str, Path] = {}
    for s in sides:
        lv = {int(k): len(c[0]) for k, c in s.cells.items() if c and c[0]}
        if len(lv) < 2 or s.problem_why:
            continue                     # (a problem that is not determined has no determined dimension: not judged)
        d = _CI.declared_dimension(s)
        if d is None:                        # no declared domain: the cells' own dimension
            d = 3 if "z" in s.dumps[min(lv)][0] else 2
        lab = _label(s)
        cells[lab], dims[lab], folders[lab] = lv, int(d), Path(s.dir).resolve()
    factors: dict[str, list] = {}
    bad: list = []                     # (side, a, b, cells_a, cells_b, factor)
    for side, lv in sorted(cells.items()):
        steps = list(zip(sorted(lv), sorted(lv)[1:]))
        if not any(_halves(lv, a, b, dims[side]) for a, b in steps):
            continue                       # no step halves: these levels are no ladder of halvings (not judged)
        factors[side] = [lv[b] / lv[a] for a, b in steps]
        bad += [(side, a, b, lv[a], lv[b], lv[b] / lv[a]) for a, b in steps if not _halves(lv, a, b, dims[side])]
    if not factors:
        return []

    # THE NDOF LINES AGAINST THE DECLARED CELLS. A run log's NDOF line is the solver's own count for that level:
    # across a step whose declared cells halve, the same element has more unknowns on the finer mesh, so a side whose
    # NDOF lines do not grow across such a step has lines that do not count its levels. Measured: a side whose run
    # logs carried a placeholder NDOF line was told "YOUR OWN LOGS IMPLY A MESH LADDER THAT WAS NOT HALVED" and
    # "double every cell count" while its mesh halved -- a right ladder, and a remedy that would have broken it had it
    # been obeyed. The mesh is judged by its cells alone, and the lines are named as what they are.
    # ONE FILE PER NAME, THE SHALLOWEST. Measured: a run left three working copies of one level's console in side_B/
    # beside the real per-level logs at the top, and a reading that took every copy summed them into its level.
    _by_name: dict[str, tuple[int, Path]] = {}
    for q in _level_logs(work):
        try:
            _dq = len(q.relative_to(work).parts)
        except ValueError:
            _dq = 99
        if q.name not in _by_name or _dq < _by_name[q.name][0]:
            _by_name[q.name] = (_dq, q)
    labels = [_label(s) for s in sides]
    ndof: dict[str, dict[int, int]] = {}       # side -> {level: NDOF}, the shallowest log's line
    for _dq, q in sorted(_by_name.values(), key=lambda t: (t[0], str(t[1]))):
        # the side a log is about: the side its tag names (side_<s> or <s>), the one side of a single-code result,
        # else the side whose folder it lies in
        tag = _side_of(q).lower()
        side = (next((lb for lb in labels if lb.lower() == tag), None) if tag else None)
        if side is None and len(labels) == 1:
            side = labels[0]
        if side is None and not tag:
            side = next((lb for lb, f in folders.items() if f == q.parent.resolve()), None)
        k = _level_of(q)
        if side not in factors or k is None or k in ndof.get(side, {}):
            continue
        try:
            txt = q.read_text(errors="replace")
        except OSError:
            continue
        nm = None
        for mm in _DOF_LINE.finditer(txt):
            nm = int(mm.group(1))
        if nm:
            ndof.setdefault(side, {})[k] = nm
    _log_findings = []
    for side, got in sorted(ndof.items()):
        lv, d = cells[side], dims[side]
        for a, b in zip(sorted(lv), sorted(lv)[1:]):
            if a in got and b in got and _halves(lv, a, b, d) and got[b] <= got[a]:
                _log_findings.append({"sequence": "ndof ladder", "values": [got[b] / got[a]],
                                      "per_side": {side: [got[b] / got[a]]}, "finding": (
                    f"THE NDOF LINES IN {('side ' + side) if side else 'THE RUN'}'S LOGS DO NOT COUNT ITS OWN MESH: "
                    f"its logs say NDOF "
                    f"{got[a]} -> {got[b]} from level {a} to {b}, while the cells its files declare grow {lv[a]} -> "
                    f"{lv[b]} (a halving, exactly {2 ** (d * (b - a))}x), on which the same element has more "
                    f"unknowns. A run log's NDOF line is the solver's own count for that level, printed by that run; "
                    f"fix the line, not the mesh.")})
    if not bad:
        return _log_findings
    # NAME THE SIDE, THE LEVEL AND THE FIX. Measured on the honest build: a run
    # with three coupled levels, coupling proven, interface satisfied and both
    # codes proven read this finding twice (2.15x from level 2 to 3), and
    # still handed in -- the text told it to "re-check every level", not
    # which level was wrong or that one couple call on a doubled mesh would
    # have mended it.

    # THE LEVEL THAT DOES NOT FIT, NOT THE STEP INTO IT. Measured: a side whose level 1 was FINER
    # than its level 2 (levels coupled by separate calls) was told "level 2 is NOT the halving of
    # level 1" and to re-run level 2 with level 1's h halved -- which would have moved the right
    # level. Where leaving one level out makes the rest of a side's ladder halve (the step across
    # the gap judged as two halvings), that level is the one named and re-run.
    def _outlier(side: str):
        lv, d = cells[side], dims[side]
        ks = sorted(lv)
        if len(ks) < 3:
            return None
        hits = []
        for drop in ks:
            rest = [k for k in ks if k != drop]
            if all(_halves(lv, a, b, d) for a, b in zip(rest, rest[1:])):
                hits.append(drop)
        return hits[0] if len(hits) == 1 else None

    outliers = {sd: _outlier(sd) for sd in {sd for sd, *_r in bad}}
    _named = []
    for sd in dict.fromkeys(t[0] for t in bad):
        ks = sorted(cells[sd])
        if outliers.get(sd) is not None:
            _named.append(f"{_who(sd)}: level {outliers[sd]} is the level that does not fit -- leave it out "
                          f"and the rest halve (cells "
                          + ", ".join(str(cells[sd][k]) for k in ks)
                          + f" at levels {', '.join(str(k) for k in ks)}; a halving gives exactly "
                            f"{2 ** dims[sd]}x a step)")
        else:
            _named += [f"{_who(sd)}: level {b} is NOT the halving of level {a} (cells {na} -> {nb}, {f:.2f}x; "
                       f"a halving gives exactly {2 ** (dims[sd] * (b - a))}x)"
                       for s2, a, b, na, nb, f in bad if s2 == sd]
    named = "; ".join(_named)
    sd0, a0, b0, _na, _nb, _f = bad[0]
    _whose = "that side's" if sd0 else "its"
    _out0 = outliers.get(sd0)
    if _out0 is not None:
        _nb0 = [k for k in sorted(cells[sd0]) if k != _out0]
        _near = min(_nb0, key=lambda k: abs(k - _out0))
        _how = (f"half the cell counts of level {_near}" if _out0 < _near else
                f"double the cell counts of level {_near}")
        fix = (f"Re-run level {_out0} alone -- one couple call -- with {_who(sd0)}'s mesh at {_how} "
               f"(in {_whose} config.json), and rewrite level {_out0}'s files from that run.")
    else:
        fix = (f"Re-run level {b0} alone -- one couple call -- with {_who(sd0)}'s "
               f"mesh halving its level-{a0} h (double every cell count in "
               f"{_whose} config.json), and rewrite level {b0}'s files from that run.")
    growth = "; ".join(
        (f"{_who(sd)} " if sd else "") + ", ".join(f"{f:.2f}x" for f in fs)
        for sd, fs in sorted(factors.items()))
    flat = [f for _sd, fs in sorted(factors.items()) for f in fs]
    _dd = dims[sd0]
    return [{"sequence": "ndof ladder", "values": flat, "per_side": factors,
             "finding": (
        "THE CELLS YOUR FILES DECLARE SHOW A MESH LADDER THAT WAS NOT HALVED: the cell count per level "
        "grows by " + growth
        + f", while halving h in each of the {_dd} directions splits every cell into {2 ** _dd}, exactly "
        f"{2 ** _dd}x a step. {named}. {fix} A result set on a different ladder cannot be "
        "compared level-to-level however well it converged -- measured on "
        "runs whose coupling evidence was sound at every level and which "
        "were unusable for exactly this.")}] + _log_findings


def _session_sides(work: Path) -> list:
    """The sides the session's supplied problem files name (core.problem_record: the record made at the session's
    start, else the problem_<s>.json files in the result's own folder), upper case; [] where none is named."""
    try:
        from core import problem_record as _PR
        _wd, rec = _PR.session_of(work)
        if rec:
            return sorted({str(s.side).upper() for s in rec.values()})
    except Exception:                                          # noqa: BLE001
        pass
    try:
        return sorted({m.group("side").upper() for q in Path(work).glob("problem_*.json")
                       for m in [re.match(r"^problem_(?P<side>[A-Za-z0-9]+)\.json$", q.name)] if m})
    except OSError:
        return []


# THE FAMILIES OF A HAND-IN, by the words the preparation's hand-in list names their weights with: config.json
# "solution_weights" of the files of point values, "interface_weights" of a coupled side's files of interface values
# (a family <word>_level<k>_<side>.csv is read with the weights under "<word>_weights", file_points_weights):
# (word, role by _csv_role, what its files hold, owed only where sides couple)
_HAND_IN_FAMILIES = (("solution", "field", "point values", False), ("interface", "interface", "interface values", True))


def _value_columns(q: Path) -> str:
    """The columns of the per-level CSV `q` as its header names them, where it holds values at points: coordinates x and
    y and a column beside the coordinates; '' else."""
    try:
        with open(q, errors="replace") as fh:
            cols = [c.strip().strip('"') for c in fh.readline().split(",")]
    except OSError:
        return ""
    low = [c.lower() for c in cols]
    return ", ".join(cols) if {"x", "y"} <= set(low) and any(c and c not in ("x", "y", "z") for c in low) else ""


def completeness_findings(work: Path, only_levels: set | None = None,
                          skip_participant_dirs: bool = False, whole: bool = False) -> list[dict]:
    """Members of the per-level x per-side deliverable set that are absent.

    `only_levels` narrows the expected set to the levels named, so the same
    body can be asked "what is missing for the level just finished?" while the
    ladder is still running. Left None nothing changes.

    `whole`: also the families of the hand-in (_HAND_IN_FAMILIES) none of whose members is on disk, for every declared
    side (one rule for any number of sides), once the hand-in is at hand (a deliverable of a declared side, or the
    summary, is on disk). The hand-in audit asks for them where no ladder reads the result, where the ladder reads it
    done, and once the hand-in is being made, whatever the ladder's step (_hand_in_made; audit): until then an open ladder
    names them in its own order (further levels before any deliverable), and a level's own gate names what its level owes.

    Inferred from the agent's OWN files, no task parsing: the levels are
    every k seen in any *_level<k>* deliverable, the sides are every _A/_B
    suffix seen in any of them, and each family that uses sides is expected
    to have every (level, side) member once any of its members exists.
    MEASURED, the case this exists for: a run with coupling evidence at
    every level ended with 17 minutes of budget unused and two solution
    files never attempted -- nothing at delivery time enumerated the required
    set against the disk, and the auto-audit named quality defects but not
    absent files. A missing member makes the file set unusable (a missing
    subdomain file, a wrong level count), and it counts for nothing, the
    same as no result set at all.
    """
    import re as _re
    seen: dict[str, set] = {}
    levels: set[int] = set()
    sides: set[str] = set()
    # THE SIDE OF A SESSION IS THE SIDE OF EVERY FILE (G2, development round 2, 17 Nov 2026): where the session's
    # supplied problem files name its sides (problem_<s>.json), a family of per-level files that is one side's -- a
    # run log (the run-log contract is per side), or a family of point values or interface values whose names carry a
    # side token -- is expected for every side the session names, and a run log named without its side is not one of
    # them. One rule for one side and several. Measured until then: run logs named without the side token were complete
    # on their own, and no audit named them, though the session named side A. (A family of point values whose names
    # carry no side token at all is left as before: a working file and a hand-in are not told apart by their names.)
    # A FILE OF THE SIDE'S KIND NAMED WITH NO SIDE IS NO SIDE'S (F-G2b, development round 4, 20 Nov 2026): where a
    # family of point values or interface values names a side the session names (solution_level<k>_A.csv), the files of
    # the same kind word that name no side (solution_level<k>.csv) are named as files no side owns. G2's exclusion
    # above stays for a kind no sided family shares: there a working file and a hand-in are still not told apart by
    # their names; beside a sided family of the same kind they are, since a result carries each side's family once,
    # under its side. Measured until then: one run handed in a right result under both names (it had copied its sided
    # files over the unsided ones), and every audit of the two agreeing families was clean.
    sess_sides = _session_sides(work)
    per_side: set = set()
    unsided: dict = {}                  # family -> the names of its members that carry no side
    sided_here: set = set()             # the families with a member named with a side the session names
    # THE SIDES OF A COUPLED RESULT AND THE SIDE OF EACH FILE, BY THE ONE OWNERSHIP RULE (the math referee, ce692609:
    # without the session's problem files this finding took its sides from the tags it saw, so a family under a tag
    # that names no side, "right", completed itself and the finding was silent): the sides are the declared ones the
    # result holds (the session's, else those its side folders claim), a file of point values or interface values is
    # the side's that owns it
    # (_home_of: the side its tag names, else the side folder that holds it), counted under that side, and a tagged one
    # that no side owns is a file no side owns. One side's result keeps the session's naming rule above (G2).
    # Measured on the recorded coupled runs of rounds 3 to 5 (91 final work folders): the ladder's counts and these
    # findings are unchanged where every handed-in file carries its side's tag in the result's folder.
    from core.catalogue_inputs import tag_names as _tag_names          # noqa: PLC0415 (the one rule for a tag's case)
    _decl = declared_sides(work)
    _cpl = bool(_decl.get("coupled")) and int(_decl.get("n") or 0) > 1
    _side_at: dict = {}                 # side folder -> the declared side it claims
    # the sides: the session's problem files', else those of the result's side folders (_side_dirs, the folders the
    # ownership rule reads), each the declared side it claims
    _dsides: list = list(sess_sides) if _cpl else []
    if _cpl and not _dsides:
        for _d in _side_dirs(work):
            _x = next((x for x in _decl.get("sides") or [] if _claims_side(_d, x, work)), None)
            if _x is not None and _x not in _dsides:
                _dsides.append(str(_x))
    _cpl = _cpl and bool(_dsides)

    def _owner(q):
        """The declared side the file is: of the side folder its tag names or that holds it (_home_of), else the side
        whose name its tag is (a result whose sides keep no folder of their own)."""
        home = _home_of(q, work)
        if home is not None:
            if home not in _side_at:
                _side_at[home] = next((x for x in _dsides if _claims_side(home, x, work)), None)
            if _side_at[home] is not None:
                return _side_at[home]
        return next((x for x in _dsides if _tag_names(_side_of(q), x)), None)

    def _as_declared(tag: str) -> str:
        """The declared side a file's tag names, whatever its letters' case (catalogue_inputs.tag_names, the one rule
        for any number of sides), else the tag as written. Until then a tag was compared as written where one side is
        declared and for every run log: one code's solution_level<k>_a.csv drew "absent: solution_level<k>_A.csv"."""
        return next((str(x) for x in (sess_sides or _dsides) if _tag_names(tag, x)), tag)
    stray: set = set()                  # tagged files of point values or interface values no side owns
    # WHILE THE LADDER RUNS, A FILE IN A PARTICIPANT'S OWN FOLDER IS A WORKING FILE. Measured: a
    # copy named run_level1_A.log inside side_A/ made two later levels' replies lead with "THE
    # DELIVERABLE SET IS INCOMPLETE" before any deliverable had been written.
    def _in_participant_dir(q: Path) -> bool:
        d = q.parent
        if d == work:
            return False
        return ((d / "exports.json").is_file() or (d / "imports.json").is_file()
                or any(d.glob("participant*.py")))

    # AND A LOG THERE THAT NAMES NO SIDE IS ONE AT HAND-IN TOO, ONE RULE FOR THE LADDER AND THE HAND-IN (development round
    # 22): no run-log family the hand-in must complete. Measured, C1 397B s5 (entry 334): the agent's captures of its
    # reruns, side_A/rerun_level<k>.log, carry the NDOF line, and the hand-in was told that rerun_level<k>_A.log and
    # rerun_level<k>_B.log are absent beside complete run_level<k>_A.log and run_level<k>_B.log
    def _working_log(q: Path, s: str) -> bool:
        return not s and _in_participant_dir(q)
    # A RUN LOG IS THE FILE THE RUN-LOG CONTRACT NAMES (G2', development round 3, 18 Nov 2026): a family of per-level
    # .log files is a side's run log where its members carry the contract's line `NDOF = <n>` (_DOF_LINE, the line
    # contract_findings reads) and it is no capture openPASO's own tools write (couple_levels keeps each side's console
    # as participant_output_level<k>.log, which its reply calls no deliverable); any other per-level .log is a working
    # file, and nothing is expected of it. Measured until then: G2 made every per-level .log family a side's run log,
    # so FEBio's own per-deck logfiles (<deck>_level<k>.log, no NDOF line in any of the seven FEBio runs that got the
    # demand) and couple_levels' captures (which carry the participant's NDOF line) were asked for with the session's
    # side as missing members, and two right results were lost after the agents renamed or deleted their run logs.
    _considered = [(q, kind, k, s) for q, kind, k, s in _level_files(work, "log")
                   if not (skip_participant_dirs and _in_participant_dir(q)) and not _working_log(q, s)]

    run_log_kinds = _run_log_kinds(_considered)
    dump_levels: set[int] = set()
    value_files: list = []              # (path, kind word, side token, role) of the per-level files of values
    for ext in ("csv", "log"):
        for q, kind, k, s in _level_files(work, ext):
            if ext == "csv" and _csv_role(q, kind) == "raw":
                dump_levels.add(k)
                continue
            if ext == "csv" and _csv_role(q, kind) == "weights":
                continue                  # a per-level weights file: no member of the hand-in
            if skip_participant_dirs and _in_participant_dir(q):
                continue
            if ext == "log" and (kind not in run_log_kinds or _working_log(q, s)):
                continue
            fam = f"{kind}.{ext}"
            levels.add(k)
            if s:
                sides.add(s)
            if ext == "csv" and _csv_role(q, kind) in ("field", "interface"):
                value_files.append((q, kind, s, _csv_role(q, kind)))
            key = _as_declared(s) or None
            # A MEMBER OF THE HAND-IN CARRIES ITS SIDE'S TAG, ONE RULE FOR ANY NUMBER OF SIDES: the hand-in's files are
            # <kind>_level<k>_<side>.csv, so a file of point values without its side's tag is not one of them, whose
            # ever it is. A coupled side's file is its member where the side that owns it (_owner, the one ownership
            # rule) is the side its tag names; a file its side owns by the folder alone -- untagged there, or under a
            # tag that names no side -- is the side's file for the checks that read it and no member: the family's
            # members of the declared sides are then absent, and the finding says what is on disk under another name,
            # as it does for one side. Until then an untagged file of point values in a coupled side's folder was its
            # member, while one code's untagged files in its folder were named absent (measured on both layouts).
            # (A side folder's untagged interface_level<k>.csv is the side's own dump, never a member.)
            if _cpl and ext == "csv" and _csv_role(q, kind) in ("field", "interface") and s:
                own = _owner(q)
                if own is not None and _tag_names(s, own):
                    key = own
                    sided_here.add(fam)
                elif own is None:
                    # its family is one side's (a tag), and no side's member: the declared sides' members of it are
                    # expected, and it is named as no side's
                    seen.setdefault(fam, set())
                    per_side.add(fam)
                    stray.add(q.name)
                    continue
            seen.setdefault(fam, set()).add((k, key))
            if ext == "log" or (key and _csv_role(q, kind) in ("field", "interface")):
                per_side.add(fam)
            if ext == "csv" and _csv_role(q, kind) in ("field", "interface") and not (_cpl and key):
                if not s:
                    # A FILE IN A SIDE'S FOLDER IS THAT SIDE'S (_claims_side, the rule the run-log contract reads): a
                    # coupled side's own dump side_<s>/interface_level<k>.csv names no side and is the side's file, which
                    # the checks read. Measured until then: every correct coupled result laid out as the task asks drew
                    # "files no side owns" for its sides' own dumps (32 of 32, with the session's problem files beside)
                    try:
                        _rel = q.relative_to(work)
                    except ValueError:
                        _rel = None
                    if _rel is None or not any(_claims_side(work.joinpath(*_rel.parts[:i]), x, work)
                                               for x in (sess_sides or _dsides) for i in range(1, len(_rel.parts))):
                        unsided.setdefault(fam, []).append(q.name)
                elif any(_tag_names(s, x) for x in sess_sides):
                    sided_here.add(fam)
    # A FAMILY OF THE HAND-IN NO MEMBER OF WHICH IS ON DISK, NAMED FOR EVERY DECLARED SIDE (one rule for any number of
    # sides): until then a family was expected only where one of its members was on disk. Measured: a one-code result
    # that solved right wrote its values at the task's points as run_level<k>_A.csv beside its run logs
    # run_level<k>_A.log, and no solution_level<k>_A.csv; five audits read clean, named nothing of the family, and left
    # no step open. The levels are those the deliverables establish, else the dumps'. No member of a declared side: the
    # members under no side's name (an untagged file) or under another tag are not the side's
    hand_sides = sorted(_dsides) if _cpl else sorted(sess_sides)
    absent_words: list = []
    if whole and hand_sides and only_levels is None:
        _summary = _summary_file(work)
        try:
            _summary = _summary if _summary is not None and Path(_summary).stat().st_size > 0 else None
        except OSError:
            _summary = None
        if _summary or per_side:                                 # (per_side: a run log, a file of values of a side)
            _hs = {str(x).upper() for x in hand_sides}
            for word, _role, _noun, _only_coupled in _HAND_IN_FAMILIES:
                fam = f"{word}.csv"
                if _only_coupled and not _cpl:
                    continue
                if not any(any(_tag_names(s, x) for x in _hs) for _k, s in seen.get(fam, ())):
                    seen.setdefault(fam, set())
                    per_side.add(fam)
                    absent_words.append(word)
            if absent_words and not levels:
                levels = set(dump_levels)
    if only_levels is not None:
        levels &= set(only_levels)
    if not levels or not seen:
        return []
    unowned = sorted({n for fam in sided_here for n in unsided.get(fam, [])} | stray)
    missing = []
    for fam, members in seen.items():
        kind, ext = fam.rsplit(".", 1)
        fam_sides = (sorted(_dsides) if _cpl and fam in per_side else
                     sorted({s for _, s in members if s} | (set(sess_sides) if fam in per_side else set())))
        for k in sorted(levels):
            if not fam_sides:
                if not any(lv == k for lv, _ in members):
                    missing.append(f"{kind}_level{k}.{ext}")
            else:
                for s in fam_sides:
                    if (k, s) not in members:
                        missing.append(f"{kind}_level{k}_{s}.{ext}")
    _named = sess_sides or _dsides
    if not missing:
        return [{"sequence": "deliverable completeness", "values": [], "priority": 60,
                 "finding": _files_no_side_owns(unowned, _named)}] if unowned else []
    # WHAT IS ON DISK IN AN ABSENT FAMILY'S PLACE, said as it is: the files of such values that are no member of it (by
    # their own header), and the run logs of the same word; no reason is given for it
    _said: list = []
    for word, _role, _noun, _only_coupled in _HAND_IN_FAMILIES:
        if word not in absent_words:
            continue
        _said.append(f" The hand-in's files of {_noun} are {word}_level<k>_<side>.csv, one per level and side "
                     f"({', '.join(hand_sides)}; their weights under config.json \"{word}_weights\"), and none of them "
                     f"is on disk.")
        _others: dict = {}
        for q, kind, s, role in value_files:
            cols = _value_columns(q) if role == _role and (s or not _cpl or role == "field") else ""
            if cols and q.name not in unowned:
                _others.setdefault((kind, s, cols), []).append(q)
        for (kind, s, cols), qs in sorted(_others.items()):
            names = [q.relative_to(work).as_posix() for q in sorted(qs, key=lambda q: (_level_of(q) or 0, str(q)))]
            _logs = sorted({f"{kk}_level<k>{'_' + _ls if _ls else ''}.log" for _lq, kk, _lk, _ls in _considered
                            if kk == kind and kk in run_log_kinds})
            _said.append(f" On disk are files of {_noun} under another name: " + ", ".join(names[:6])
                         + (f" (+{len(names) - 6} more)" if len(names) > 6 else "") + f" (columns {cols})"
                         + (f"; the run logs {', '.join(_logs)} carry the same word" if _logs else "") + ".")
    _in_place = "".join(_said)
    return [{"sequence": "deliverable completeness", "values": [], "absent": list(missing),
             "finding": (
        "THE DELIVERABLE SET IS INCOMPLETE: judged by the levels your OWN files "
        "establish and the sides " + ("your declarations name " if _cpl else
                                      "they and your session's problem files name ")
        + "(each per-level file of point values, interface file and run log is "
        "one side's, named with its side), these members are absent: "
        + ", ".join(missing[:8])
        + (f" (+{len(missing)-8} more)" if len(missing) > 8 else "")
        + f".{_in_place} A result set missing a level or a side is unusable "
        "however good the present members are. For members "
        "whose level already has a run log or residual history, write "
        "them from the numbers you already have; for a level with NO "
        "run evidence, solve it or remove its stale files -- never "
        "invent members." + (" " + _files_no_side_owns(unowned, _named) if unowned else ""))}]


def _files_no_side_owns(unowned: list, sides: list) -> str:
    """The completeness finding on the files of a sided family's kind that name no side (F-G2b, completeness_findings)."""
    return (f"THE DELIVERABLE SET HOLDS FILES NO SIDE OWNS: {', '.join(unowned[:8])}"
            + (f" (+{len(unowned) - 8} more)" if len(unowned) > 8 else "")
            + " name no side, beside files of the same kind named with this session's side (" + ", ".join(sides)
            + "): each per-level file of point values and interface file is one side's, named with its side, so a file "
              "of that kind that names none is no side's member of the result, and a result carries each side's family "
              "once, under its side.")


# ═══════════════════════════════════════════════════════════════════════════
# THE ALWAYS-RUN CORRECTIVE FUNNEL
#
# Everything below is reachable from BOTH routes an agent actually drives: the
# live `couple` reply (which computes the flux/continuity checks from this run's
# own exports, before any file is written) and the on-delivery audit (which
# reads the per-level files). Each check reads ONLY the agent's own output —
# its exports, its solution_/interface_/residual_level*.csv, its logs — plus
# the PUBLIC task text where one is explicitly supplied. None of it reads the
# sealed key: every path here is rooted at the agent's own work dir or at two
# strings
# the agent itself passed in. The point is corrective prominence — every finding
# NAMES THE FIX, and what_to_fix_next() surfaces the single highest-priority one
# at the top of the reply, where a weak agent that merely "acts" will read it.
# ═══════════════════════════════════════════════════════════════════════════


def _iface_module():
    """The shared interface module, or None. Same import path the sign check
    uses, so this audit and any independent check share ONE definition of a
    jump."""
    try:
        import sys as _sys
        _here = str(Path(__file__).resolve().parents[1])
        if _here not in _sys.path:
            _sys.path.insert(0, _here)
        from blind_eval import interface as _IF
        return _IF
    except Exception:                                       # noqa: BLE001
        return None


def _rows_of(arr) -> list[list[float]]:
    """Normalise an exports 'values'/'normal_fluxes' array to list[list[float]]
    (one row of components per interface point). Non-numeric entries drop the
    whole array rather than guess."""
    out: list[list[float]] = []
    if arr is None:
        return out
    try:
        for v in arr:
            if isinstance(v, (list, tuple)):
                out.append([float(x) for x in v])
            else:
                out.append([float(v)])
    except (TypeError, ValueError):
        return []
    return out


# ENOUGH OF THE INTERFACE, NEVER ITS TWO END POINTS ALONE. Measured on a served pair, coupled and
# verified: its two sides sampled the interface at 11 and at 10 points, only the two end points
# coincided, the trace is 0 there (the outer boundary holds it), and the live checks judged those two
# points -- "THIS COUPLING TRANSMITTED NOTHING" led a verified level's reply. A decision needs at least
# this many points inside the interface, both ends left out.
_INSIDE_MIN = 3


def _inside_masks(ca, cb):
    """For each side's interface points, True where the point lies inside the interface the two sides
    sample together, False at its two ends: the extremes of the union of their points along its
    principal direction. None when the points cannot be read as points in the same coordinates."""
    import numpy as np
    try:
        A = np.asarray([[float(v) for v in p] for p in ca], float)
        B = np.asarray([[float(v) for v in p] for p in cb], float)
    except (TypeError, ValueError):
        return None
    if A.ndim != 2 or B.ndim != 2 or not len(A) or not len(B):
        return None
    k = min(A.shape[1], B.shape[1])
    if k < 1:
        return None
    P = np.vstack([A[:, :k], B[:, :k]])
    if not np.all(np.isfinite(P)):
        return None
    try:
        direction = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][0]
    except np.linalg.LinAlgError:
        return None
    t = (P - P.mean(0)) @ direction
    lo, hi = float(t.min()), float(t.max())
    if not hi > lo:
        return None
    tol = _ctol(None, hi - lo, P)                            # the coordinate identity (of the points' coordinates)
    inside = (t > lo + tol) & (t < hi - tol)
    return inside[:len(A)], inside[len(A):]


def _per_point(rows: list, n: int):
    """`rows` as one row per interface point: as they are when there is one row a point, regrouped point
    by point when the array lists every component of every point in one flat run (m * n entries of one
    number each); None when neither fits."""
    if not rows or not n:
        return None
    if len(rows) == n:
        return rows
    if len(rows) % n == 0 and all(len(r) == 1 for r in rows):
        m = len(rows) // n
        return [[rows[i * m + c][0] for c in range(m)] for i in range(n)]
    return None


def _match_exports(a: dict, b: dict, with_points: bool = False):
    """Pair two participants' exported interface data BY WHERE THE POINTS ARE
    (quality_checks.pair_interface_points), whatever order each lists them in.

    Returns (uA, uB, qA, qB) as component-row lists over the shared points -- and,
    with `with_points`, the coordinates of the flux rows as a fifth entry -- or
    None when the two sides do not sample enough common points to compare: fewer than
    _INSIDE_MIN of the points both list lie inside the interface (its two ends left out).
    Two samplings of one interface are the normal case; a pointwise comparison of them is
    not made here, and nothing is guessed."""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return None
    ca, cb = a.get("coordinates") or [], b.get("coordinates") or []
    if not ca or not cb:
        return None
    ua, ub = _rows_of(a.get("values")), _rows_of(b.get("values"))
    qa, qb = _rows_of(a.get("normal_fluxes")), _rows_of(b.get("normal_fluxes"))
    try:
        pr = _qc().pair_interface_points(ca, cb)
    except Exception:                                      # noqa: BLE001
        pr = None
    if pr is None:
        return None
    _in = _inside_masks(ca, cb)
    if _in is None or sum(1 for i in pr["ia"] if i < len(_in[0]) and _in[0][i]) < _INSIDE_MIN:
        return None
    mua, mub, mqa, mqb, pts = [], [], [], [], []
    for i, j in zip(pr["ia"], pr["ib"]):
        if i < len(ua) and j < len(ub):
            mua.append(ua[i]); mub.append(ub[j])
        if i < len(qa) and j < len(qb):
            mqa.append(qa[i]); mqb.append(qb[j])
            pts.append(ca[i])
    if len(mua) < 2 and len(mqa) < 2:
        return None
    return (mua, mub, mqa, mqb, pts) if with_points else (mua, mub, mqa, mqb)








def _iface_groups(path, nval: int, nflux: int) -> tuple[dict, dict]:
    """({field: value-column indices}, {flux: flux-column indices}) of a delivered interface file, by its header: the
    value columns grouped into fields as conormal_flux.fields_of groups a dump (ux, uy -> u), the trailing flux
    columns into a heat flux (q...) and a traction (t...). One group each where the file has no header."""
    try:
        head = Path(path).read_text(errors="replace").splitlines()[0]
        hdr = [c.strip().lower() for c in head.split(",")]
    except (OSError, IndexError):
        hdr = []
    if not hdr or any(ch.isdigit() for ch in hdr[0]) or len(hdr) < nval + nflux:
        return {"u": list(range(nval))}, ({"flux": list(range(nflux))} if nflux else {})
    from core.conormal_flux import fields_of
    vnames = hdr[len(hdr) - nflux - nval: len(hdr) - nflux]
    vg = {f: [i for i in cols if i < nval] for f, cols in fields_of(vnames).items()} or {"u": list(range(nval))}
    fg: dict = {}
    for i, nm in enumerate(hdr[len(hdr) - nflux:]):
        fg.setdefault("traction" if nm.startswith("t") else "flux", []).append(i)
    return vg, fg


def _read_delivered(path, _IF):
    """(points, values, fluxes) of a delivered interface file read by its own header, a file that carries no
    flux column read with none (measured: x, y, ux, uy went to the positional reader of x, y, u, q, and uy was
    judged as a flux); a file without a header by the scalar layout, as _read_iface reads it."""
    try:
        rows = [r for r in Path(path).read_text(errors="replace").splitlines() if r.strip()]
        hdr = [c.strip().lower() for c in rows[0].split(",")]
    except (OSError, IndexError):
        return None
    if not hdr or any(ch.isdigit() for ch in hdr[0]):
        return _read_iface(path, _IF, want_flux=True)
    got = _read_iface_by_header(path)
    if got is not None:
        return got
    ncoord = 0
    for name in hdr:
        if name in _IFACE_COORD_NAMES:
            ncoord += 1
        else:
            break
    if ncoord < 1 or ncoord >= len(hdr):
        return None
    pts, vals, flux = [], [], []
    try:
        for r in rows[1:]:
            parts = [float(c.strip()) for c in r.split(",")]
            if len(parts) != len(hdr):
                return None
            pts.append(tuple(parts[:ncoord]))
            vals.append(parts[ncoord:])
            flux.append([])
    except ValueError:
        return None
    return pts, vals, flux


def _home_of(path, work=None):
    """THE FOLDER OF THE SIDE A DELIVERED FILE BELONGS TO, by the catalogue's one ownership rule
    (core.catalogue_inputs.owner_of, the predicate delivered_files reads), among the side folders of the result's
    folder `work` (_side_dirs; the file's own folder where the caller does not know the result's): the side folder
    whose name its side tag is (<kind>_level<k>_<s>.csv: side_names, the problem the folder claims, its own name, its
    pairing by elimination; in any case of its letters), wherever the file lies; a file whose tag names no side, or
    that carries none, the side folder that holds it (lies_in: as found there, a link included, or as resolved); a
    result's folder that is itself a participant's (a result of one folder, _is_participant_folder) is that of every
    file in it that no side folder owns. None where no side folder is the file's. So a file is the same side's for the
    hand-in check, for its declarations, for the completeness, convergence and continuity findings and for the
    ladder's counts. The search never leaves the result's folder: the side folders of another result beside it are no
    side of this file's. The folders it names are _side_homes', the one list. A RESULT OF ONE DECLARED SIDE (the
    session's declaration, declared_sides) is that side's in every file: where neither rule above gives a file a home,
    its home is the side folder that claims the one side."""
    from core.catalogue_inputs import owner_of, side_names
    path = Path(path)
    root = Path(work) if work is not None else path.parent
    try:
        pr = path.resolve()
    except OSError:
        pr = path
    homes = _side_homes(root)
    dirs = [x for x in homes if x != root]
    tag = _side_of(path)
    home = owner_of(path, tag, [(x, x, side_names(x, peers=dirs) if tag else ()) for x in dirs])
    if home is not None:
        return home
    try:
        inside = pr.is_relative_to(root.resolve())
    except OSError:
        inside = False
    if len(dirs) < len(homes) and inside:
        return root
    # ONE DECLARED SIDE OWNS EVERY FILE OF ITS RESULT, WHATEVER ITS TAG (the catalogue's rule for a result of one side,
    # delivered_files), so a file no side folder owns by its tag or its place has the one side's home: the side folder
    # that claims the declared side. "One side" is what the session declares (declared_sides: its problem files),
    # never the number of folders. Until then such a file had no home: measured on one declared side kept in side_A
    # with its files of point values in the result's folder, untagged or under a tag that names no side, the
    # convergence finding read the result's folder as the side (its config.json "states none" of the problem's keys)
    # and "solution_weights", which side_A declares, was listed as missing.
    if inside and dirs:
        try:
            decl = declared_sides(root)
        except Exception:                                    # noqa: BLE001
            decl = {}
        if int(decl.get("n") or 0) == 1 and decl.get("sides"):
            own = [x for x in dirs if _claims_side(x, str(decl["sides"][0]), root)]
            if own:
                return own[0]
    return None


def _declared_iface_weights(path, points, work=None):
    """The weights the result DECLARES for the points of a delivered interface file, by the one reader of the weights
    of a file's points (file_points_weights, "interface_weights": the CSV file it names, in the config.json that
    declares it for the file in the one order of core.catalogue_inputs.file_declaration -- the folders of the side the
    file belongs to first, _home_of in the result's folder `work`, then the file's folder and the one above it); None
    when none declares any. A table
    that cannot be read, or a point it does not cover, raises ValueError with the reason (the statistic is then not
    computed). Development round 4: the files a coupled result hands in lie in its work folder, where no config.json
    declares anything, and this check did not run on them (C6 s5's last audit); C8 s1 wrote a config.json there to
    make it run."""
    w, why = file_points_weights(points, [path], "interface", _home_of(path, work), points_key_decimals([path], points))
    if w is None:
        if WEIGHTS_NOT_DECLARED in str(why):
            return None
        raise ValueError(why)
    return w.tolist()


def delivered_weights(path, points, work=None) -> tuple:
    """(weights aligned with `points`, None) or (None, why): the quadrature weights of the points of a delivered
    interface file, the weights the result DECLARES for them: the CSV file config.json "interface_weights" names, in
    the config.json that declares it for the file in the one order of every reader of a file's declarations (the side
    the file belongs to first, then beside the file or one folder up; _declared_iface_weights; decision D1: a point set
    is normed with its declared weights; `work` the result's folder, _home_of). No weight is reconstructed from where
    the points lie."""
    from core.conormal_flux import WEIGHTS_FILE_SAYS
    try:
        w = _declared_iface_weights(path, points, work)
    except ValueError as exc:
        return None, str(exc)
    if w is not None:
        return w, None
    return None, ("the interface points carry no declared weights: no config.json of the side the file belongs to, "
                  "beside the file or one folder up "
                  f"declares \"interface_weights\" ({WEIGHTS_FILE_SAYS}: the weight of each of its points), and a "
                  "point set is judged with the weights the result declares for it, never with weights read from "
                  "where the points lie")


def delivered_interface_statistics(ifs: dict, _IF=None, work=None) -> tuple[dict, list]:
    """The catalogue's interface statistics of delivered interface files {level: {side: path}} (two sides a level):
    ({(statistic, field): {level: (value, points, facts)}}, [(level, why) where the two files share no points]).
    Per field the trace jump, per flux (heat flux, traction) the flux mismatch with its facts (RMS of each side's
    flux, of their sum and of their difference), at the points both files list (tools/interface_stats.py, the
    one definition: each mismatch over the pooled norm of the two sides, weighted by the weights declared for the
    points, delivered_weights). One function for the hand-in audit and verify_interface_flux. `work`: the result's
    folder, whose side folders own the files (_home_of; the files' own folder where it is not given)."""
    from tools.interface_stats import field_mismatch as interface_trace_jump
    from tools.interface_stats import flux_mismatch as interface_flux_mismatch
    from tools.vv_standards import rms
    _IF = _IF or _iface_module()
    stats: dict = {}                            # (statistic, field) -> {level: (value, points, facts)}
    unpaired = []                               # (level, why) where no common support exists
    scales = _delivered_scales(ifs, _IF, work)  # the relative zero floor's scale of each field and flux
    for lvl in sorted(ifs):                     # coarse -> fine
        side = ifs[lvl]
        if len(side) != 2:
            continue
        sa, sb = sorted(side)
        ga = _read_delivered(side[sa], _IF)
        gb = _read_delivered(side[sb], _IF)
        if not (ga and gb):
            continue
        # THE SAME POINTS, WHEREVER EACH FILE LISTS THEM: two files of unequal length were
        # refused outright, and a seam one side lists without its two ends went unjudged.
        ga, gb, _pw = _paired_iface(ga, gb)
        if ga is None:
            unpaired.append((lvl, _pw))
            continue
        try:
            nval = min(len(ga[1][0]), len(gb[1][0]))
            nflux = min(len(ga[2][0]), len(gb[2][0])) if ga[2] and gb[2] else 0
        except (IndexError, TypeError):
            continue
        vg, fg = _iface_groups(side[sa], nval, nflux)
        npts = len(ga[0])
        _wts, _why = delivered_weights(side[sa], ga[0], work)   # the weights declared for the points
        if _wts is None:
            unpaired.append((lvl, _why))
            continue
        for fld, cols in vg.items():
            try:
                st = interface_trace_jump([tuple(r[c] for c in cols) for r in ga[1]],
                                          [tuple(r[c] for c in cols) for r in gb[1]], _wts,
                                          field_norm=scales.get(("trace", fld)))
            except Exception:                               # noqa: BLE001
                st = None
            if st is not None and st == st:
                from tools.interface_stats import norm as _n
                facts = (_n([tuple(r[c] for c in cols) for r in ga[1]], _wts),     # the two traces' norms
                         _n([tuple(r[c] for c in cols) for r in gb[1]], _wts))     # (the iteration allowance)
                stats.setdefault(("trace_jump", fld), {})[lvl] = (float(st), npts, facts)
        for grp, cols in fg.items():
            try:
                qa = [tuple(r[c] for c in cols) for r in ga[2]]
                qb = [tuple(r[c] for c in cols) for r in gb[2]]
                st = interface_flux_mismatch(qa, qb, _wts, field_norm=scales.get(("flux", grp)))
                from tools.interface_stats import norm as _n
                facts = (_n(qa, _wts), _n(qb, _wts), _n([tuple(x + y for x, y in zip(a, b)) for a, b in zip(qa, qb)], _wts),
                         _n([tuple(x - y for x, y in zip(a, b)) for a, b in zip(qa, qb)], _wts))
            except Exception:                               # noqa: BLE001
                st = None
            if st is not None and st == st:
                stats.setdefault(("flux_mismatch", grp), {})[lvl] = (float(st), npts, facts)
    return stats, unpaired


def _delivered_scales(ifs: dict, _IF=None, work=None) -> dict:
    """{("trace", field) | ("flux", group): the scale of the relative zero floor} of delivered interface files: the
    field's norm over its side's domain where the side's folder holds its field_level<k>.csv dump and its declared
    cells (the exact L2 norm on the cells, their mass matrix; the larger of the sides', the finest level), else -- the
    delivered files carry
    the field on the interface only -- the largest norm of the field (flux) over the interface files of every level,
    weighted by their points' weights (delivered_weights, `work` the result's folder); a file without weights gives no
    scale."""
    from tools.interface_stats import mass_matrix, norm
    from core.declared_cells import CellsUndeclared, read_cells
    from core import conormal_flux as _CFx
    import numpy as _np
    out: dict = {}
    for lvl in sorted(ifs):
        for side, path in ifs[lvl].items():
            g = _read_delivered(path, _IF)
            if not g:
                continue
            try:
                nval = len(g[1][0])
                nflux = len(g[2][0]) if g[2] and g[2][0] else 0
            except (IndexError, TypeError):
                continue
            vg, fg = _iface_groups(path, nval, nflux)
            wg, _why = delivered_weights(path, g[0], work)
            if wg is None:
                continue
            for fld, cols in vg.items():
                try:
                    v = norm([tuple(r[c] for c in cols) for r in g[1]], wg)
                except Exception:                           # noqa: BLE001
                    continue
                out[("trace", fld)] = max(out.get(("trace", fld), 0.0), v)
            for grp, cols in fg.items():
                try:
                    v = norm([tuple(r[c] for c in cols) for r in g[2]], wg)
                except Exception:                           # noqa: BLE001
                    continue
                out[("flux", grp)] = max(out.get(("flux", grp), 0.0), v)
    # the domain norm where the side's own dump is there
    if ifs:
        fine = ifs[max(ifs)]
        for side, path in fine.items():
            dump = Path(path).parent / f"field_level{max(ifs)}.csv"
            if not dump.is_file():
                continue
            try:
                head, rows = _CFx.read_csv(dump)
                X = rows[:, [head.index(c) for c in ("x", "y", "z")[:_CFx.dim_of(head, rows)]]]
                try:
                    cells, deg = read_cells(dump, len(rows), X.shape[1])
                except CellsUndeclared:
                    continue
                Mx = mass_matrix(X, cells, deg)
                for fld, cols in _CFx.fields_of(head).items():
                    if ("trace", fld) in out:
                        out[("trace", fld)] = max(out[("trace", fld)], norm(rows[:, cols], mass=Mx))
            except Exception:                               # noqa: BLE001
                continue
    return out


def delivered_floor(work: Path, ifs: dict) -> dict:
    """The derived floor's parts for delivered interface files {level: {side: path}} (core.consistency.interface):
    {"precision": 2 eps of the files' printed digits, "h": each level's mesh size measured from the sides' dumps
    (None where absent)}. The iteration allowance of the trace jump and the flux mismatch is delivered_allowance's."""
    lv = sorted(ifs)
    out: dict = {"precision": None, "h": None}
    if not lv:
        return out
    # each file's print digits: those declared for the file in the one order of every reader of a file's declarations
    # (core.catalogue_inputs.file_print_digits: the side it belongs to first, _home_of), else full precision; never
    # the digits the file prints
    from core.catalogue_inputs import file_print_digits
    eps = [0.5 * 10.0 ** (1 - file_print_digits(pth, _home_of(pth, work))[0]) for pth in ifs[lv[-1]].values()]
    out["precision"] = 2.0 * max(eps) if eps else None
    hs_all = []
    for side in sorted(ifs[lv[-1]]):
        # each family's mesh sizes from the dumps of the side folder its files belong to by the one ownership rule
        # (_family_home), not from the folder its tag names: a family under a tag that names no side inside a side's
        # folder was read in the result's folder, where no dump lies
        home = _family_home([ifs[k][side] for k in lv if side in ifs[k]], work)
        hs_all.append(_measured_h(work, side, max(lv), folder=home))
    if hs_all and all(h for h in hs_all):
        out["h"] = [max(h[k - 1] for h in hs_all) for k in lv]
    return out


def delivered_allowance(stat: str, by: dict, tol, why: str = "") -> tuple:
    """(the iteration allowance of each level, coarse to fine, and its numbers at the finest level) of one delivered
    statistic {level: (value, points, facts)}: for the trace jump and the flux mismatch (core.consistency.ITERATED,
    both passed quantities whose final-iteration change the stop test bounds) the coupling tolerance `tol` in the stop
    test's norm (core.consistency.iteration_allowance, from that level's own two traces' or fluxes' norms, the first
    two of its facts), as the catalogue passes it (catalogue_inputs.interface_checks); (None, None) for any other
    statistic. `why`: why `tol` is None where the sides state it but it is not determined (_coupling_tol_of)."""
    from core import consistency as _CCx
    if stat not in _CCx.ITERATED or not by:
        return None, None
    lv = sorted(by)
    return ([_CCx.iteration_allowance(tol, tuple(by[k][2][:2]), why)[0] for k in lv],
            _CCx.iteration_allowance(tol, tuple(by[lv[-1]][2][:2]), why)[1])


def delivered_level_changes(ifs: dict, _IF=None, work=None) -> dict:
    """{(statistic, field or flux group): its OWN quantity's relative change between the two finest levels} of
    delivered interface files {level: {side: path}}: per side, its trace (for the trace jump) or its flux (for the
    flux mismatch) at the finest level against the same at the level before, at the points both files list (the
    coarser read along the interface at the finer one's points where they differ), by the same pooled-norm statistic
    as the mismatches (tools/interface_stats.level_change); the larger of the two sides'. The interface rule passes a
    mismatch at most this (core.consistency.interface; a heuristic stated there). `work`: the result's folder
    (delivered_weights)."""
    from tools.interface_stats import level_change
    _IF = _IF or _iface_module()
    lv = sorted(k for k in ifs if len(ifs[k]) == 2)
    if len(lv) < 2:
        return {}
    fine, coarse = ifs[lv[-1]], ifs[lv[-2]]
    _scales = _delivered_scales(ifs, _IF, work)
    got: dict = {}                               # (statistic, name) -> [change per side]
    for side in sorted(fine):
        if side not in coarse:
            return {}
        gf, gc = _read_delivered(fine[side], _IF), _read_delivered(coarse[side], _IF)
        if not (gf and gc):
            return {}
        pf, pc, _w = _paired_iface(gf, gc)
        try:
            nval = min(len(gf[1][0]), len(gc[1][0]))
            nflux = min(len(gf[2][0]), len(gc[2][0])) if gf[2] and gc[2] else 0
        except (IndexError, TypeError):
            return {}
        vg, fg = _iface_groups(fine[side], nval, nflux)
        for stat, groups, slot, kind in (("trace_jump", vg, 1, "trace"), ("flux_mismatch", fg, 2, "flux")):
            for name, cols in groups.items():
                fn = _scales.get((kind, name))
                # the two levels at the points both list (the prescribed points), weighted by their weights;
                # levels that list different points are not compared (nothing is interpolated between them)
                m = None
                if pf is not None:
                    wf, _why = delivered_weights(fine[side], pf[0], work)
                    if wf is not None:
                        m = level_change([tuple(r[c] for c in cols) for r in pf[slot]],
                                         [tuple(r[c] for c in cols) for r in pc[slot]], wf, field_norm=fn)
                if m is not None:
                    got.setdefault((stat, name), []).append(m)
    return {k: max(v) for k, v in got.items() if len(v) == len(fine)}


# what each statistic states when it is computed from the interface files a run delivers (core.consistency.interface)
DELIVERED_SAYS = {"trace_jump": "the traces the two sides' files carry agree",
                  "flux_mismatch": "the outward fluxes the two sides' files carry cancel"}


def interface_continuity_findings(work: Path) -> list[dict]:
    """The interface conditions in the interface files you deliver, judged by the catalogue's interface rule
    (core.consistency.interface, the one rule couple_levels applies to the computed fields): per field, the trace
    jump RMS(u_A - u_B) / S(u_A, u_B), and per flux (a heat flux, a traction), the flux mismatch
    RMS(q_A + q_B) / S(q_A, q_B) of the two sides' outward fluxes, S the pooled RMS of both (tools/interface_stats.py),
    at the points both files list. Each over the levels (each level's mesh size measured from the sides' own dumps
    and their declared cells, delivered_floor; none measured: NOT CHECKED): falling at least at its formal rate
    minus TAU_P (a trace like h^(k+1), a flux like h^k, k the degree of the element the sides declare), or at most
    its derived floor (the coupling tolerance in the stop test's norm for the trace jump, and the files' printing
    precision). A statistic that fails is a finding, with what the files show about it; the same rule replaces the sign, convention, transmission and
    jump-trend rules this audit used to apply to the delivered fluxes (each a second definition of the flux
    condition; on recorded runs they named two correct runs and no wrong run the catalogue's checks miss)."""
    _IF = _iface_module()
    if _IF is None:
        return []
    from core import consistency as _CC
    ifs: dict[int, dict[str, Path]] = {}
    for f in _interface_files(work, sided=True):
        ifs.setdefault(_level_of(f), {})[_side_of(f).upper()] = f
    stats, unpaired = delivered_interface_statistics(ifs, _IF, work)
    # THE ELEMENT THE SIDES DECLARE gives the formal rates (as for the computed fields): the lower of the sides'
    # degrees; none declared leaves a statistic above the coupling tolerance unjudged by its rate
    _deg, _deg_why = declared_interface_degree_why(work)
    # A SIDE WHOSE PROBLEM OR DECLARATION IS NOT DETERMINED (_undetermined_of, the one rule): its pair's statistics
    # are NOT CHECKED with its reason, as the catalogue's result() makes the pair's interface checks NOT_CHECKABLE
    _und = "; ".join(f"side folder {d.name}: {w}" if d != Path(work) else w
                     for d in (_side_dirs(Path(work)) or [Path(work)]) for w in [_undetermined_of(d)] if w)
    _lc = delivered_level_changes(ifs, _IF, work)
    # A FAMILY NO SIDE OWNS among the families paired (the one ownership rule, _family_no_side_owns): the pair is no
    # two sides' files, and what the check reads of a side for it (its levels' mesh sizes from the side's dumps) is no
    # side's. Where the check says anything of such a pair, it says the ownership sentence, the family and its tag as
    # its files write them. Measured on side B's interface files under "right" in the result's folder: "NOT CHECKED:
    # no mesh sizes (the mesh sizes of the two finest levels are not known (they are read from the cells each level
    # declares) ..."
    _fams: dict = {}
    for _by in ifs.values():
        for _s, _f in _by.items():
            _fams.setdefault(_s, []).append(_f)
    _parts = _side_dirs(Path(work))
    _no_side = [got for _s, _fs in sorted(_fams.items()) for got in [_family_no_side_owns(_fs, work, _parts)] if got[1]]
    _no_side_says = ("; ".join(f"{fam}: {own}, so no side's dumps and cells give its levels' mesh sizes"
                               for fam, own, _m in _no_side)
                     + f": a file of point values is named by its side, {_no_side[0][2]}") if _no_side else ""
    out = ([{"sequence": "interface field continuity", "values": [], "informational": True,
             "finding": (
        f"THE INTERFACE CONTINUITY CHECK DID NOT RUN (NOT CHECKED) at level(s) "
        f"{', '.join(str(l) for l, _w in unpaired)}: {unpaired[0][1]}. It compares the two "
        f"sides' traces and fluxes at the points both files list, so nothing is judged there.")}]
           if unpaired else [])
    for (stat, name), by in sorted(stats.items()):
        lv = sorted(by)
        vals = [by[k][0] for k in lv]
        # tol: the coupling tools' default tolerance (the files do not record the one a run used)
        if _und:
            out.append({"sequence": f"interface {'field continuity' if stat == 'trace_jump' else 'flux mismatch'} "
                                    f"not checked {name}", "values": vals, "informational": True,
                        "finding": (f"NOT CHECKED in the interface files you deliver ({name}): the "
                                    f"{'trace jump' if stat == 'trace_jump' else 'flux mismatch'} is "
                                    f"{', '.join(f'{v:.2e}' for v in vals)} over levels {', '.join(map(str, lv))}; "
                                    + (f"{_no_side_says}; " if _no_side_says else "")
                                    + f"the sides' problem or declarations are not determined ({_und})")})
            continue
        _fl = delivered_floor(work, ifs)
        _tol_d, _tol_dwhy = _coupling_tol_of(work)
        c = _CC.interface(f"the interface files you deliver, {name}", stat, vals, tol=_tol_d,
                          degree=_deg, level_change=_lc.get((stat, name)), n_points=by[lv[-1]][1],
                          h=_fl["h"] if _fl["h"] else None, says=DELIVERED_SAYS.get(stat),
                          precision=_fl["precision"], rate_why=_deg_why if _deg is None else "",
                          **dict(zip(("allowance", "allowance_numbers"),
                                     delivered_allowance(stat, by, _tol_d, _tol_dwhy))))
        if _no_side and c.status in (_CC.NOT_CHECKABLE, _CC.FAIL):
            out.append({"sequence": f"interface {'field continuity' if stat == 'trace_jump' else 'flux mismatch'} "
                                    f"not checked {name}", "values": vals, "informational": True,
                        "finding": (f"NOT CHECKED in the interface files you deliver ({name}): the "
                                    f"{'trace jump' if stat == 'trace_jump' else 'flux mismatch'} is "
                                    f"{', '.join(f'{v:.2e}' for v in vals)} over levels {', '.join(map(str, lv))}; "
                                    f"{_no_side_says}")})
            continue
        if c.status == _CC.NOT_CHECKABLE:
            # A STATISTIC THAT COULD NOT BE JUDGED IS SAID, NOT DROPPED (7 Nov 2026): a falling statistic beside files
            # that declare no mesh sizes, an undefined one, one without a declared element
            out.append({"sequence": f"interface {'field continuity' if stat == 'trace_jump' else 'flux mismatch'} "
                                    f"not checked {name}", "values": vals, "informational": True,
                        "finding": (f"NOT CHECKED in the interface files you deliver ({name}): the "
                                    f"{'trace jump' if stat == 'trace_jump' else 'flux mismatch'} is "
                                    f"{', '.join(f'{v:.2e}' for v in vals)} over levels {', '.join(map(str, lv))}; "
                                    f"{c.reason}"
                                    # the one reader's reason where no degree was read (item 9)
                                    + (f" ({_deg_why})" if _deg is None and _deg_why else ""))})
            continue
        if c.status != _CC.FAIL:
            continue
        if stat == "trace_jump":
            out.append({"sequence": f"interface field continuity level {lv[-1]}", "priority": 35, "values": vals,
                        "finding": (
                f"YOUR TWO SUBDOMAINS DISAGREE AT THE INTERFACE in the files you deliver ({name}): the trace jump "
                f"RMS(u_A - u_B) / S(u_A, u_B) (S the pooled RMS of both) is {', '.join(f'{v:.2e}' for v in vals)} over "
                f"levels "
                f"{', '.join(map(str, lv))}; {c.reason} (the catalogue's interface rule"
                + ("; mesh sizes measured from the sides' dumps" if _fl["h"] else "") + "). "
                + delivered_trace_causes())})
            continue
        out.append({"sequence": f"interface flux mismatch level {lv[-1]}", "priority": 35, "values": vals,
                    "finding": (
            f"THE TWO SIDES' {({'flux': 'FLUXES', 'traction': 'TRACTIONS'}).get(name, name.upper())} DO NOT CANCEL "
            f"in the interface files you deliver: the flux mismatch "
            f"RMS(q_A + q_B) / S(q_A, q_B) (S the pooled RMS of both) is {', '.join(f'{v:.2e}' for v in vals)} "
            f"over levels "
            f"{', '.join(map(str, lv))}; {c.reason} (the catalogue's interface rule"
            + ("; mesh sizes measured from the sides' dumps" if _fl["h"] else "") + "). "
            + delivered_flux_causes(by, work))})
    return out


def interface_column_copy_findings(work: Path) -> list[dict]:
    """A column of a delivered interface file that equals another of its columns at every row: the same quantity
    written twice, a broken file whatever the coupling did (identity at the machine-precision zero, the relative
    floor of interface_stats). Measured on a recorded run: side A's T column was its own uy column at every row (a
    wrong column index when the file was written); the two sides' T then disagreed by a factor 40 while ux and uy
    agreed, and the parent read it as a physics error and stopped with 13 minutes left."""
    out = []
    for f in _interface_files(work, sided=True):
        try:
            lines = [ln for ln in f.read_text(errors="replace").splitlines() if ln.strip()]
            head = [c.strip() for c in lines[0].split(",")]
            rows = [[float(c) for c in ln.split(",")] for ln in lines[1:]]
        except (OSError, ValueError, IndexError):
            continue
        if not rows or any(len(r) != len(head) for r in rows):
            continue
        cols = [j for j, h in enumerate(head) if h.lower() not in ("x", "y", "z")]
        for a_i, c1 in enumerate(cols):
            for c2 in cols[a_i + 1:]:
                if all(abs(r[c1] - r[c2]) <= _REL_FLOOR * abs(r[c1]) for r in rows) and any(r[c1] != 0.0 for r in rows):
                    out.append({"sequence": f"interface column copy {f.name}", "priority": 30, "values": [],
                                "finding": (
                        f"IN SIDE {(_side_of(f) or '?').upper()}'S FILE {f.name} THE {head[c1]} COLUMN EQUALS ITS "
                        f"{head[c2]} COLUMN AT EVERY ROW: the same quantity was written twice -- fix the column index "
                        f"in the script that writes this file, not the coupling (measured: a T column that was the "
                        f"file's own uy column read as a disagreement in T alone, while ux and uy agreed).")})
    return out


def _declared_element_read(folder, beside: bool = False) -> dict:
    """THE ELEMENT A SIDE DECLARES, read as every check reads a side (the main session's item 9, 12 Nov 2026, from
    10M: one reader): core.catalogue_inputs.read_sides on the folder (its config.json through read_config, compared
    with its problem file; its dumps and their cells) and the contradiction rule over the levels its dumps hold
    (undetermined_why: an element its cells contradict among them), as declared_order_why reads the formal order.
    The reader's {"degree", "how"}, or {"degree": None, "why"} where the side's problem or declaration is not
    determined or the folder cannot be read. `beside`: the element as declared beside an undetermined declaration
    (catalogue_inputs.declared_order_why's `beside`), withheld only where the element itself is contradicted."""
    from core import catalogue_inputs as _CI
    d = Path(folder)
    try:
        side = _CI.read_sides(d.parent, [d], since=None)[0]
    except Exception as exc:                                  # noqa: BLE001
        return {"degree": None, "why": f"its folder {d.name} could not be read ({type(exc).__name__})"}
    why = _CI.undetermined_why(side, sorted(side.dumps))
    if why and beside:
        el = _CI.element_contradictions(side, sorted(side.dumps))
        why = ("its declaration is contradicted: " + "; ".join(el)) if el else ""
    return {"degree": None, "why": why} if why else dict(side.elem)


def _undetermined_of(folder) -> str:
    """'' where the side kept in `folder` (a side's folder, or a single-code result's own) states its problem and its
    declarations determinately, else why not: core.catalogue_inputs.undetermined_why over the levels its dumps hold,
    the side read as every check reads it (read_sides: config.json against its problem file, the declarations against
    the files and one another). THE ONE RULE (the main session's item 6, 12 Nov 2026): the audit's own judgements of a
    side's fields -- the equation check, the convergence check of the delivered files, the interface statistics of
    the delivered files, the stated-data advisory -- go through it, as couple_levels and the catalogue's result() do:
    a side that is not determined is NOT CHECKED with this reason, never judged against either statement. Until then
    the audit called the catalogue's weak-form check directly and said "SATISFIES" or "DOES NOT SATISFY ITS OWN
    EQUATION" of a side whose declarations its files contradicted, while couple_levels said NOT_CHECKABLE.
    FAIL CLOSED (batch 10Q item 6, 12 Nov 2026; the math referee's fourth pass, C10): a side that cannot be read is
    not determined, and the reason names the error, as catalogue_inputs.declared_order_why returns it; until then a
    read error returned '' and the side was judged as determined."""
    from core import catalogue_inputs as _CI
    d = Path(folder)
    try:
        side = _CI.read_sides(d.parent, [d], since=None)[0]
        return _CI.undetermined_why(side, sorted(side.dumps))
    except Exception as exc:                                  # noqa: BLE001
        return f"its folder {d.name} could not be read ({type(exc).__name__}: {str(exc)[:120]})"


def declared_interface_degree_why(work: Path) -> tuple:
    """(k, '') or (None, why): the element degree k the sides of a coupled result declare (the lower of the sides'
    degrees, each read by the one reader, _declared_element_read), or None with the first side's reason where a
    side declares none or its declaration is not determined. A result without side folders is read from its own
    files."""
    dirs = _side_dirs(Path(work)) or [Path(work)]
    degs = []
    for d in dirs:
        got = _declared_element_read(d)
        k = got.get("degree")
        if k is None:
            return None, (f"side folder {d.name}: " if d != Path(work) else "") + str(got.get("why") or "")
        degs.append(int(k))
    return (min(degs), "") if degs else (None, "")


def declared_interface_degree(work: Path):
    """The element degree k the sides of a coupled result declare (declared_interface_degree_why), or None."""
    return declared_interface_degree_why(work)[0]


def delivered_trace_causes() -> str:
    """What a failed trace jump of delivered interface files points at (the audit's finding and verify_interface_flux
    say the same)."""
    return ("A partitioned scheme is converged when the two SIDES agree, and an iterate residual falling to "
            "tolerance is NOT the same statement. If it will not fall, the Dirichlet value one side applies is not "
            "the trace the other side exported, or the two files were written from different levels or points: "
            "write each side's file from its own field at the same points, same sign. THIS IS NOT FIXED BY MAKING "
            "THE TWO COLUMNS THE SAME: writing one side's trace into both files sets the jump to exactly zero and "
            "destroys the only evidence that the two codes ever agreed (measured: the two interface files are then "
            "bit-identical, and the coupling can no longer be shown). The two files are two "
            "SOLVERS' answers; they differ by a little.")


def delivered_flux_causes(by: dict, work=None) -> str:
    """What a failed flux mismatch of delivered interface files points at, from their facts ({level: (statistic,
    points, (RMS q_A, RMS q_B, RMS of the sum, RMS of the difference))}); the audit's finding and
    verify_interface_flux say the same. Each case in the words of the rule that diagnosed it before the catalogue:
    magnitudes orders apart at a level (the transmission rule: which side's flux changes across the levels, every
    level quoted, the Neumann side named where a config declares it), a sum larger than the difference (the sign
    convention rule), else the causes on record (the jump-trend rule)."""
    lv = [l for l in sorted(by) if by[l][2]]
    ra, rb, rs, rd = by[lv[-1]][2]
    head = (f"Each side's outward flux q = -A(grad u) . n_out is taken with its own outward normal, so at one "
            f"point the two are equal and opposite up to discretisation error, which falls with the mesh like a "
            f"flux. At level {lv[-1]} the two sides' fluxes have RMS {ra:.3e} (A) and {rb:.3e} (B), their sum "
            f"{rs:.3e} and their difference {rd:.3e}. ")
    pairs = [(l, by[l][2][0], by[l][2][1]) for l in lv]
    # WHICH PART OF THE SUM DOMINATES: ||q_A + q_B||^2 = (|q_A| - |q_B|)^2 + the rest (the part a difference of shape
    # or sign makes); the magnitudes decide when their difference carries more than half of it, (a - b)^2 > rs^2 / 2
    sums = {l: by[l][2][2] for l in lv}
    if any(max(a, b) > 0 and 2.0 * (a - b) ** 2 > sums[_l] ** 2 for _l, a, b in pairs):
        # THE SMALLER FLUX IS NOT THE GUILTY ONE, AND THE RECEIVER IS NOT WHOEVER IS SMALLER (measured: a sound
        # Dirichlet side, 0.69, 0.80, 0.90 across the levels, was blamed for a partner whose flux grew 6.96, 38.3,
        # 182 -- a derivative taken by hand on a field whose solve had failed). What the files can say without a
        # role: which side's magnitude changes across the levels; the receiver only where a config declares it.
        def _drift(vals):
            vals = [v for v in vals if v > 0]
            return (max(vals) / min(vals)) if len(vals) > 1 else 1.0
        dA, dB = _drift([a for _l, a, _b in pairs]), _drift([b for _l, _a, b in pairs])
        # A MAGNITUDE THAT CONVERGES changes less from level to level as h halves; one whose last change exceeds the
        # one before by more than the files' printing precision (2 eps of the magnitude) grows with the mesh
        # the interface files' print digits: those declared for each file in the one order of every reader of a
        # file's declarations (core.catalogue_inputs.file_print_digits: the side it belongs to first, _home_of), else
        # full precision; never the digits a file prints
        from core.catalogue_inputs import file_print_digits as _fpd
        _nd = (min([_fpd(q, _home_of(q, work))[0] for q in _interface_files(Path(work), sided=True)]
                   or [_declared_digits(Path(work))]) if work else _declared_digits(Path(".")))
        _eps = 0.5 * 10.0 ** (1 - _nd)

        def _settles(vals):
            return len(vals) < 3 or (abs(vals[-1] - vals[-2]) - abs(vals[-2] - vals[-3])
                                     <= 2.0 * _eps * max(abs(v) for v in vals[-3:]))
        moving = [nm for nm, vals in (("A", [a for _l, a, _b in pairs]), ("B", [b for _l, _a, b in pairs]))
                  if not _settles(vals)]
        if len(moving) == 1:
            s = moving[0]
            lead = (f"SIDE {s}'S INTERFACE FLUX CHANGES BY {(dA if s == 'A' else dB):.0f}x ACROSS THE LEVELS, and "
                    f"its change does not shrink with the mesh, while its partner's settles. A consistent outward "
                    f"flux converges under refinement; one that grows with the mesh is a derivative taken by hand on "
                    f"a field that is not converging, or a load applied on the wrong geometry, on side {s}. ")
        else:
            lead = ("THE TWO SIDES' INTERFACE FLUX MAGNITUDES DIFFER BY MORE THAN THEIR SUM'S RMS and neither "
                    "settles while the other does not, so one side is applying or recovering a different quantity "
                    "from the other -- a density where a total is expected, a wrong normal, a wrong material. ")
        rec = ""
        try:
            for _sd, _op in _side_operators(Path(work)).items() if work is not None else ():
                _r = str(json.loads((_op["dir"] / "config.json").read_text() or "{}").get("side", "")).lower()
                if _r == "neumann":
                    _k = _sd[-1].upper() if _sd[-1].isalpha() else _sd
                    rec = (f"Side {_k} declares itself the Neumann side, so it is the one that RECEIVES the flux; "
                           f"check that the imported flux entered its assembled system as a boundary integral and "
                           f"not as a nodal value that is never integrated (measured: a nodal flux with no face "
                           f"condition is ignored, the solve exits 0, and the field is bit-identical to a zero-flux "
                           f"run). ")
                    break
        except Exception:                                    # noqa: BLE001
            rec = ""
        def _x(a, b):
            r = max(a, b) / max(min(a, b), 1e-300)
            return f"{r:.0f}x" if r < 1e6 else f"{r:.0e}x"
        return (head + "Magnitudes orders apart are one side that transmits nothing: a flux that never entered its "
                "assembled system, or one taken by hand from a field that is not converging. " + lead
                + "All levels, from your own two interface files: "
                + ", ".join(f"level {l}: {a:.3g} on A against {b:.3g} on B ({_x(a, b)})" for l, a, b in pairs)
                + ". The two sides' outward fluxes must be equal and opposite at convergence, and a mismatch this "
                "size is not a material contrast -- a coefficient ratio changes the FIELD, not the flux that crosses "
                "the seam. " + rec + "Recover each side's flux from that side's own assembled system and export it "
                "with its outward-normal sign.")
    if rs > rd:
        return (head + "A sum larger than the difference is one sign convention on both sides: either one side "
                "WRITES its flux with the wrong sign (its field is right, its file is not), or it APPLIED its "
                "partner's flux with the wrong sign (its field answers the wrong flux, and negating a written column "
                "only hides that) -- the interface check of the computed fields tells the two apart, since the "
                "fluxes of the two OWN fields cancel in the first case and add in the second (Kratos's "
                "FACE_HEAT_FLUX is the heat ENTERING a side).")
    return (head + "Causes on record: the partner's data applied by row index instead of by position (row i of the "
            "partner's list is not point i of this side's interface when the two list their points in different "
            "orders), a boundary not held where the problem holds it, a side whose linear system was not solved. "
            "Compare, at one level, the flux each side's own field carries with the flux it exports.")


def identical_solution_levels_findings(work: Path) -> list[dict]:
    """CLASS 3: <field>_level<i> == <field>_level<j> point-for-point => one
    mesh was saved to every level, so there is no refinement to measure. Skips
    a near-zero field (the near-zero check owns that) so the two are not both
    reported for the same files."""
    import re as _re
    groups: dict[str, dict[int, Path]] = {}
    for q in _field_files(work):
        side = _side_of(q).upper()
        lv = _level_of(q)
        prev = groups.get(side, {}).get(lv)
        # shallowest wins, so a build/ copy never shadows the real deliverable
        if prev is None or (len(q.relative_to(work).parts)
                            < len(prev.relative_to(work).parts)):
            groups.setdefault(side, {})[lv] = q
    out: list[dict] = []
    for side, byl in sorted(groups.items()):
        levels = sorted(byl)
        if len(levels) < 2:
            continue
        vecs: dict[int, list[float]] = {}
        for lv in levels:
            vv = _solution_value_vector(byl[lv])
            if vv is not None:
                vecs[lv] = vv
        ident = []
        lvs = sorted(vecs)
        for i in range(len(lvs)):
            for j in range(i + 1, len(lvs)):
                a, b = vecs[lvs[i]], vecs[lvs[j]]
                if len(a) != len(b) or len(a) < 4:
                    continue
                scale = max((abs(x) for x in a), default=0.0)
                if not scale > 0.0:
                    continue                # a zero field: not this finding
                if all(abs(x - y) <= _RF0 * scale for x, y in zip(a, b)):
                    ident.append((lvs[i], lvs[j]))
        if ident:
            tag = f" side {side}" if side else ""
            pairs = ", ".join(f"{i}&{j}" for i, j in ident)
            # AHEAD OF EVERY PER-LEVEL FINDING, BECAUSE THEY ARE ALL ABOUT
            # ONE MESH REPEATED. At priority 50 this sat sixth while the
            # equation check led at 5 with "the weak residual is 1.991e-03,
            # 1.991e-03, 1.991e-03 across the levels -- it does not fall.
            # Check the source term you implemented against the one your task
            # states" -- which is TRUE and is a CONSEQUENCE: the residual is
            # constant because it is the same field three times. Measured, C2
            # one run: the lead sent the agent hunting a
            # source-term bug that did not exist, and the finding that names
            # the cause was six lines down.
            out.append({"sequence": f"identical solution levels{tag}",
                        "priority": 4, "values": [], "finding": (
                f"YOUR SOLUTION IS IDENTICAL ACROSS DISTINCT MESH LEVELS{tag} "
                f"(level pair(s) {pairs} agree point-for-point, the difference "
                f"is exactly zero). A refinement study measures how the answer "
                f"CHANGES as the mesh is refined, so identical levels carry no "
                f"order at all -- log2(|L1-L2|/|L2-L3|) is 0/0 -- and the study reads as NOT RUN however good each level is. "
                + (lambda r: (
                    f"THE SOLVE DID REFINE -- {r[1]} -- so these level files were "
                    f"written from ONE output: write each level's file from that "
                    f"level's own dump. " if r[0] is True else
                    f"THIS SIDE'S OWN DUMPS ARE IDENTICAL TOO -- {r[1]} -- so these "
                    f"files come from one mesh or from one output: print the node/DOF "
                    f"count inside the solve at each level and confirm it changes, and "
                    f"write each level's file from that level's own run. " if r[0] is False else
                    f"Two ways lead here, measured: the level files written from one "
                    f"output, or a solve that ran one mesh at every level; this "
                    f"side keeps no per-level dumps to tell which. "))(
                    _own_dumps_refined(work, side))
                + f"Run three DISTINCT meshes (the prescribed coarsest, then halve, "
                f"then halve again) and save each level's OWN result.")})
    return out


def _own_dumps_refined(work: Path, side: str):
    """(True|False|None, detail) -- whether the side's OWN per-level dumps differ
    between levels: True when their node counts or values differ (the solve refined,
    so identical DELIVERED files were written from one output), False when the dumps
    are identical too (the solve itself ran one mesh), None when there are none."""
    import csv as _c
    dirs = [d for d in _side_dirs(work) if side and _claims_side(d, side, work)]
    for d in dirs:
        sets = {}
        for q in sorted(d.glob("field_level*.csv")):
            m = re.fullmatch(r"field_level(\d+)\.csv", q.name)
            if not m:
                continue
            try:
                with q.open() as fh:
                    rows = [r for r in _c.reader(fh)][1:]
            except OSError:
                continue
            sets[int(m.group(1))] = rows
        if len(sets) >= 2:
            counts = {k: len(v) for k, v in sorted(sets.items())}
            same = all(v == sets[min(sets)] for v in sets.values())
            return (not same,
                    f"{d.name}/field_level<k>.csv hold " + ", ".join(f"{n} nodes at level {k}"
                                                                   for k, n in counts.items()))
    return None, ""


def _solution_value_vector(path: Path):
    """The concatenated non-coordinate columns of a solution CSV, in row order,
    for the identical-levels comparison. Requires a header (x,y[,z],...) so a
    headerless file is skipped rather than guessed at."""
    try:
        rows = [r for r in path.read_text(errors="replace").splitlines()
                if r.strip()]
    except OSError:
        return None
    if len(rows) < 2:
        return None
    first = rows[0].split(",")
    if not first or any(ch.isdigit() for ch in first[0]):
        return None                                     # headerless
    hdr = [c.strip().lower() for c in first]
    val_idx = [i for i, c in enumerate(hdr) if c not in ("x", "y", "z")]
    if not val_idx:
        return None
    vec: list[float] = []
    for r in rows[1:]:
        parts = r.split(",")
        if len(parts) < len(hdr):
            continue
        try:
            for i in val_idx:
                vec.append(float(parts[i]))
        except ValueError:
            return None
    return vec or None


def solution_rows_grow_findings(work: Path) -> list[dict]:
    """CLASS 4: a solution row count that GROWS with the level is a mesh trace,
    not a fixed probe grid. Every solution_level<k>.csv must carry the SAME
    prescribed probe points at every level; a growing count means the agent
    wrote its own mesh nodes instead of sampling the fixed points."""
    import re as _re
    per_side: dict[str, dict[int, int]] = {}
    names: dict[str, dict[int, str]] = {}                  # the files, by their own names (as found on disk)
    for q in _field_files(work):
        side = _side_of(q).upper()
        lv = _level_of(q)
        try:
            n = sum(1 for _ in open(q, errors="ignore")) - 1     # minus header
        except OSError:
            continue
        cur = per_side.setdefault(side, {})
        if lv not in cur or n > cur[lv]:
            cur[lv] = n
            names.setdefault(side, {})[lv] = q.name
    out: list[dict] = []
    for side, per in sorted(per_side.items()):
        ns = [per[l] for l in sorted(per)]
        if len(ns) >= 2 and len(set(ns)) > 1 and all(
                b > a for a, b in zip(ns, ns[1:])):
            tag = f" side {side}" if side else ""
            # THE FILES BY THEIR OWN NAMES (development round 1, 15 Nov 2026): this said "every per-level field file",
            # and a run renamed its files of point values to field_level<k>.csv, the dumps' name
            _own = ", ".join(names.get(side, {}).get(l, "?") for l in sorted(per))
            out.append({"sequence": f"solution rows grow{tag}", "priority": 55,
                        "values": ns, "finding": (
                f"YOUR SOLUTION ROW COUNT GROWS WITH THE LEVEL{tag}: "
                + ", ".join(str(n) for n in ns) + f" rows across the levels ({_own}). The "
                "task's SOLUTION PROBE POINTS are FIXED -- the same points at "
                f"every mesh level -- so each of {_own} must carry "
                "the SAME rows in the same order (field_level<k>.csv is another file: your field's dump at the "
                "mesh nodes, whose rows do grow). A count that grows with the "
                "mesh means you wrote your own MESH NODES instead of evaluating "
                "(interpolating) your solution AT the prescribed points. "
                "Re-read the task's probe-point list and sample your existing "
                "solution there; no re-solve is needed, and the points are "
                "deliberately NOT mesh nodes (interpolate inside the element "
                "that contains each one).")})
    return out


def pde_source_findings(pde_json: str, task_text: str = "") -> list[dict]:
    """OPTIONAL, public-only. Compares the agent's OWN declared source/equation
    string against the PUBLIC task source text it also supplied. Reads nothing
    sealed — both operands are strings the agent passed in. A silent wrong
    forcing (right shape, wrong function) converges cleanly to a different
    answer and no self-consistency check can see it, so this is the one place a
    declared/public mismatch can be named without any key.

    `pde_json` shape: {"A": {"source": "<what you implemented>",
                             "task_source": "<the task's stated source>"},
                       "B": {...}}  — task_text is a fallback task_source.
    """
    import json as _json
    import re as _re
    if not pde_json:
        return []
    try:
        spec = _json.loads(pde_json)
    except Exception:                                       # noqa: BLE001
        return [{"sequence": "declared pde", "informational": True, "finding": (
            "DECLARED PDE NOT CHECKED: the pde argument was not valid JSON. "
            "Pass {\"A\": {\"source\": \"...\", \"task_source\": \"...\"}} to "
            "have openPASO compare the forcing you implemented against the task's "
            "stated forcing (both PUBLIC strings you supply).")}]
    if not isinstance(spec, dict):
        return []

    def _norm(s: str) -> str:
        return _re.sub(r"\s+", "", str(s or "")).lower().replace("**", "^")

    out: list[dict] = []
    for side, d in spec.items():
        if not isinstance(d, dict):
            continue
        declared = d.get("source") or d.get("equation") or ""
        public = d.get("task_source") or task_text or ""
        nd, npub = _norm(declared), _norm(public)
        if not nd or not npub:
            continue
        if nd not in npub and npub not in nd:
            out.append({"sequence": f"declared source {side}", "priority": 45,
                        "finding": (
                f"THE SOURCE YOU DECLARED FOR SIDE {side} DOES NOT MATCH THE "
                f"PROBLEM STATEMENT YOU SUPPLIED: you declared "
                f"'{str(declared)[:120]}', which does not appear in the source "
                f"you gave: '{str(public)[:160]}'. Confirm you implemented "
                f"your problem's actual source term and coefficient, not a "
                f"paraphrase or a placeholder -- a different forcing converges "
                f"cleanly to a different answer, and no check of your own files "
                f"against each other can catch it. (This compares only the two strings you "
                f"supplied; openPASO reads nothing of its own.)")})
    return out


# Ordered high->low priority for the WHAT TO FIX NEXT lead. The FIRST row whose
# any-substring appears in a finding (or the finding's explicit `priority`)
# wins; lower rank = fix this FIRST = leads the reply. Matched on the STABLE
# uppercase headlines the findings already carry, so no existing finding has to
# be edited to be ranked.
_PRIORITY_TABLE = [
    (10, ("NOT COUPLED", "NEVER RECEIVED", "IDENTICALLY ZERO ON BOTH SIDES",
          "NEGATED TO THE LAST BIT", "ONE VALUE ALONG THE WHOLE INTERFACE", "SMALLER THAN ITS PARTNER",
          "TRANSMITTED NOTHING", "WAS NEVER RUN", "NEVER RUN",
          "PRODUCED BYTE-IDENTICAL", "NOT A FUNCTION OF ITS IMPORTS",
          "NOT COUPLED TO ITS PARTNER", "EXITED NON-ZERO", "TIMED OUT")),
    (12, ("NO LINE ANY SOLVER EMITS", "IS IDENTICALLY ZERO ON SIDE")),
    (11, ("NAMES", "FILE(S) THAT DO NOT EXIST")),
    (15, ("NO PER-LEVEL FILE OF POINT VALUES AND NO INTERFACE FILE",)),
    (20, ("COUPLING HISTORY TOO SHORT", "NON-POSITIVE OR NON-FINITE RESIDUAL",
          "DID NOT REACH ITS STATED TOLERANCE", "CONSTANT RESIDUAL COLUMN",
          "IDENTICAL RESIDUAL HISTORY")),
    (30, ("ADD INSTEAD OF CANCELLING", "SAME SIGN", "WRONG SIGN",
          "FAIL TO CANCEL", "SIGN-CONVENTION")),
    (35, ("DISAGREE AT THE INTERFACE", "FIELD CONTINUITY")),
    (40, ("IS NOT THE DISAGREEMENT", "YOU REPORT ",
          "SHRINKS TOO SLOWLY", "DOES NOT SHRINK", "INCONSISTENT WITH YOUR "
          "SOLVE", "NOT CANCELLING")),
    (45, ("DOES NOT MATCH THE PROBLEM STATEMENT",)),
    (50, ("IDENTICAL ACROSS DISTINCT MESH LEVELS", "BIT-IDENTICAL")),
    (55, ("ROWS GROW WITH THE LEVEL", "ROW COUNT GROWS WITH THE LEVEL",
          "RUN TO THE ENDS OF THE INTERFACE", "DISTINCT VALUES ACROSS",
          "NEAREST-NODE")),
    (58, ("RUN LOG FROM THE WRONG LEVEL",)),
    (60, ("DELIVERABLE SET IS INCOMPLETE", "MISSING LEVEL", "DIFFERING COPY",
          "NO DOF-COUNT LINE", "MESH LADDER THAT WAS NOT HALVED",
          "SUMMARY FILE IS MISSING", "YOUR OWN NDOF IS")),
    (70, ("NEAR-ZERO FIELD", "FLOOR:")),
    (80, ("ORDER MISMATCH", "IMPROVE AT ONLY", "NON-MONOTONE", "FLUX JUMP",
          "FIRST-ORDER INTERFACE RECOVERY")),
]


def _rank(f: dict) -> int:
    p = f.get("priority")
    if isinstance(p, (int, float)):
        return int(p)
    t = " ".join((f.get("finding") or "").upper().split())
    for rank, subs in _PRIORITY_TABLE:
        if any(s in t for s in subs):
            return rank
    return 85


def what_to_fix_next(findings, *, converged: bool = True,
                     clean_msg: str | None = None) -> str:
    """The single leading line every route puts at the top of the reply.

    A weak agent reads the top of the message, not the thirty-first finding
    under a data dump, so the ONE highest-priority fix goes first, with its full
    corrective sentence. A clean funnel leads with the necessary-not-sufficient
    reminder — self-consistency cannot see a wrong-but-consistent answer.
    """
    real = [f for f in (findings or []) if not f.get("informational")]
    if clean_msg is None:
        clean_msg = (
            "the checks of your own files found nothing (necessary, not sufficient) -- now "
            "check your FIELDS match the task: the right physics and boundary "
            "conditions, the prescribed interface/solution probe points, and "
            "the prescribed mesh levels. These checks read only "
            "your own files and cannot see a wrong answer that agrees with itself.")
    if not real:
        if not converged:
            return ("WHAT TO FIX NEXT: your coupling did NOT converge, so there "
                    "is no result yet -- a non-converged iteration is not a "
                    "solution. Fix convergence first (start relaxation at "
                    "theta=0.5, and confirm each side actually reads "
                    "imports.json and applies it), then re-run. Nothing "
                    "downstream matters until the iteration reaches tolerance.")
        return "WHAT TO FIX NEXT: " + clean_msg
    real.sort(key=lambda f: (_rank(f), str(f.get("sequence", ""))))
    top = real[0]
    others = real[1:]
    head = (f"WHAT TO FIX NEXT (highest priority of {len(real)} finding(s); "
            f"reads ONLY your own output files, never a reference solution):\n"
            f"  >> {top.get('sequence', '')}: {top.get('finding', '')}")
    if others:
        head += ("\n\nTHEN, in priority order: "
                 + "; ".join(str(o.get("sequence", "")) for o in others[:8])
                 + (f" (+{len(others) - 8} more)" if len(others) > 8 else "")
                 + ". Full corrective text for each is in the findings list.")
    return head



def _library_stop(side: Path, lg: str, tb: str) -> str:
    """'' unless the participant's Python stop `tb` (in log `lg` of `side`) is an import of openPASO's participant
    library; then what it is: the library's files, the folder they belong in, and the one call that writes them there
    again (development round 1, 14-15 Nov 2026: this step said "fix that line first" of the served import line)."""
    try:
        from .contract_integrity import contract_of, library_import_stop, library_restore, library_state
    except Exception:                                       # noqa: BLE001
        return ""
    mod = library_import_stop(tb)
    if not mod:
        return ""
    script, key, word = None, "", None
    for q in sorted(side.glob("participant*.py")):
        if _is_backup(q):
            continue
        try:
            key, word, _how = contract_of(q, q.read_text(errors="ignore"))
        except Exception:                                   # noqa: BLE001
            key, word = "", None
        script = q
        break
    call = library_restore(side, key or "", word, script)
    state = "; ".join(f"{n} {st}" for n, st in library_state(side) if n == f"{mod}.py")
    return (f"the participant's Python stop in {lg}: {tb} -- that line imports {mod}, openPASO's participant library, "
            f"which the participant imports from its own folder: the library's files (openpaso_*.py) belong in {side} "
            f"beside {script.name if script else 'the participant'}"
            + (f" ({state})" if state else "")
            + (f". Write them there again in one call: {call} -- it moves a changed copy aside first and leaves the "
               f"participant as it is" if call else
               ". Write them there again with write_participant_contract(solver=<this side's code>, path=<its "
               "participant script>, variant=<its variant>), which leaves a participant that carries the contract "
               "as it is"))


def _fourc_deck_state(side: Path, work: Path, script: Path | None = None) -> dict | None:
    """What 4C left in a participant's directory, as the next sub-step: which deck it refused
    (its own error lines, the defects named from the deck text) or which runs finished; and the
    participant's own Python stop, whatever its code (participant_console).
    None when the directory holds no deck, no 4C console and no Python stop yet. A LOG SPEAKS FOR THE RUN THAT WROTE
    IT (13A item 2's provenance rule, read here too; development round 4: after write_participant_contract
    moved a hand-written participant aside, the step quoted that file's standalone_run.log as the
    restored participant's stop, C9 s2): a log written before `script`, the participant the step
    names, was last written before that script was, so its stop, error or console tail is no stop
    of that script and is not quoted."""
    try:
        from tools.fourc_deck_lint import side_dir_report   # noqa: PLC0415
        from tools.participant_console import python_stops   # noqa: PLC0415
        rep = side_dir_report(side)
        rep["tracebacks"] = python_stops(side)              # the participant's own Python stop, whatever its code
    except Exception:                                       # noqa: BLE001
        return None
    if script is not None:
        try:
            t0 = Path(script).stat().st_mtime_ns
        except OSError:
            t0 = None

        def _of_this_script(lg: str) -> bool:
            try:
                return t0 is None or (side / lg).stat().st_mtime_ns >= t0
            except OSError:
                return True
        for _key in ("errors", "tracebacks", "consoles"):
            rep[_key] = {lg: v for lg, v in (rep.get(_key) or {}).items() if _of_this_script(lg)}
    if not (rep["decks"] or rep["errors"] or rep["finished"] or rep.get("tracebacks") or rep.get("consoles")):
        return None
    # A PYTHON STOP ALONE DOES NOT MAKE A 4C SIDE. With no deck, no 4C console and
    # no 4C output, a traceback is the participant's own; the step that follows
    # keeps it in its brief but must not be headed "MAKE THE 4C DECK RUN"
    # (measured: served for an NGSolve side's ImportError).
    _is_4c = bool(rep["decks"] or rep["errors"] or rep["finished"] or rep.get("consoles"))
    if not _is_4c:
        try:
            _txt = " ".join(q.read_text(errors="ignore")[:20000]
                            for q in side.glob("*.py") if ".replaced-" not in q.name and not _is_library(q))
        except OSError:
            _txt = ""
        _is_4c = bool(re.search(r"\.4C\.yaml|FOURC_BIN|\b4C\b", _txt))
    try:
        rel = str(side.relative_to(work))
    except ValueError:
        rel = side.name
    parts, what = [], []
    if rep["finished"]:
        fin = ", ".join(f"{p} ({', '.join(k)})" for p, k in rep["finished"].items())
        what.append(f"finished run(s): {fin}")
        if rep["defects"]:
            # a run that finished on a defective deck solved a different problem (4C drops a
            # condition on an undefined E id silently and reports 'finished normally')
            parts.append(f"the run(s) with output prefix {', '.join(rep['finished'])} finished (VTU on disk), but a "
                         "run whose deck is named below solved the WRONG problem and has to be re-run after the fix")
        else:
            parts.append(f"the run(s) with output prefix {', '.join(rep['finished'])} finished (VTU on disk) -- leave them")
    if rep["monitors"]:
        parts.append(f"{len(rep['monitors'])} reaction-monitor file(s) exist")
    for lg, said in rep["errors"].items():
        what.append(f"4C stopped ({lg})")
        parts.append(f"4C's own error in {lg}: {said}")
    for dk, why in rep["defects"].items():
        what.append(f"{dk}: {len(why)} defect(s)")
        parts.append(f"deck {dk}: " + "; ".join(why))
    for lg, tb in rep.get("tracebacks", {}).items():
        what.append(f"the participant itself stopped in Python ({lg})")
        parts.append(_library_stop(side, lg, tb) or f"the participant's own Python stop in {lg}: {tb} -- fix that line first")
    for lg, tail in rep.get("consoles", {}).items():
        # a 4C console with neither a finish nor a recognised error: its last lines are the verdict
        what.append(f"4C's console {lg} ends without a finish")
        parts.append(f"the console {lg} shows neither 'finished normally' nor an error block; it ends with: {tail} "
                     "-- read that log from the top, the cause is above its last lines")
    if not rep["errors"] and not rep["defects"] and not rep.get("tracebacks") and not rep.get("consoles"):
        if rep["finished"]:
            what.append("no exports.json")
            parts.append("every 4C run finished and no defect is named, so the participant stopped in its "
                         "recovery or export: run it again and read ITS stderr from the top (the served "
                         "check names the missing output)")
        else:
            what.append("deck(s) written, no 4C console found")
            parts.append("no 4C console log lies next to the deck(s): run the binary line-buffered "
                         "(stdbuf -oL -eL <bin> <deck> <prefix> > <deck>.log 2>&1) and read the log from the top")
    # THE DECK SENTENCE IS FOR A 4C SIDE ONLY: a Python side's captured stop (its standalone_run.log)
    # reaches this brief too, and its worker has no deck to fix.
    brief = (f"the directory {rel} holds " + "; ".join(parts) + (
             ". Fix exactly the named deck against "
             "the grammar (`4C -p`, prepare_simulation(solver='fourc', physics=...)), run "
             "check_input(solver='fourc', input_path=<the deck>) until it names no defect, then re-run that "
             "deck until its VTU folder appears; a deck that ran is not touched." if _is_4c else "."))
    return {"what": "; ".join(what) + ".", "brief": brief, "fourc": _is_4c}

# FEBio'S CONSOLE NAMES THE DECK IT READ, on the line it prints when the deck is read ("Reading file <path> ...SUCCESS!";
# a deck it could not read ends the line otherwise). The path is the one FEBio was started with.
_FEBIO_READ_LINE = re.compile(r"^[^\n]*?\bReading file[ \t]+(?P<path>\S[^\n]*?)[ \t]*\.\.\.[ \t]*SUCCESS!", re.M)


def _in_folder(q, folder) -> bool:
    """Whether the path `q` lies in `folder` as it is written (no link followed: a result's file may be a link)."""
    import os
    try:
        return Path(os.path.abspath(q)).is_relative_to(Path(os.path.abspath(folder)))
    except (OSError, ValueError):
        return False


def _decks_the_levels_ran(work: Path, homes: list) -> dict:
    """{home: [(deck, [(level, log), ...]), ...]}: THE FEBio DECKS A SIDE'S LEVELS RAN, as its own logs name them. The
    logs are the side's per-level logs (_level_files: its run logs <kind>_level<k>_<side>.log and the console
    couple_levels keeps of each level, participant_output_level<k>.log), each the side's by the one ownership rule
    (_home_of); a deck is named where FEBio's console line says it was read (_FEBIO_READ_LINE). The named path is
    read in the result's folder and nowhere else: as written where it lies there (a relative one from the log's
    folder, the side's home, the result's folder), else by its name beside the log or at the side's home (a result's
    folder that was moved or copied keeps its names, and the audit reads no file outside it). Decks in the order of
    the first level that names each; a name no file bears is left out."""
    work = Path(work)
    out: dict = {}
    for q, _kind, k, _s in sorted(_level_files(work, "log"), key=lambda t: (t[2], str(t[0]))):
        try:
            text = q.read_text(errors="ignore")
        except OSError:
            continue
        named = [m.group("path").strip().strip("\"'") for m in _FEBIO_READ_LINE.finditer(text)]
        if not named:
            continue
        home = _home_of(q, work) or work                 # a log no side's folder owns is the result's folder's
        if home not in homes:
            continue
        for raw in dict.fromkeys(named):
            want = Path(raw)
            where = [want] if want.is_absolute() else [q.parent / want, home / want, work / want]
            where += [q.parent / want.name, home / want.name]
            deck = next((c for c in where if _in_folder(c, work) and c.is_file()), None)
            if deck is None:
                continue
            rows = out.setdefault(home, [])
            row = next((r for r in rows if r[0].resolve() == deck.resolve()), None)
            if row is None:
                rows.append((deck, [(k, q)]))
            elif (k, q) not in row[1]:
                row[1].append((k, q))
    return out


def _and(names: list, cap: int = 8) -> str:
    """Names as a sentence lists them: "a", "a AND b", "a, b AND c" (the first `cap`, then how many more)."""
    names = [str(n) for n in names]
    more = len(names) - cap
    if more > 0:
        return ", ".join(names[:cap]) + f" (+{more} more)"
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " AND " + names[-1]


def _defects_listed(found: list) -> str:
    """A deck's defects as the deck finding lists them: one a line, the first eight, then how many more."""
    return ("\n  - " + "\n  - ".join(found[:8])
            + (f"\n  ... and {len(found) - 8} more" if len(found) > 8 else ""))


def _decks_ran_text(bad: list, logs: list) -> str:
    """The deck finding's words for the decks a side's levels ran: `bad` [(the deck as shown, its defects)] in level
    order, `logs` the logs that name them as read. One deck: the sentence of the deck finding with what the deck is;
    several: one list where they carry the same defects, else each list under the decks that carry it."""
    if len(bad) == 1:
        deck, found = bad[0]
        return (f"THE FEBio DECK {deck}, THE DECK {_and(logs)} NAME{'S' if len(logs) == 1 else ''} AS READ BY FEBio, "
                f"CARRIES {len(found)} DEFECT(S) named from its text. FEBio runs some of these to NORMAL TERMINATION "
                f"without a word, so the field that came out of this deck is that deck's answer:"
                + _defects_listed(found)
                + "\nFix the script that writes the deck, run the ladder again, and read this check again.")
    groups: dict = {}                                    # the decks that carry one list of defects, said once
    for deck, found in bad:
        groups.setdefault(tuple(found), []).append(deck)
    same = len(groups) == 1
    return (f"THE FEBio DECKS {_and([d for d, _f in bad])}, THE DECKS {_and(logs)} NAME AS READ BY FEBio, CARRY "
            + (f"THE SAME {len(bad[0][1])} DEFECT(S) EACH" if same else "DEFECTS")
            + ", named from their text. FEBio runs some of these to NORMAL TERMINATION without a word, so the field "
              "that came out of each of these decks is that deck's answer:"
            + "".join(("" if same else f"\n  {', '.join(names)}:") + _defects_listed(list(found))
                      for found, names in groups.items())
            + "\nFix the script that writes the decks, run the ladder again, and read this check again.")


def febio_log_blocks(path) -> dict | None:
    """FEBio'S OWN LOG READ BY ITS BLOCKS: a file whose first line is FEBio's block header (CODE_LOG_HEADERS, "*Step =
    <n>": the node_data and element_data files of a deck's <logfile>), one block per state -- the start (*Step = 0) and
    each time step -- each opened by its "*Step", "*Time" and "*Data" lines, then one row per node (or element): its id
    and its values. {"steps", "times" (one per block), "rows" (of the first block), "first", "last" (the values of the
    first and the last block, the ids left out, as float arrays)}; None where the file is no such log."""
    import numpy as np
    try:
        fh = open(path, errors="replace")
    except OSError:
        return None
    steps, times = [], []
    first, cur = [], []
    with fh:
        try:
            if code_log_of(fh.readline()) != "FEBio":
                return None
            fh.seek(0)
            for line in fh:
                t = line.strip()
                if t.startswith("*"):
                    key, _eq, val = t[1:].partition("=")
                    key = key.strip().lower()
                    if key == "step":
                        if len(steps) == 1:
                            first = cur
                        cur = []
                        try:
                            steps.append(int(float(val)))
                        except ValueError:
                            steps.append(len(steps))
                        times.append(None)
                    elif key == "time" and times:
                        try:
                            times[-1] = float(val)
                        except ValueError:
                            pass
                    continue
                if not steps or not t:
                    continue
                try:
                    cur.append([float(v) for v in t.replace(",", " ").split()[1:]])
                except ValueError:
                    continue
        except (OSError, UnicodeError):
            return None
    if not steps:
        return None
    if len(steps) == 1:
        first = cur

    def _arr(rows):
        w = max((len(r) for r in rows), default=0)
        return np.array([r + [0.0] * (w - len(r)) for r in rows], float) if rows else np.zeros((0, 0))
    return {"steps": steps, "times": times, "rows": len(first), "first": _arr(first), "last": _arr(cur)}


def febio_node_log_findings(work: Path) -> list[dict]:
    """WHAT FEBio'S OWN NODE LOGS SAY OF A SIDE'S FILES, one rule for any number of sides (each side's home,
    _side_homes; a log is its deepest home's). A log is a file under the home that FEBio wrote with its block header
    (febio_log_blocks), one block for the start (*Step = 0, the state before the load) and one per time step; FEBio
    writes its solved field into the last block. Two findings, each said of FEBio's own logs alone:
    THE START BLOCK AS THE FIELD: a dump field_level<k>.csv of the home zero at every node beside a log whose first
    block is zero at every row and whose last block holds non-zero values (a log with as many rows per block as the dump
    has nodes named first): the dump holds the state before the load, not the field the run solved. It leads the solve
    and equation checks that fail on that zero field (a defect of the result, _RESULT_SEQ).
    A LOG THAT ENDS BEFORE t_end: where the home's config.json (else its one problem file) states t_end, a log whose last
    block lies before t_end by more than half its last time step (the step between its last two blocks; at least one
    step is missing, where a run that reached t_end ends there up to the rounding of its printed times): the run that
    wrote it stopped there, or its deck ends there, and a field read from its last block is the field at that time.
    Measured until then: a run read each dump from the first block of its node logs and gave up a right solve over the
    zero field that followed; another stopped at the command's time limit after 27 of its 32 steps and handed in the
    last block, at t = 0.84375, as the field at t_end = 1, and no reply named either."""
    import numpy as np
    from core import conormal_flux as _CFx
    work = Path(work)
    homes = sorted(_side_homes(work), key=lambda h: len(Path(h).parts), reverse=True)
    out: list[dict] = []
    seen: set = set()

    def _rel(q) -> str:
        try:
            return str(Path(q).relative_to(work))
        except ValueError:
            return Path(q).name

    for home in homes:
        logs = []
        for q in sorted(Path(home).rglob("*")):
            try:
                if not q.is_file() or q.resolve() in seen:
                    continue
                rel = q.relative_to(home)
            except (OSError, ValueError):
                continue
            if _SCRATCH & set(rel.parts[:-1]):
                continue
            got = febio_log_blocks(q)
            if got is None:
                continue
            seen.add(q.resolve())
            logs.append((q, got))
        if not logs:
            continue
        # THE START BLOCK AS THE FIELD
        started = [(q, g) for q, g in logs if len(g["times"]) >= 2 and g["first"].size
                   and not np.any(g["first"]) and g["last"].size and np.any(g["last"])]
        said = []
        levels = sorted({k for _q, kind, k, _s in _level_files(Path(home), "csv") if kind == "field"}) if started else []
        for k in levels:
            d = level_dump(home, k)
            if d is None:
                continue
            try:
                head, rows = _CFx.read_csv(d)
            except Exception:                                    # noqa: BLE001
                continue
            cols = [i for i, h in enumerate(head) if str(h).strip().lower() not in ("x", "y", "z")]
            if not len(rows) or not cols or np.any(np.asarray(rows, float)[:, cols]):
                continue
            mine = [(q, g) for q, g in started if g["rows"] == len(rows)] or started
            said.append(f"{_rel(d)} is zero at every one of its {len(rows)} nodes, as the first block of "
                        + "; ".join(f"{_rel(q)} is (*Step = {g['steps'][0]}, *Time = {g['times'][0]:g}), while its "
                                    f"last block (*Step = {g['steps'][-1]}, *Time = {g['times'][-1]:g}) holds non-zero "
                                    f"values at its {len(g['last'])} rows, the largest |value| "
                                    f"{float(np.abs(g['last']).max()):.3g}" for q, g in mine[:3]))
        if said:
            out.append({"sequence": f"febio start block side {Path(home).name}", "values": [], "priority": 4,
                        "finding": (
                f"SIDE {Path(home).name}'S DUMPS HOLD FEBIO'S START BLOCK, NOT THE FIELD ITS RUN SOLVED: "
                + "; ".join(said) + ". FEBio's node log holds one block for the start (*Step = 0, the state before "
                "the load) and one per time step, and the field the run solved is its last block: write each "
                "field_level<k>.csv from the last block of its level's log, and the checks that fail on a zero "
                "field judge the solved one.")})
        # A LOG THAT ENDS BEFORE t_end
        t_end, where = None, ""
        for q in [Path(home) / "config.json"] + sorted(Path(home).glob("problem_*.json")):
            try:
                d = json.loads(q.read_text(errors="replace") or "{}")
            except (OSError, ValueError):
                continue
            if isinstance(d, dict) and isinstance(d.get("t_end"), (int, float)) and not isinstance(d.get("t_end"),
                                                                                                   bool):
                t_end, where = float(d["t_end"]), _rel(q)
                break
        if t_end is None:
            continue
        short = []
        for q, g in logs:
            ts = [t for t in g["times"] if t is not None]
            if not ts:
                continue
            step = ts[-1] - ts[-2] if len(ts) >= 2 else 0.0
            if ts[-1] < t_end and t_end - ts[-1] > step / 2.0:
                short.append(f"{_rel(q)} ends at *Time = {ts[-1]:g} (*Step = {g['steps'][-1]}, its time step "
                             f"{step:g})")
        if short:
            out.append({"sequence": f"febio node log side {Path(home).name}", "values": [], "priority": 9,
                        "finding": (
                f"FEBIO'S LOG ENDS BEFORE THE PROBLEM'S t_end = {t_end:g} ({where}): " + "; ".join(short)
                + ": the run that wrote it stopped there, or its deck ends there, and a field read from its last "
                "block is the field at that time, not at t_end. Run the level to t_end (its log's last block at "
                "t_end) and write its files from that block.")})
    return out


def febio_deck_findings(work: Path) -> list[dict]:
    """The FEBio decks a side's levels ran, judged from their text and, the file given, the body force against the
    source of the problem its folder states (febio_deck_lint.body_force_findings, as at the deck's write and run).
    WHICH DECKS: THE ONES THE SIDE'S OWN LOGS NAME AS READ BY FEBio (_decks_the_levels_ran: FEBio's console line in
    each level's run log, or in the console couple_levels keeps of the level), each judged by the same check; where
    no log of the side names a deck on disk, the deck a script of the side's home names, else the newest, as before.
    Measured: a result held level decks whose body force lacks the minus and a test deck written later with the right
    force; the newest file was the test deck, no level had run it, and the hand-in audit named nothing, while each
    level's run log names the deck FEBio read.
    THE DECK IS READ AT THE SIDE'S HOME, ONE RULE FOR ANY NUMBER OF SIDES (_side_homes, the homes of a side's files):
    a side folder, and the result's own folder where it is a participant's, as a session of one problem prepared in
    its working directory leaves it (config.json, the deck and the dumps there). Until then the side folders alone
    were read, and one code's deck in its working directory was read at its write and run and not at the hand-in
    (measured on one deck whose force lacks the minus, beside its config.json and dump: silent in the working
    directory, named in side_A).
    THE DECKS A LEVEL'S LOG NAMES AS READ ARE THE RUN'S, WHATEVER ELSE IS ON DISK (development round 14): a log no side's
    folder owns is read in the result's own folder, a participant's or not. Until then a result with no field dump had no
    home, and its decks were judged at their write and run and at no hand-in. The newest deck, where no log names one, is
    still read at a side's home alone.
    A DECK THAT STATES ANOTHER PROBLEM IS A DEFECT OF THE RESULT (development round 14): where the levels ran decks whose
    data are not the problem's (the comparisons the lint makes with the deck's file given: force, loads, material, held
    boundary), the finding opens with that, and the hand-in reads NOT READY (_RESULT_TEXT). Measured: a run read its wrong
    modulus in ten replies, each led by the deck finding, and handed in.
    A 4C DECK HAS NO FINDING HERE: its check speaks at the deck's write and run, in check_input and in the ladder's
    step 2. Called as those call it (fourc_deck_lint.deck_judgement with the config.json beside the deck) on the 55
    4C decks of 111 recorded final folders, it names the nine level decks of three right one-code heat results by its
    text rules ("PROBLEMTYPE Thermo writes no scatra flux output ...", "3 entries in DESIGN LINE DIRICH CONDITIONS
    without `E: <id>`", "FUNCT1, FUNCT2 are defined and no entry lists them"); its two comparisons with the problem
    (the material, the domain load) name the four decks of one wrong result and no other.

    MEASURED on three coupled rounds with a FEBio elastic side: the participant writes its .feb at run
    time and rewrites it every iteration, so the deck that made the delivered field sits in the side
    directory, and its decisive defects were ones FEBio runs to NORMAL TERMINATION without a word --
    u_z held on 146 of the 1386 nodes of a plane-strain slab (a three-level result whose error did not
    decay), a held set with 1178 interior nodes and interface tables with half their entries (two
    fields that came out zero). The deck is the one a script in the side names, else the newest.
    Reads only the agent's own files; one finding per side, the defects listed as the lint names them.
    """
    from tools.febio_deck_lint import lint_deck, looks_like_deck      # noqa: PLC0415
    out: list[dict] = []
    work = Path(work)
    homes = _side_homes(work)
    ran = _decks_the_levels_ran(work, [*homes, work])
    by_log = {deck.resolve() for rows in ran.values() for deck, _logs in rows}

    def _rel(q) -> str:
        try:
            return str(Path(q).relative_to(work))
        except ValueError:
            return Path(q).name

    def _defects(deck) -> list:
        """The defects the one check names in a deck ([] where it names none or the file is no deck)."""
        try:
            txt = deck.read_text(errors="ignore")
        except OSError:
            return []
        if not looks_like_deck(txt):
            return []
        return lint_deck(txt, deck)                     # its folder holds the side's problem (body_force_findings)

    def _another_problem(deck, found) -> bool:
        """Whether a deck's defects set it against the problem: the ones named with the deck's file given alone."""
        return bool(set(found) - set(lint_deck(deck.read_text(errors="ignore"))))

    for side in dict.fromkeys([*homes, work]):
        if ran.get(side):
            # THE DECKS THIS SIDE'S LEVELS RAN, each judged by the one check; one finding, the decks in level order
            bad = [(deck, logs, found) for deck, logs in ran[side] for found in [_defects(deck)] if found]
            if not bad:
                continue
            logs = list(dict.fromkeys(_rel(lg) for _d, lgs, _f in bad for _k, lg in lgs))
            other = sum(_another_problem(deck, found) for deck, _lgs, found in bad)
            out.append({"sequence": f"febio deck {side.name}", "values": [], "priority": 7,
                        "finding": ("" if not other else f"YOUR FEBio DECK{'S STATE' if other > 1 else ' STATES'} "
                                    f"{_ANOTHER_PROBLEM}: ")
                        + _decks_ran_text([(_rel(deck), found) for deck, _lgs, found in bad], logs)})
            continue
        if side not in homes:
            continue
        decks = [q for q in side.glob("*.feb") if q.is_file()]
        if not decks:
            continue
        try:
            named = " ".join(q.read_text(errors="ignore")[:400000] for q in side.glob("*.py")
                             if ".replaced-" not in q.name and not _is_library(q))
        except OSError:
            named = ""
        pick = [q for q in decks if q.name in named] or decks
        deck = max(pick, key=lambda q: q.stat().st_mtime)
        if deck.resolve() in by_log:
            continue                                    # judged as a deck another home's logs name
        found = _defects(deck)
        if not found:
            continue
        out.append({"sequence": f"febio deck {side.name}", "values": [], "priority": 7, "finding": (
            f"THE FEBio DECK {_rel(deck)}, THE LAST ONE THIS SIDE HANDED TO FEBio, CARRIES {len(found)} DEFECT(S) "
            f"named from its text. FEBio runs some of these to NORMAL TERMINATION without a word, so the "
            f"field that came out of this deck is that deck's answer:" + _defects_listed(found)
            + "\nFix the script that writes the deck, run the ladder again, and read this check again.")})
    return out


def fourc_field_findings(work: Path) -> list[dict]:
    """THE FILES OF POINT VALUES AGAINST THE RUN'S OWN 4C FIELD: where a side's folder holds 4C's structure output of a
    level (catalogue_inputs.fourc_level_steps: its last step, the solved field), each file of point values the side hands
    in (catalogue_inputs.delivered_files) is read against that field at its points by the output's own cells, within the
    hand-in check's floor of each value (catalogue_inputs.fourc_field_reading); a file that departs beyond it is named,
    and where it holds the output's step 00000 within that floor, that it holds the initial state. One finding per
    family of files. Measured on the files of 4C runs against their own output read so: files read by a structured node
    index (4C writes one point per element corner) or with the reference cell's coordinates mistaken 1.19, 0.20 and 1.18
    to 1.24 relative; files read by the cells' shape functions 8.4e-12. The side folders, else the result's folder."""
    from core import catalogue_inputs as _CI
    work = Path(work)
    homes = _side_homes(work) or [work]
    try:
        sides = _CI.read_sides(work, homes)
    except Exception:                                       # noqa: BLE001
        return []
    out: list[dict] = []
    for s in sides:
        try:
            steps = _CI.fourc_level_steps(s)
        except Exception:                                   # noqa: BLE001
            continue
        if not steps:
            continue
        try:
            fams = _CI.delivered_files(s, work, len(sides), "field", sides)
        except Exception:                                   # noqa: BLE001
            continue
        for (kind, tag), by in sorted(fams.items()):
            bad, initial = [], []
            for k, p in sorted(by.items()):
                if k not in steps:
                    continue
                try:
                    rec = _CI.fourc_field_reading(s, k, p, kind, steps[k]["last"])
                except Exception:                           # noqa: BLE001
                    continue
                if rec.get("why") or not rec.get("departs"):
                    continue
                bad.append((k, Path(p), steps[k], rec))
                if steps[k]["first"] is not None:
                    try:
                        r0 = _CI.fourc_field_reading(s, k, p, kind, steps[k]["first"])
                    except Exception:                       # noqa: BLE001
                        r0 = {"why": "unread"}
                    if not r0.get("why") and not r0.get("departs"):
                        initial.append(Path(p).name)
            if not bad:
                continue

            def _rel(q) -> str:
                try:
                    return str(Path(q).relative_to(work))
                except ValueError:
                    return Path(q).name
            said = []
            for k, p, st, rec in bad:
                val, fl, w = rec.get("value"), rec.get("floor"), rec.get("worst") or {}
                said.append(f"{p.name} departs from the field of your 4C run's last step ({_rel(st['last'])}), read by "
                            f"its own cells at the same points, by " + (f"{val:.3g}" if val is not None else "an "
                                                                       "undefined amount")
                            + " (relative L2" + (", every point weighing the same" if rec.get("pointwise") else "")
                            + (f"; its floor {fl:.3g}" if fl is not None else "") + f"); at ("
                            + ", ".join(f"{c:.6g}" for c in w.get("at") or []) + f") its {w.get('column')} is "
                            f"{w.get('file_value', float('nan')):.6g} where the field is "
                            f"{w.get('field_value', float('nan')):.6g}")
            fam = f"{kind}_level<k>{'_' + tag if tag else ''}.csv"
            last = bad[-1][2]["step"]
            out.append({"sequence": f"4C field {s.name}, {fam}", "values": [], "priority": 12, "finding": (
                "THE FILES OF POINT VALUES DO NOT HOLD YOUR 4C FIELD: " + "; ".join(said)
                + (": the file does not hold your 4C field" if len(bad) == 1 else
                   ": these files do not hold your 4C field") + ". Read each value at its point from that output by "
                "the cell that holds it (its points are one per element corner, and the cells name them), and write "
                "the file again."
                + (f" {', '.join(initial)} hold{'s' if len(initial) == 1 else ''} the initial state: structure-00000 "
                   f"is the field before the first step, and the solved field is the last step (structure-"
                   f"{last:05d})." if initial else ""))})
    return out


def _side_dirs(work: Path) -> list:
    """Every participant folder under `work`, one or two levels down.

    ONE LEVEL WAS NOT ENOUGH. A run that kept its sides in work/coupled_run/side_A
    was audited as having no sides at all: the equation check found no config,
    said nothing, and a side whose interior was never solved went out unjudged.
    A folder counts when it holds a participant's own traffic (exports.json,
    imports.json or a field_level dump)."""
    out = []
    for d in sorted(set(list(work.glob("*/")) + list(work.glob("*/*/")))):
        if not d.is_dir() or d.name.startswith(".") or "simulation_outputs" in d.parts:
            continue
        if _is_participant_folder(d):
            out.append(d)
    # ONE SIDE PER NAME ACROSS PER-LEVEL FOLDERS (level_1/A, level_2/A, ...): the side is its finest level's folder,
    # and its levels are read through level_folders (measured: each level folder was read as a side of one level,
    # and the pair was labelled "B|B")
    keep, seen = [], {}
    for d in out:
        lf = level_folders(d)
        if lf:
            key = (str(d.parent.parent.resolve()), d.name)
            if key in seen:
                continue
            seen[key] = True
            keep.append(lf[max(lf)])
        else:
            keep.append(d)
    return keep


def _side_homes(work) -> list:
    """THE FOLDERS THAT ARE A SIDE'S HOME in the result's folder `work`, one rule for any number of sides: its side
    folders (_side_dirs), and `work` itself, last, where it is a participant's (_is_participant_folder: a result of
    one folder, as a session of one problem prepared in its working directory leaves it). The one list for the finder
    of a file's side folder (_home_of) and for a reader of what a side keeps at its home (its deck,
    febio_deck_findings): one code in its working directory is read as a side in its folder is."""
    work = Path(work)
    return list(_side_dirs(work)) + ([work] if _is_participant_folder(work) else [])


def _is_participant_folder(d) -> bool:
    """A participant's folder: it holds the participant's own traffic (exports.json, imports.json) or a field_level
    dump (_side_dirs' rule, one definition with _home_of)."""
    d = Path(d)
    return d.is_dir() and ((d / "exports.json").is_file() or (d / "imports.json").is_file()
                           or any(d.glob("field_level*.csv")))


_LEVEL_DIR = re.compile(r"(?i)^(?:level|lvl|l)[_\- ]?(\d+)$")


def level_folders(d) -> dict:
    """{level: folder} of a side kept in per-level folders (<root>/level_<k>/<side>), or {} when `d` is not one."""
    d = Path(d)
    if not _LEVEL_DIR.match(d.parent.name):
        return {}
    out = {}
    for lv in d.parent.parent.iterdir():
        m = _LEVEL_DIR.match(lv.name)
        if m and lv.is_dir() and (lv / d.name).is_dir():
            out[int(m.group(1))] = lv / d.name
    return out


def level_dump(folder, k):
    """The dump of level k in a side's folder: field_level<k>.csv, or in a per-level folder its one field_level
    file (a participant that numbers every run level 1)."""
    folder = Path(folder)
    lf = level_folders(folder)
    if not lf:
        q = folder / f"field_level{k}.csv"
        return q if q.is_file() else None
    if k in lf:
        q = lf[k] / f"field_level{k}.csv"
        if q.is_file():
            return q
        ones = sorted(lf[k].glob("field_level*.csv"))
        if len(ones) == 1:
            return ones[0]
    return None


# THE REMEDY NAMES THE HELD SET IN THE SIDE'S OWN CODE. Measured on a steady coupled round: a deal.II
# side held every dof inside its box (its hole 4 put them into boundary_values), and the remedy below
# named "the free-dof mask the solve inverts on" -- NGSolve's mechanism, which a deal.II program does
# not have; the cell spent 18 minutes on other causes. Each wording is the name the code's own served
# contract gives its held dofs; a side whose code its files do not show gets words of no code's.
_HELD_SET = {
    "dealii": ("the dofs boundary_values holds when the solve runs (hole 4 of the program fills it): a dof inside "
               "the box that it holds is never solved for"),
    "ngsolve": "the free-dof mask the solve inverts on (fes.FreeDofs(), or the BitArray handed to the solve)",
    "fenics": ("the dofs the dirichletbc entries of bcs hold: a dof inside the subdomain that one of them holds is "
               "never solved for"),
    "skfem": "the condensed set D: a dof inside the subdomain that is in D is never solved for",
    "kratos": "the nodes fixed before the solve: a node inside the subdomain that is fixed is never solved for",
}


def _held_set_words(side_dir: Path) -> str:
    """How the remedy names the dofs a side's solve holds, in the words of that side's own code."""
    try:
        from .participant_lint import _side_codes, _strip_strings_and_comments, looks_like_participant  # noqa: PLC0415
    except Exception:                                                                 # noqa: BLE001
        _side_codes = None
    codes: list = []
    if _side_codes is not None:
        files = sorted(q for q in Path(side_dir).glob("*.py") if not _is_library(q)) + sorted(Path(side_dir).glob("*.cc"))
        texts = []
        for q in files:
            try:
                texts.append(q.read_text(errors="ignore"))
            except OSError:
                continue
        # a participant script speaks for the side before a probe beside it
        for t in sorted(texts, key=lambda t: not looks_like_participant(t)):
            codes += [c for c in _side_codes(_strip_strings_and_comments(t)) if c not in codes]
    held = [c for c in codes if c in _HELD_SET]
    if len(held) == 1:
        return _HELD_SET[held[0]]
    return "the dofs the solve holds at given values: a dof inside the subdomain that it holds is never solved for"


def unsolved_interior_remedy(side_dir: Path) -> str:
    """What the solve check's finding of a side whose interior is exactly zero tells the side to look at (the
    remedy unsolved_field_findings gave, before the catalogue's solve check took over its finding)."""
    return ("Those dofs were never solved for, or were zeroed after the solve. The coupling still converges on "
            "such a side -- it hands back what it was given -- so neither the residual history nor the exchange "
            f"checks show it. Check {_held_set_words(side_dir)}; and check that the solve's result is what the "
            f"side exports.")


def _read_named_csv(p: Path):
    """(header names, rows of floats) of a dump; rows that do not parse are skipped."""
    import csv as _csv
    with Path(p).open() as fh:
        rd = _csv.reader(fh)
        hdr = [h.strip().lower() for h in (next(rd, None) or [])]
        rows = []
        for r in rd:
            try:
                v = [float(c) for c in r]
            except ValueError:
                continue
            if len(v) == len(hdr):
                rows.append(v)
    return hdr, rows


def _flux_out(k, n_out, t, dn, dt):
    """-(K grad u) . n_out with grad u = dn n_out + dt t: k one number (then -k dn) or a 2x2 K."""
    import numpy as np
    if not isinstance(k, list):
        return -float(k) * dn
    K = np.asarray(k, float)
    return -(float(n_out @ K @ n_out) * dn + float(n_out @ K @ t) * dt)


def _iface_bends(side_dir: Path) -> bool:
    """Whether the side's own interface dump (its highest level) bends: not one straight line."""
    import numpy as np
    files = sorted(side_dir.glob("interface_level*.csv"),
                   key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not files:
        return False
    try:
        hi, ri = _read_named_csv(files[-1])
    except (OSError, StopIteration):
        return False
    if not ({"x", "y"} <= set(hi)) or len(ri) < 3:
        return False
    I = np.asarray(ri, float)[:, [hi.index("x"), hi.index("y")]]
    legs, bad = _curve_legs(I)
    return legs is not None or bad is not None


_K_COMPONENT = re.compile(r"k_?(xx|xy|yx|yy|xz|yz|zx|zy|zz)", re.I)


def nonfinite_field_findings(work: Path, dirs=None, since=None, levels=None,
                             scan: bool = True) -> list[dict]:
    """A side's own field dump holding NaN or inf.

    INVISIBLE UNTIL NAMED. The equation check's reader drops a dump whose rebuild is
    NaN, and the audit then said "neither two or more of its own mesh dumps ... were
    found" of a side whose three dumps existed and were NaN at 90-97 % of their nodes;
    couple() called that level "CONVERGED -- THIS IS A RESULT" (measured: the side's
    bilinear form was assembled from the solution function instead of the trial
    function, an all-zero matrix, and its exports carried finite placeholders)."""
    out: list[dict] = []
    seen, folders = set(), []
    for d in list(dirs or []) + (_side_dirs(work) if scan else []):
        try:
            key = Path(d).resolve()
        except OSError:
            continue
        if key not in seen and Path(d).is_dir():
            seen.add(key)
            folders.append(Path(d))
    for d in folders:
        worst = None
        for p in sorted(d.glob("field_level*.csv")):
            m = re.fullmatch(r"field_level(\d+)\.csv", p.name)
            if not m or (levels is not None and int(m.group(1)) not in levels):
                continue
            try:
                _cut = _cutoff_for(d, since)
                if _cut is not None and p.stat().st_mtime < _cut:
                    continue
                n = bad = 0
                with p.open() as fh:
                    next(fh, None)
                    for line in fh:
                        parts = line.strip().split(",")
                        if len(parts) < 3:
                            continue
                        n += 1
                        try:
                            if not all(math.isfinite(float(v)) for v in parts[2:]):
                                bad += 1
                        except ValueError:
                            bad += 1
            except OSError:
                continue
            if n and bad and (worst is None or bad / n > worst[2] / worst[3]):
                worst = (int(m.group(1)), p.name, bad, n)
        if worst is None:
            continue
        try:
            name = str(d.relative_to(work))
        except ValueError:
            name = d.name
        lvl, fname, bad, n = worst
        out.append({"sequence": f"nonfinite field {name}", "values": [bad, n], "priority": 2,
                    "finding": (
            f"{name.upper()}'S FIELD IS NOT FINITE: its own {fname} holds NaN or inf at {bad} of "
            f"{n} nodes. Whatever it exported, the solve that produced this field failed -- a "
            f"singular or empty system (a form built from the solution instead of the trial "
            f"function assembles zero), a division by zero -- and nothing built on it is a "
            f"result. Run this side standalone and look at its field before coupling again.")})
    return out


_FLUX_COLUMNS = ("qn", "q", "flux", "normal_flux", "normal_fluxes", "q_n", "qn_out")


def nonfinite_interface_findings(work: Path, dirs=None, since=None, levels=None,
                                 scan: bool = True) -> list[dict]:
    """A side's own interface dump or exports.json holding NaN or inf, a flux column above all.

    MEASURED on a coupled round: two give-up screens led with NEAR-ZERO FIELD and its hint to
    check the source, while the side's interface_level<k>.csv held NaN in its flux column at
    every row (a Kratos mesh with flat tetrahedra returned NaN reactions with no message; the
    served export stop kept exports.json from being written; the field dump held the values the
    solve started from). Nothing read that column: nonfinite_field_findings reads field dumps
    only, and the exchange check needs both sides' exports. Named at the priority of a
    non-finite field, so it leads a near-zero or constant field that is the same failure."""
    out: list[dict] = []
    files: dict = {}
    for q in _interface_files(work):
        m = re.search(r"level_?(\d+)", q.name, re.I)
        if levels is not None and not (m and int(m.group(1)) in levels):
            continue
        # A FILE THE RUN DELIVERED IS NOT THE SIDE'S DUMP: its NaN may come from the step that sampled
        # it, and "run this side standalone" sent a run after a solve that was finite. It is named by
        # nonfinite_deliverable_findings, with what the side's own dump of that level says.
        if not _is_served_dump(q, work):
            continue
        if dirs is not None and not scan and q.parent not in [Path(d) for d in dirs]:
            continue
        files.setdefault(q.parent, []).append(q)
    for d in (list(dirs or []) + (_side_dirs(work) if scan else [])):
        files.setdefault(Path(d), [])
    for d, qs in files.items():
        worst, said = None, []
        for q in sorted(qs):
            try:
                _cut = _cutoff_for(d, since)
                if _cut is not None and q.stat().st_mtime < _cut:
                    continue
                hdr, rows = _read_named_csv(q)
            except (OSError, ValueError):
                continue
            for i, col in enumerate(hdr):
                if col in ("x", "y", "z") or not rows:
                    continue
                bad = sum(1 for r in rows if not math.isfinite(r[i]))
                if bad and (worst is None or (col in _FLUX_COLUMNS, bad / len(rows))
                            > (worst[1] in _FLUX_COLUMNS, worst[2] / worst[3])):
                    worst = (q.name, col, bad, len(rows))
        e = d / "exports.json"
        if e.is_file():
            try:
                _cut = _cutoff_for(d, since)
                ex = json.loads(e.read_text() or "{}") if (_cut is None or e.stat().st_mtime >= _cut) else {}
                for key in ("normal_fluxes", "values"):
                    vals = [v for v in _flat(ex.get(key) or []) if isinstance(v, (int, float))]
                    bad = sum(1 for v in vals if not math.isfinite(v))
                    if bad:
                        said.append(f"its exports.json in `{key}` at {bad} of {len(vals)} entries")
                        if worst is None:
                            worst = ("exports.json", key, bad, len(vals))
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if worst is None:
            continue
        fname, col, bad, n = worst
        if fname != "exports.json":
            said.insert(0, f"its own {fname} holds NaN or inf in column `{col}` at {bad} of {n} rows")
        try:
            name = str(d.relative_to(work))
        except ValueError:
            name = d.name
        who = "THE DELIVERED" if name in ("", ".") else f"{name.upper()}'S"
        flux = col in _FLUX_COLUMNS
        try:
            kratos = any("KratosMultiphysics" in p.read_text(errors="ignore")
                         for p in d.glob("*.py") if ".replaced-" not in p.name and not _is_library(p))
        except OSError:
            kratos = False
        out.append({"sequence": f"nonfinite interface {name}", "values": [bad, n], "priority": 2,
                    "finding": (
            f"{who} INTERFACE {'FLUX' if flux else 'VALUE'} IS NOT FINITE: "
            + "; ".join(said) + ". Whatever the other columns show -- a near-zero or constant "
            "field beside it is the same failure, not a small answer -- the side that wrote it did "
            f"not produce a usable interface {'flux' if flux else 'value'}, and nothing built on it is "
            "a result. "
            + ("Measured on this install: flat tetrahedra in a Kratos mesh give NaN fluxes with no "
               "message, and 'Error zero sum' leaves NaN too. " if kratos else "")
            + "Run this side standalone and read its own console before coupling again.")})
    return out


# THE FILES A RUN DELIVERS, NOT ONLY ITS PARTICIPANTS' DUMPS. Measured on a coupled run: both codes
# proven, three levels coupled, and every delivered solution_level<k>_A.csv held NaN at the same probe
# points. Its sampling script called griddata(method='linear'), which returns NaN at a probe outside the
# convex hull of the nodes it is given, and that side's mesh did not reach those probes; an independent
# reader refused the files. Nothing of ours had named it: nonfinite_field_findings reads the
# participants' own field_level<k>.csv dumps, which were finite; the delivered field files were read only
# by the self-convergence reader, which parses "nan" as a number, got a NaN difference between levels
# and dropped that sequence without a word; and the ladder counted each level's files as written.
_SERVED_DUMP = re.compile(r"^(?:field|interface)_level\d+\.csv$")


def _is_served_dump(q: Path, work: Path) -> bool:
    """A participant's own per-level dump: field_level<k>.csv or interface_level<k>.csv, no side
    token, in a participant's folder (the served contracts write them there). Every other per-level
    file is one the run delivered."""
    if not _SERVED_DUMP.match(q.name) or q.parent == work:
        return False
    d = q.parent
    try:
        return ((d / "exports.json").is_file() or (d / "imports.json").is_file()
                or (d / "config.json").is_file()
                or any(".replaced-" not in p.name for p in d.glob("participant*.py")))
    except OSError:
        return False


def _nonfinite_rows(q: Path):
    """(header, data rows, rows holding a NaN or inf, the columns holding one, the coordinate rows of
    those rows) of one CSV file; None when it cannot be read. A token that parses as a number and is
    not finite counts; other text is left to the checks that read names and headers."""
    try:
        lines = [ln for ln in q.read_text(errors="replace").splitlines() if ln.strip()]
    except OSError:
        return None
    if not lines:
        return None

    def _num(t):
        try:
            return float(t.strip().strip('"'))
        except ValueError:
            return None
    first = [c.strip().strip('"') for c in lines[0].split(",")]
    has_hdr = any(_num(c) is None for c in first)
    hdr = [c.lower() for c in first] if has_hdr else []
    body = lines[1:] if has_hdr else lines
    coord = [hdr.index(c) for c in ("x", "y", "z") if c in hdr]
    bad, cols, where = 0, [], []
    for ln in body:
        toks = ln.split(",")
        vals = [_num(t) for t in toks]
        hit = [i for i, v in enumerate(vals) if v is not None and not math.isfinite(v)]
        if not hit:
            continue
        bad += 1
        for i in hit:
            name = hdr[i] if i < len(hdr) else f"column {i + 1}"
            if name not in cols:
                cols.append(name)
        if len(coord) >= 2 and all(i < len(vals) and vals[i] is not None and math.isfinite(vals[i])
                                   for i in coord):
            where.append([vals[i] for i in coord])
    return hdr, len(body), bad, cols, where


def _side_folder(work: Path, side: str):
    """The participant folder of side `side`, when exactly one claims it (_claims_side, the catalogue's one rule: its
    problem file beside config.json, else its folder's name <s> or side_<s>, else the pairing by elimination; one
    problem, one side). Until batch 10Q
    any folder whose name ended in the side's letter after "_", "-" or "side" was the side's."""
    if not side:
        return None
    try:
        hits = [d for d in _side_dirs(work) if _claims_side(d, side, work)]
    except OSError:
        return None
    return hits[0] if len(hits) == 1 else None


def _nonfinite_where(work: Path, q: Path, level: int, side: str, role: str, where: list) -> str:
    """What the side's own dump of that level says about a delivered file's non-finite rows, in one
    measured sentence; '' when there is no dump to read."""
    d = _side_folder(work, side)
    dump = (d / f"{'interface' if role == 'interface' else 'field'}_level{level}.csv") if d else None
    if dump is None or not dump.is_file():
        return ""
    try:
        name = str(dump.relative_to(work))
    except ValueError:
        name = dump.name
    got = _nonfinite_rows(dump)
    if got is None:
        return ""
    hdr, n_nodes, bad_nodes, _c, _w = got
    if bad_nodes:
        return (f"{name}, that side's own dump of level {level}, holds NaN or inf at {bad_nodes} of "
                f"{n_nodes} rows too, so the side's solve made it (named on its own).")
    said = f"{name}, that side's own dump of level {level}, is finite, so the NaN came from the step that wrote this file"
    if role == "interface" or not where:
        return said + "."
    # WHERE THE NON-FINITE ROWS LIE, read by the dump's own DECLARED cells (cells_level<k>.json; core.declared_cells):
    # a row outside every own cell is a point the side's mesh does not reach; inside one, the side's field has a value
    # there, so the NaN did not come from the mesh's extent
    try:
        import numpy as np
        from core.declared_cells import CellsUndeclared, Elements, read_cells
        from core.catalogue_inputs import _digits as _dg
        dims = ["x", "y", "z"] if "z" in hdr else ["x", "y"]
        if len(where[0]) != len(dims) or not all(c in hdr for c in dims):
            return said + "."
        _h, rows = _read_named_csv(dump)
        nodes = np.array([[r[_h.index(c)] for c in dims] for r in rows], float)
        try:
            cells, deg = read_cells(dump, len(nodes), len(dims))
        except CellsUndeclared as exc:
            return said + f" (where its rows lie is not read: {exc})."
        cell, _R = Elements(nodes, cells, deg, _dg(Path(dump))).locate(np.array(where, float))
    except Exception:                                       # noqa: BLE001
        return said + "."
    n, n_far = len(cell), int(np.sum(cell < 0))
    parts = []
    if n_far:
        parts.append(f"{'all ' if n_far == n and n > 1 else ''}{n_far} of those {n} rows lie in no cell of that "
                     f"side's mesh (its declared cells), so the mesh does not reach them")
    if n - n_far:
        parts.append(f"{'all ' if n_far == 0 and n > 1 else ''}{n - n_far} of those {n} rows lie inside a cell of "
                     f"that side's mesh, where its field has a value, so their NaN did not come from the mesh's "
                     f"extent")
    return said + ": " + "; ".join(parts) + "."


def _nonfinite_deliverables(work: Path, levels=None) -> list[dict]:
    """Every per-level field or interface file the run wrote, other than its participants' own dumps,
    that holds a NaN or inf: file, level, side, counts and the columns."""
    out = []
    for q, kind, k, s in _level_files(work, "csv"):
        if levels is not None and k not in levels:
            continue
        role = _csv_role(q, kind)
        if role in ("history", "weights") or _is_served_dump(q, work):
            continue
        got = _nonfinite_rows(q)
        if not got or not got[2]:
            continue
        hdr, n, bad, cols, where = got
        try:
            rel = str(q.relative_to(work))
        except ValueError:
            rel = q.name
        out.append({"path": q, "rel": rel, "level": k, "side": s,
                    "role": "interface" if role == "interface" else "field",
                    "rows": n, "bad": bad, "cols": cols, "where": where})
    return out


def nonfinite_deliverable_findings(work: Path, levels=None) -> list[dict]:
    """A per-level field or interface file the run delivered holding NaN or inf, named file by file
    with its count, and with what that side's own dump of the level says about where it came from."""
    bad = _nonfinite_deliverables(work, levels=levels)
    if not bad:
        return []
    listed = "; ".join(f"{t['rel']} at {t['bad']} of {t['rows']} rows (column {', '.join(t['cols'][:3])})"
                       for t in bad[:6]) + (f"; and {len(bad) - 6} more file(s)" if len(bad) > 6 else "")
    cause = ""
    for t in bad:
        cause = _nonfinite_where(work, t["path"], t["level"], t["side"], t["role"], t["where"])
        if cause:
            cause = f" Of {t['rel']}: {cause}"
            break
    again = (" Write each file again so that no value is NaN or inf, each value " + _own_cell_read(work) + ". "
             + _own_cell_script(work) + " " + _EDGE_AND_GAP)
    return [{"sequence": "nonfinite deliverable", "values": [float(len(bad)), float(sum(t['bad'] for t in bad))],
             "priority": 3, "finding": (
        f"A PER-LEVEL FILE YOU WROTE HOLDS NaN OR inf: {listed}. A reader of the result cannot read such a file."
        + cause + again)}]


def _k_as_matrix(k):
    """[[kxx, kxy], [kyx, kyy]] as floats when a config's k is a 2x2 matrix, nested one row per coordinate (the problem
    file's form); None for anything else (four numbers in one row, and the components under kxx .. kyy, are read by
    no check: batch 10M/10O, 12 Nov 2026, one name and one form per datum)."""
    if not isinstance(k, (list, tuple)):
        return None
    if len(k) == 2 and all(isinstance(r, (list, tuple)) and len(r) == 2 for r in k):
        flat = [k[0][0], k[0][1], k[1][0], k[1][1]]
    else:
        return None
    try:
        v = [float(x) for x in flat]
    except (TypeError, ValueError):
        return None
    if isinstance(flat[0], bool) or not all(math.isfinite(x) for x in v):
        return None
    return [[v[0], v[1]], [v[2], v[3]]]


def _k_text(k) -> str:
    return (f"[[{k[0][0]:g}, {k[0][1]:g}], [{k[1][0]:g}, {k[1][1]:g}]]" if isinstance(k, list)
            else f"{float(k):g}")


def _dumps_are_3d(d: Path) -> bool:
    """True when a side's own dumps carry a z coordinate that varies, or its config states a
    z extent or nz: the side is three-dimensional. The equation, own-field flux, outer-boundary
    and stated-data checks read a field on a 2-D box and do not judge such a side.

    MEASURED on a correct 3-D result set (the served Kratos 3-D contract on both sides, coupled
    Dirichlet-Neumann to 1e-11): the equation check asked each side for "the subdomain box (x0,
    x1, y0, y1)", and with one stated it ran its 2-D stencil on the 3-D dumps; the own-field flux
    check did the same and said the two fields do not carry opposite fluxes."""
    files = [Path(d) / "config.json"] + [q for pat in ("field_level*.csv", "interface_level*.csv")
                                          for q in sorted(Path(d).glob(pat))[:2]]
    try:
        stamp = (str(Path(d).resolve()), tuple((q.name, q.stat().st_mtime) for q in files if q.is_file()))
    except OSError:
        stamp = None
    if stamp is not None and stamp in _THREE_D_SEEN:
        return _THREE_D_SEEN[stamp]
    found = _dumps_are_3d_uncached(d)
    if stamp is not None:
        _THREE_D_SEEN[stamp] = found
    return found


_THREE_D_SEEN: dict = {}


def _dumps_are_3d_uncached(d: Path) -> bool:
    try:
        cfg = json.loads((Path(d) / "config.json").read_text() or "{}")
        if isinstance(cfg, dict) and any(k in cfg for k in ("nz", "z0", "z1")):
            return True
    except (OSError, ValueError):
        pass
    for pat in ("field_level*.csv", "interface_level*.csv"):
        for q in sorted(Path(d).glob(pat))[:2]:
            try:
                with q.open() as fh:
                    hdr = [h.strip().lower() for h in (fh.readline() or "").split(",")]
                    if "z" not in hdr:
                        continue
                    iz, first = hdr.index("z"), None
                    for i, line in enumerate(fh):
                        parts = line.split(",")
                        try:
                            z = float(parts[iz])
                        except (IndexError, ValueError):
                            continue
                        if first is None:
                            first = z
                        elif abs(z - first) > _ctol(None, 0.0, [z, first]):
                            return True
                        # (no line limit: until 7 Nov 2026 the read stopped at line 20000, a number of its own, so a 3-D
                        # dump with more than 20000 nodes per z layer read as 2-D; measured on 311 recorded dumps with a
                        # z column, z first changes by line 957, and the largest, 42026 lines, reads in 0.01 s)
            except OSError:
                continue
    return False


def _not_judged_in_3d(side: str, what: str) -> str:
    """The one sentence a 3-D side gets from a check that reads a 2-D box."""
    return (f"SIDE {side}'S {what} WAS NOT JUDGED IN 3-D: its dumps carry a z coordinate, and this "
            f"check reads the field on a 2-D box (x and y only), so it does not judge this side; "
            f"no key in a config.json changes that.")


# A FLUID SIDE IS NOT A HEAT OR AN ELASTIC SIDE. Measured on a fluid-structure round: the equation and
# outer-boundary checks asked a fluid side for "the coefficient k ... and source_expr", "lam and mu"
# and the one value its outer edges hold -- data a flow does not have -- in couple() and in every
# give-up screen. No check here judges a flow, and the text did not say so.
_FLOW_WORDS = re.compile(r"\b(?:navier|stokes)\b", re.I)


def _fluid_side(d: Path) -> str:
    """What shows that the side in `d` solves a flow, or '': its exports carry the traction a flow
    exerts on a structure, or its participant script names Navier-Stokes / Stokes or solves on a
    mixed space with a pressure."""
    try:
        e = json.loads((Path(d) / "exports.json").read_text() or "{}")
        if isinstance(e, dict) and str(e.get("field_name") or "").startswith("traction_on_structure"):
            return "its exports.json carries field_name 'traction_on_structure', a flow's load on a structure"
    except Exception:                                        # noqa: BLE001
        pass
    for q in sorted(Path(d).glob("participant*.py")):
        if _is_backup(q) or ".replaced-" in q.name:
            continue
        try:
            t = q.read_text(errors="ignore")
        except OSError:
            continue
        if _FLOW_WORDS.search(t) or ("mixed_element" in t and re.search(r"\bpressure\b", t, re.I)):
            return f"{q.name} solves a flow"
    return ""


def _not_judged_as_fluid(lead: str, why: str, check: str) -> str:
    """The one sentence a fluid side gets from a check that judges a heat or an elastic field."""
    return (f"{lead}: it is a fluid side ({why}), and this check judges {check}, so it does not "
            f"judge this side; no key in its config.json changes that.")


def _is_dsmc_side(d: Path) -> bool:
    """True when the side in `d` is a DSMC side: its participant drives SPARTA (a deck with surface
    commands, or the binary), or SPARTA's log is there. Such a side has no finite element field,
    so the checks that ask for one -- its equation, its outer edges -- do not apply to it (measured:
    a SPARTA side was asked to state a conductivity, a source, a box and an outer value)."""
    try:
        if (Path(d) / "log.sparta").is_file():
            return True
        for q in Path(d).glob("participant*.py"):
            if _is_backup(q) or ".replaced-" in q.name:
                continue
            if re.search(r"\bsurf_collide\b|\bread_surf\b|\bspa_(?:serial|mpi)\b",
                         q.read_text(errors="ignore")):
                return True
    except OSError:
        return False
    return False


def _exchanges_a_vector(d: Path) -> bool:
    """A side whose own traffic is a vector per point: exports.json values of two or three
    numbers each, or a field dump whose header names ux and uy."""
    try:
        v = (json.loads((d / "exports.json").read_text() or "{}").get("values") or [None])[0]
        if isinstance(v, (list, tuple)) and len(v) in (2, 3):
            return True
    except Exception:                                        # noqa: BLE001
        pass
    for f in sorted(d.glob("field_level*.csv"))[:1]:
        try:
            with f.open() as fh:
                head = fh.readline().lower().replace(" ", "").strip().split(",")
        except OSError:
            continue
        if "ux" in head and "uy" in head:
            return True
    return False


# ── A COEFFICIENT UNDER A NAME NOTHING READS ─────────────────────────────────────────────
# MEASURED: a side whose config.json stated its reaction coefficient as "c" solved with no
# reaction at every level. Its script read "reaction" with a default of 0, this audit read it
# the same way, so the field satisfied the equation both of them assumed, and the ladder read
# VERIFIED over a different problem. A key nothing reads is therefore named, with the key the
# side's script and these checks read for that coefficient.
_PHYSICS_KEYS = ("k", "reaction", "source_expr", "source_T", "source_ux", "source_uy",
                 "lam", "mu", "E", "nu", "beta")
_KEY_SYNONYMS = {
    "reaction": ("c", "react", "reaction_coef", "reaction_coeff", "reaction_coefficient", "c_react",
                 "creact", "c_reaction", "kr", "k_r", "lin_reaction", "sigma"),
    "k": ("kappa", "conductivity", "diffusivity", "diff", "cond", "k_cond", "kk", "lambda_th",
          "diffusion", "diffusion_coefficient", "thermal_conductivity"),
    "source_expr": ("f", "source", "source_term", "rhs", "forcing", "f_expr", "source_function", "src",
                    "source_f", "f_src", "f_expression", "source_expression"),
    "source_T": ("f_t", "source_temp", "heat_source", "q_t"),
    "lam": ("lambda", "lmbda", "lame_lambda", "lame1"),
    "mu": ("lame_mu", "shear_modulus", "lame2"),
    "E": ("young", "youngs_modulus", "e_mod", "emod"),
    "nu": ("poisson", "poisson_ratio"),
    "beta": ("thermal_expansion", "alpha_t", "beta_t"),
}
# the keys openPASO's own checks and the multi-level call read from a side's config.json: a key of
# these is read whatever the side's script does with it
_OPENPASO_READ_KEYS = frozenset({
    "level", "nx", "ny", "nz", "side", "role", "partner", "x0", "x1", "y0", "y1", "z0", "z1",
    "k", "reaction", "source_expr", "source_T", "outer", "iface", "iface_axis",
    "lam", "mu", "E", "nu", "beta", "source_ux", "source_uy",
    "dt", "n_steps", "t_end", "fourc_bin", "fourc_ld",
    # read by the catalogue's readers: the element degree, the boundary data of a vector or a named field, and the
    # terms a problem file states that the weak form does not cover (each datum under its one name, PROBLEM_FILE_v1
    # section 3c; batch 10M/10O, 12 Nov 2026: lambda, lmbda, source, velocity, kxx .. kyy, udx, udy, UX_outer,
    # UY_outer, ux_outer, uy_outer, full_outer_dirichlet, outer_expr and nt are read by no check)
    "degree", "u_outer", "T_outer", "other_terms",
    # the tolerance the run declares for its linear solve and the test it is of (the backward error is judged against
    # it only for tools.vv_standards.SOLVER_TEST) and the points its interface file is written at
    "solver_tol", "solver_test", "interface_points",
    # the declared discretisation and equation the catalogue's convergence and weak-form checks read: the element and
    # the time integrator (formal order), the equation and its coefficients, the time steps, the domain of a disk or a
    # union of regions, a weak imposition of the boundary data, the declared names of exported components
    "element", "time_scheme", "dt_over_h", "theta", "equation", "rhoc", "b", "a_u", "alpha", "D",
    "viscosity", "g0", "g1", "t1", "center", "radius", "regions", "boundary", "source_uz", "dirichlet",
    "interface_legs", "print_digits", "coupling_tol",
    # the interface a side declares in the format of its boundary (decision C1: segments and arcs, planar faces)
    "interface",
    # the problem file's time interval, initial data and a clamped plate's normal-derivative data (PROBLEM_FILE_v1)
    "t0", "initial", "dn_outer",
    # the pressure's gauge a Stokes or Navier-Stokes problem file states, and a stated regularity of the solution, which
    # caps the formal orders the convergence check reads (batch 10, 10K: catalogue_inputs.pressure_gauge, vv_standards.
    # formal_order_of)
    "pressure_gauge", "regularity"})


def _config_read_keys(src: str) -> set:
    """The config keys a script reads: d["key"], d.get("key"), "key" in d, the ("NAME", "key")
    pairs of a read loop, and the quoted names of a tuple or list a read loop runs over. A
    string a script passes for another purpose (a UFL constant's name="c") is none of these."""
    keys = set(re.findall(r"""\[\s*["']([A-Za-z_]\w*)["']\s*\]""", src))
    keys |= set(re.findall(r"""\.(?:get|pop|setdefault)\(\s*["']([A-Za-z_]\w*)["']""", src))
    keys |= set(re.findall(r"""["']([A-Za-z_]\w*)["']\s+(?:not\s+)?in\s+[A-Za-z_]""", src))
    keys |= set(re.findall(r"""\(\s*["'][A-Za-z_]\w*["']\s*,\s*["']([A-Za-z_]\w*)["']\s*\)""", src))
    for grp in re.findall(r"""[\(\[]((?:\s*["'][A-Za-z_]\w*["']\s*,)+\s*["'][A-Za-z_]\w*["']\s*,?\s*)[\)\]]""",
                          src):
        keys |= set(re.findall(r"""["']([A-Za-z_]\w*)["']""", grp))
    return keys


_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")


def _value_held_in(value, src: str) -> bool:
    """True when every number a stated value carries is a numeric literal of the side's own code: the
    number itself, or each number of an expression. A value with no number in it is not held."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        nums = [float(value)]
    elif isinstance(value, str):
        nums = [float(t) for t in _NUMBER.findall(value)]
    else:
        return False
    if not nums:
        return False
    lits = set()
    for t in _NUMBER.findall(src):
        try:
            lits.add(float(t))
        except ValueError:
            continue
    return all(any(abs(n - l) <= _RF0 * max(abs(n), abs(l)) for l in lits) for n in nums)


def _side_sources(d: Path) -> str:
    """The Python a side runs: its scripts, backups left aside excluded."""
    out = []
    for q in sorted(Path(d).glob("*.py")):
        if ".replaced-" in q.name or _is_backup(q):
            continue
        try:
            out.append(q.read_text(errors="ignore"))
        except OSError:
            continue
    return "\n".join(out)


def _physics_key_for(name: str, cfg: dict) -> str | None:
    """The coefficient key a config key's name stands for, or None: the key itself in another
    case, or a synonym the table lists ("c" for "reaction"). (Until 7 Nov 2026 also "a near spelling of one", by
    difflib's similarity ratio 0.8, a number of its own: a misspelled key is now one nothing reads, and no finding.)"""
    low = str(name).lower()
    for key in _PHYSICS_KEYS:
        if key.lower() == low:
            return key
    if low == "alpha":                          # an expansion coefficient beside elastic data, else a reaction
        return "beta" if any(k in cfg for k in ("lam", "mu", "E")) else "reaction"
    for key, syns in _KEY_SYNONYMS.items():
        if low in syns:
            return key
    return None


def _script_default(src: str, key: str) -> str | None:
    """The default a script reads `key` with (d.get("key", <default>)), as written, or None."""
    m = re.search(r"""\.get\(\s*["']""" + re.escape(key) + r"""["']\s*,\s*([^)]{1,40})\)""", src)
    return m.group(1).strip() if m else None


def unread_config_key_findings(work: Path, dirs=None) -> list[dict]:
    """A coefficient a side's config.json states under a key nothing reads, while the key that
    is read for that coefficient is not stated: the solve and every check of openPASO then took the
    script's default for it (see _PHYSICS_KEYS above for why this is named, not guessed at)."""
    out = []
    for d in (list(dirs) if dirs is not None else _side_dirs(Path(work))):
        d = Path(d)
        try:
            cfg = json.loads((d / "config.json").read_text() or "{}")
        except Exception:                                    # noqa: BLE001
            continue
        if not isinstance(cfg, dict) or not cfg:
            continue
        src = _side_sources(d)
        if not src:
            continue
        read = _config_read_keys(src)
        for name, value in cfg.items():
            if name in read or name in _OPENPASO_READ_KEYS:
                continue
            key = _physics_key_for(name, cfg)
            if key is None or key in cfg:
                continue
            # A SIDE THAT READS NEITHER NAME AND HOLDS THE STATED VALUE IN ITS OWN CODE used that value:
            # the key is a note beside it. Measured: a right result whose script set K = 200.0 and wrote
            # its source polynomial out, beside a config.json stating "conductivity": 200.0 and the same
            # polynomial as "source_term", was named here. A side that reads the key this coefficient is
            # read under took that key's default instead, and is named whatever its code holds.
            if key not in read and _value_held_in(value, src):
                continue
            shown = json.dumps(value)[:60]
            dflt = _script_default(src, key)
            used = (f"so its script used its default, {dflt}," if dflt is not None else
                    "so its script used whatever its own code holds for it,")
            out.append({"sequence": f"config key {d.name}.{name}", "values": [], "priority": 5,
                        "finding": (
                f"SIDE {d.name}'S config.json STATES \"{name}\" = {shown}, AND NOTHING ON THAT SIDE READS "
                f"THAT KEY: the key read for this coefficient is \"{key}\", which config.json does not "
                f"state -- {used} and openPASO's equation check read \"{key}\" the same way. Rename the key to "
                f"\"{key}\" (or state \"{key}\": {shown}) in {d.name}/config.json and couple again: a "
                f"coefficient under a name nothing reads is a different problem, solved cleanly and "
                f"checked against itself.")})
    return out


def _side_operators(work: Path) -> dict:
    """Each side's operator, as that side's OWN config.json states it.

    The served contracts read ./config.json for the level keys and carry the
    subdomain's box, coefficient, reaction and source in the same file, so the
    operator is already on disk next to the participant that solved it. Nothing
    here comes from a task file or a key: it is the agent's own statement of
    the problem it implemented, which is what its own field can be judged
    against.
    """
    out = {}
    cfgs = sorted(work.glob("*/config.json"))
    # A SINGLE-CODE RESULT IS ITS OWN ONE SIDE: its problem file beside its field dumps in its own folder
    if (work / "config.json").is_file() and any(work.glob("field_level*.csv")) and \
            not any(d.glob("field_level*.csv") for d in _side_dirs(work)):
        cfgs.insert(0, work / "config.json")
    # A SIDE ONE FOLDER DEEPER IS STILL A SIDE (see _side_dirs): a run that kept
    # its participants in work/coupled_run/side_A had no side here at all.
    cfgs += [d / "config.json" for d in _side_dirs(work)
             if d.parent.resolve() != work.resolve() and (d / "config.json").is_file()]
    for cfg_path in cfgs:
        try:
            cfg = json.loads(cfg_path.read_text() or "{}")
        except Exception:                                    # noqa: BLE001
            continue
        if not isinstance(cfg, dict):
            continue
        side = cfg_path.parent.name
        if side in out:
            side = str(cfg_path.parent.relative_to(work))
        out[side] = operator_of(cfg, cfg_path.parent)
    return out


def operator_of(cfg: dict, folder: Path) -> dict:
    """The operator a problem file states (config.json's keys), as every check reads it: one reader for a single-code
    result and for each side of a multi-code one. `folder` is where the result's own files are (its dumps, script)."""
    cfg_path = Path(folder) / "config.json"
    missing = [k for k in ("x0", "x1", "y0", "y1", "k") if k not in cfg]
    # A FLOW BY ITS DECLARED EQUATION (7 Nov 2026: no word in a script decides a check; until then a script naming
    # Navier-Stokes or Stokes, or a mixed space with a pressure, made a side a flow)
    _eq = str(cfg.get("equation") or "").strip().lower().replace("-", "_").replace(" ", "_")
    entry = {"dir": cfg_path.parent, "missing": missing,
             "three_d": _dumps_are_3d(cfg_path.parent),
             "fluid": (f"its config.json declares the equation {_eq!r}" if _eq in ("stokes", "navier_stokes") else ""),
             "dsmc": _is_dsmc_side(cfg_path.parent)}
    # THE BOX DOES NOT DEPEND ON THE CONDUCTIVITY. It was read only when k
    # was present too, so an elastic side -- which states lam and mu, or E
    # and nu, and no k -- had no box and its displacement was never judged.
    if all(_k in cfg for _k in ("x0", "x1", "y0", "y1")):
        try:
            entry["box"] = [(float(cfg["x0"]), float(cfg["x1"])),
                            (float(cfg["y0"]), float(cfg["y1"]))]
        except (TypeError, ValueError):
            pass
    # THE COEFFICIENT DOES NOT DEPEND ON THE BOX either: the outward conormal flux of a side's own field needs
    # its coefficient and its field, not a box (measured: a side stating k without a box was told its flux check
    # needs "each side's coefficient in its config.json"). A 2x2 k IS ONE COEFFICIENT. The served contracts read
    # config.json's k as [[kxx, kxy], [kyx, kyy]], and this reader asked for a number: every such side went unjudged
    # (measured on a coupled round -- a side solving with K[0][0] alone passed with nothing said). The matrix is
    # stated under its one name, nested one row per coordinate (12 Nov 2026: its components under kxx .. kyy, and
    # four numbers in one row, are read by no check).
    if "k" in cfg:
        try:
            _kt = _k_as_matrix(cfg["k"])
            entry["k"] = _kt if _kt is not None else float(cfg["k"])
            entry["k_tensor"] = _kt is not None
        except (TypeError, ValueError):
            entry.pop("k", None)
    if not missing:
        try:
            if "box" not in entry or "k" not in entry:
                raise ValueError("box")
            entry["reaction"] = float(cfg.get("reaction") or 0.0)
            # A KEY THE CHECK DEFAULTED IS SAID WITH THE VERDICT, and so is a stated key nothing
            # reads that may hold it (see unread_config_key_findings).
            if cfg.get("reaction") in (None, ""):
                entry["defaulted"] = ["reaction (config.json does not state it; taken as 0)"]
                _alias = [n for n in cfg if n not in _OPENPASO_READ_KEYS
                          and _physics_key_for(n, cfg) == "reaction"]
                if _alias:
                    entry["defaulted"][0] = (f"reaction (config.json does not state it; taken as 0, while "
                                             f"it states {', '.join(repr(n) for n in _alias)})")
        except (TypeError, ValueError):
            entry["missing"] = ["a numeric x0, x1, y0, y1 and k"]
    # EVERY TERM THE WEAK-FORM ENGINE JUDGES IS READ FOR THE PRINTED EQUATION (B4, development round 3, 18 Nov 2026;
    # pde_consistency's scalar forms read k, b and reaction, a transient side's theta step rhoc as well): the advection
    # velocity b as stated, and for a transient side (config.json "t_end") the capacity rhoc, which the engine takes as
    # 1 where none is stated. Until then the equation a verdict printed was "-div(k grad u) + c u = f" for a side whose
    # b the check read and judged (DU2 s2 handed in citing the missing term as the check's error, while the correct
    # runs passed the same check under the same misprint).
    _regs = [r for r in (cfg.get("regions") or []) if isinstance(r, dict)] if isinstance(cfg.get("regions"), list) else []
    if cfg.get("b") is not None:
        entry["b_text"] = _datum_text(cfg["b"])
    elif any(r.get("b") is not None for r in _regs):
        entry["b_text"] = "the b each region states"
    if cfg.get("t_end") not in (None, "", 0, False):
        entry["transient"] = True
        if cfg.get("rhoc") is not None:
            entry["rhoc_text"] = _datum_text(cfg["rhoc"])
        elif any(r.get("rhoc") is not None for r in _regs):
            entry["rhoc_text"] = "rhoc"
        else:
            entry.setdefault("defaulted", []).append("rhoc (config.json does not state it; taken as 1)")
    try:
        entry["solver_tol"] = (float(cfg["solver_tol"]) if cfg.get("solver_tol") not in (None, "") else None)
    except (TypeError, ValueError):
        entry["solver_tol"] = None
    # the test that tolerance is of (config.json "solver_test"): a bound on the backward error only for
    # core.coupling_driver.SOLVER_TEST (||b - A u||_2 <= solver_tol ||b||_2, the unpreconditioned relative 2-norm
    # residual of the system on the dofs no condition holds, with the held values moved to its right-hand side, from a
    # zero guess there; a test on a system that keeps the held dofs as rows is another test)
    entry["solver_test"] = (str(cfg["solver_test"]).strip().lower() if cfg.get("solver_test") not in (None, "")
                            else None)
    entry["iface"] = str(cfg.get("iface") or "").strip().lower()
    entry["iface_axis"] = str(cfg.get("iface_axis") or "").strip().lower()[:1]
    if "outer" in cfg:
        try:
            entry["outer"] = float(cfg["outer"])
        except (TypeError, ValueError):
            pass
    # A THERMO-MECHANICAL SIDE STATES ITS HEAT SOURCE AS source_T. The
    # served thermo-elastic contracts read x0..y1, k and source_T (plus
    # the mechanical data) from config.json, not source_expr, so this
    # check judged NOTHING on any side of a whole coupled round while
    # its "not checked" note -- filtered out of the ladder reply -- named
    # a key those contracts never used. The temperature equation of such
    # a side is exactly -div(k grad T) = f_T, so source_T IS the operator's
    # source and the field to judge is the T column.
    src = str(cfg.get("source_expr") or cfg.get("source_T") or "").strip()
    entry["source"] = src.replace("^", "**")
    # THE MOMENTUM EQUATION OF A THERMO-ELASTIC SIDE is stated by the same
    # file: lam, mu, beta and the two body-force components. Read here so
    # the displacement is judged as the temperature is (see
    # _catalogue_momentum_finding); a side without them is told so, not guessed at.
    _lm = None
    # the Lame lambda under its one name, lam (12 Nov 2026: lambda and lmbda are read by no check, and the audit names
    # them as keys nothing reads)
    _lam_key = "lam" if "lam" in cfg else None
    try:
        if _lam_key and "mu" in cfg:
            _lm = (float(cfg[_lam_key]), float(cfg["mu"]))
        elif "E" in cfg and "nu" in cfg:
            # the elastic contracts accept E and nu as well; plane strain uses
            # the three-dimensional Lame constants
            _E, _nu = float(cfg["E"]), float(cfg["nu"])
            _lm = (_E * _nu / ((1.0 + _nu) * (1.0 - 2.0 * _nu)), _E / (2.0 * (1.0 + _nu)))
    except (TypeError, ValueError, ZeroDivisionError):
        _lm = None
    if _lm is not None:
        try:
            entry["elastic"] = {
                "lam": _lm[0], "mu": _lm[1],
                "beta": float(cfg.get("beta") or 0.0),
                # a thermo-elastic side (it states a heat source) whose beta is not stated
                "beta_defaulted": (cfg.get("beta") in (None, "") and cfg.get("source_T") is not None),
                "fx": (None if cfg.get("source_ux") is None
                       else str(cfg["source_ux"]).strip().replace("^", "**")),
                "fy": (None if cfg.get("source_uy") is None
                       else str(cfg["source_uy"]).strip().replace("^", "**"))}
        except (TypeError, ValueError):
            pass
    entry["field"] = ("T" if not cfg.get("source_expr") and cfg.get("source_T") else None)
    if not src and "elastic" not in entry:
        entry["missing"] = entry["missing"] + ["source_expr (or source_T for the temperature equation)"]
        entry["vector"] = _exchanges_a_vector(cfg_path.parent)
    # AN ISOTHERMAL ELASTIC SIDE HAS NO SCALAR EQUATION TO STATE: it is
    # judged by the momentum check alone, and asking it for a conductivity
    # and a scalar source would send it after keys its problem does not have.
    entry["scalar_na"] = "elastic" in entry and not src
    return entry


def _cutoff_for(side_dir, since):
    """The age below which a side's dump is the last run's: a number for every side,
    or a mapping from a side's folder to its own cutoff (see couple_levels: a dump
    is current when it is newer than the participant script and config that wrote
    it, so a level coupled in an earlier call of the same setup still counts)."""
    if isinstance(since, dict):
        try:
            return since.get(str(Path(side_dir).resolve()))
        except OSError:
            return None
    return since


def _dump_level_sets(side_dir: Path, box: list, kind: str = "scalar", field: str | None = None,
                     since: float | None = None) -> dict:
    """{level: rows at the side's OWN mesh nodes} from its mesh dumps, for the equation check,
    which integrates each level on its own field (pde_consistency: a reconstruction of the
    level's own rows, refining with the level). They were resampled to the cell midpoints of a
    uniform grid over `box` while that check needed a midpoint grid; it no longer does, and the
    resampling put an interpolation of its own between the solver's field and the check.

    `kind` "scalar" gives rows (x, y, u) -- the column named `field` (e.g. "T"), else "u", else
    the only value column; "vector" gives (x, y, T, ux, uy) with T = 0 when the dump carries
    none. The rows in the dump's own order (its declared cells index them, _dump_cells); a dump holding a
    non-finite value is left out (its own finding names it). Dumps older than `since` are the
    last run's and are skipped. `box` is the side's: a node outside it is refused by the check."""
    try:
        import numpy as np
    except Exception:                                        # noqa: BLE001
        return {}
    out: dict = {}
    since = _cutoff_for(side_dir, since)
    for p in sorted(Path(side_dir).glob("field_level*.csv")):
        m = re.fullmatch(r"field_level(\d+)\.csv", p.name)
        if not m:
            continue
        try:
            if since is not None and p.stat().st_mtime < since:
                continue
            with p.open() as fh:
                rdr = _csv.reader(fh)
                head = [h.strip().lower() for h in next(rdr, [])]
                rows = []
                for r in rdr:
                    try:
                        rows.append([float(c) for c in r])
                    except ValueError:
                        continue
        except (OSError, StopIteration):
            continue
        # a dump is read when it holds rows of numbers of one width; which of its rows form cells is what its
        # cells_level<k>.json declares (until 7 Nov 2026 a dump of fewer than 8 rows was skipped, a number of its own;
        # these levels decide no verdict: a measured cause and the notes of a side not judged)
        if not rows or any(len(r) != len(rows[0]) for r in rows):
            continue
        a = np.asarray(rows, float)
        ncol = a.shape[1]
        def col(*names):
            for nm in names:
                if nm and nm.lower() in head:
                    return head.index(nm.lower())
            return None
        if kind == "scalar":
            c = col(field, "u") if field else col("u")
            if c is None and ncol == 3:
                c = 2
            if c is None:
                continue
            cols = [c]
        else:
            cx, cy = col("ux", "u_x"), col("uy", "u_y")
            if (cx is None or cy is None) and ncol == 4:
                cx, cy = 2, 3
            if cx is None or cy is None:
                continue
            cols = [col("t"), cx, cy]
        vals = [a[:, c] if c is not None else np.zeros(len(a)) for c in cols]
        if not all(np.isfinite(v).all() for v in vals):
            continue                         # a non-finite field is named by its own finding
        pts = np.column_stack([a[:, 0], a[:, 1]] + vals)
        out[int(m.group(1))] = [tuple(float(z) for z in r) for r in pts]
    return out


def _dump_cells(side_dir: Path, levels) -> dict:
    """{level: (cells, degree)} the side's dumps of `levels` DECLARE (cells_level<k>.json; core.declared_cells), the
    levels that declare none left out (the checks then do not judge them)."""
    from core.declared_cells import CellsUndeclared, read_cells
    out: dict = {}
    for k in levels:
        p = Path(side_dir) / f"field_level{k}.csv"
        try:
            hdr, rows = _read_named_csv(p)
            dim = 3 if "z" in hdr else 2
            out[k] = read_cells(p, len(rows), dim)
        except (CellsUndeclared, OSError, StopIteration, ValueError):
            continue
    return out


def _dump_raw_levels(side_dir: Path, field: str | None = None, since=None) -> dict:
    """{level: [(x, y, u), ...]} straight from a side's own scalar dumps, no rebuild."""
    out: dict = {}
    cut = _cutoff_for(side_dir, since)
    for p in sorted(Path(side_dir).glob("field_level*.csv")):
        m = re.fullmatch(r"field_level(\d+)\.csv", p.name)
        if not m:
            continue
        try:
            if cut is not None and p.stat().st_mtime < cut:
                continue
            hdr, rows = _read_named_csv(p)
        except (OSError, StopIteration):
            continue
        if not rows or "x" not in hdr or "y" not in hdr:
            continue
        c = hdr.index(field.lower()) if field and field.lower() in hdr else (
            hdr.index("u") if "u" in hdr else (2 if len(hdr) == 3 else None))
        if c is None:
            continue
        ix, iy = hdr.index("x"), hdr.index("y")
        out[int(m.group(1))] = [(r[ix], r[iy], r[c]) for r in rows]
    return out


def _judge_pair(check, dump_sets: dict, deliv_sets: list, cells: dict | None = None):
    """Run `check(levels, cells)` on the side's own dumps (with the cells they declare) and on its delivered files
    (which declare none). Returns (dump_result or None, deliverable_result or None)."""
    dres = vres = None
    if len(dump_sets) >= 2:
        try:
            dres = check(dump_sets, cells or {}).as_dict()
        except Exception:                                    # noqa: BLE001
            dres = None
    if deliv_sets:
        try:
            vres = check({lvl: rows for lvl, rows in sorted(deliv_sets[0].items())}, {}).as_dict()
        except Exception:                                    # noqa: BLE001
            vres = None
    return dres, vres


def _resid_text(res: dict) -> str:
    return ", ".join(f"{r:.3e}" for r in
                     [l.get("relative_weak_residual") for l in res.get("levels", [])]
                     if isinstance(r, float) and r == r)


def _momentum_op_text(el: dict) -> str:
    """The momentum equation an elastic side's config.json states, in words: -div(sigma(u)) = f_u [- beta grad T]
    with its lambda, mu (and beta)."""
    return ("-div(sigma(u)) = f_u" + (f" - {el['beta']:g} grad T" if el["beta"] else "")
            + f" (lambda = {el['lam']:g}, mu = {el['mu']:g}"
            + (f", beta = {el['beta']:g}" if el["beta"] or el.get("beta_defaulted") else "") + ")"
            + ("; DEFAULTED: beta (config.json does not state it; taken as 0)"
               if el.get("beta_defaulted") else ""))


_BODY_FORCE_KEYS = ("source_ux", "source_uy", "source_uz")
_MATERIAL_KEYS = ("lam", "mu", "E", "nu")


def _force_names(d: int) -> str:
    """The body-force keys of a d-dimensional momentum equation, as a sentence lists them: "source_ux and source_uy",
    "source_ux, source_uy and source_uz"."""
    keys = list(_BODY_FORCE_KEYS[:d])
    return ", ".join(keys[:-1]) + " and " + keys[-1] if len(keys) > 1 else "".join(keys)


def _declared_with(cfg: dict, material=None, force=None, keys=None, sets=None) -> dict:
    """A copy of a side's declared data with ONE datum changed, for the re-judgment of a failed momentum check
    (_momentum_cause, _load_cause): `sets` {key: value, None to leave the key out}, `force` c, every body-force component
    the declaration states (source_ux, source_uy, source_uz:
    the side's and each region's, a region may state its own; `keys`, another equation's source) multiplied by c;
    `material` (lam, mu), the side's one
    material (E and nu, the other form of the same datum, leave: the copy states the material once). Every other key,
    the domain among them, is the declaration's own."""
    import copy
    out = copy.deepcopy(cfg)
    if force is not None:
        for dct in [out] + [r for r in (out.get("regions") or []) if isinstance(r, dict)]:
            for key in (keys or _BODY_FORCE_KEYS):
                v = dct.get(key)
                if v is not None and not (isinstance(v, str) and not v.strip()):
                    dct[key] = f"({force!r})*({v})"
    if material is not None:
        out["lam"], out["mu"] = float(material[0]), float(material[1])
        out.pop("E", None)
        out.pop("nu", None)
    for key, v in (sets or {}).items():
        if v is None:
            out.pop(key, None)
        else:
            out[key] = v
    return out


def _passes_with(tried, side, levels, fld, cols, work, equation=None, keys=None) -> list:
    """THE CHECK THAT FAILED, ASKED AGAIN WITH ONE DATUM OF THE DECLARATION CHANGED (catalogue_inputs.weak_form_check on
    the same dumps, _declared_with): the [(what the field then satisfies, what it can come from)] of the changes `tried`
    ((the change, said, mend)) under which the check passes, in their order. `keys`: the source's keys where the load is
    changed (_declared_with). The change decides nothing; it says what the field is."""
    import dataclasses
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    cfg = side.cfg if isinstance(side.cfg, dict) else {}
    passed = []
    for change, said, mend in tried:
        try:
            alt = dataclasses.replace(side, cfg=_declared_with(cfg, keys=keys, **change), notes=list(side.notes),
                                      said=list(side.said))
            checks = _CI.weak_form_check(alt, list(levels), fld, list(cols), Path(work))
        except Exception:                                  # noqa: BLE001
            continue
        if any(c.status == _CC.PASS and (equation is None or c.numbers.get("equation") == equation) for c in checks):
            passed.append((said, mend))
    return passed


# THE SOURCE OF AN EQUATION, BY THE KIND ITS CONFIG STATES: a scalar field's is source_expr, every vector field's the
# components of its body force (Stokes, Navier-Stokes, elasticity)
def _load_cause(side, levels, fld, cols, work, equation=None) -> str:
    """THE LOAD OF A FIELD THAT DOES NOT SATISFY ITS EQUATION, MEASURED ON THE FIELD, for every equation but an elastic
    displacement's (_momentum_cause, which asks the material too): the check that failed, asked again with the source
    times -1, 2 and 1/2, and with each term its declaration states left out in turn (convection, reaction, advection). ''
    where no change passes or the side cannot be read. Measured, development round 11: an agent's
    Navier-Stokes field satisfied its equation with the source times -1 exactly (NG2 of the 122B, seed 1110022), and
    the failed check said to look at the source term, a missing term and the assembly."""
    if side is None or not levels or not cols:
        return ""
    keys = _BODY_FORCE_KEYS[:len(cols)] if len(cols) > 1 else ("source_expr",)
    names = ", ".join(keys[:-1]) + " and " + keys[-1] if len(keys) > 1 else keys[0]
    tried = [({"force": c}, f"the source ({names}) times {c:g}", m) for c, m in (
        (-1.0, "the sign of the load against the operator in your solve"),
        (2.0, "the factor between the load and the operator in your solve"),
        (0.5, "the factor between the load and the operator in your solve"))]
    # AND EACH TERM THE DECLARATION STATES, LEFT OUT IN TURN (development round 13: a Navier-Stokes field of an agent
    # satisfied its equation without the convection term, which an assembled bilinear form drops without a word; the
    # failed check named the source, the coefficient and the assembly): the same re-judgment, one term at a time
    cfg = side.cfg if isinstance(side.cfg, dict) else {}
    if cfg.get("equation") == "navier_stokes":
        tried.append(({"sets": {"equation": "stokes"}}, "its convection term (u . grad) u left out",
                      "that the convection term reaches the system your solve assembles"))
    try:
        reaction = float(cfg.get("reaction") or 0)
    except (TypeError, ValueError):
        reaction = 0.0
    if reaction:
        tried.append(({"sets": {"reaction": 0}}, "its reaction term left out",
                      "that the reaction term reaches the system your solve assembles"))
    if cfg.get("b"):
        tried.append(({"sets": {"b": None}}, "its advection term b . grad u left out",
                      "that the advection term reaches the system your solve assembles"))
    passed = _passes_with(tried, side, levels, fld, cols, work, equation, keys)
    if not passed:
        return ""
    return (" MEASURED ON YOUR FIELD: it DOES satisfy the stated equation with "
            + "; and with ".join(s for s, _m in passed)
            + ". Check " + " and ".join(dict.fromkeys(m for _s, m in passed)) + " first.")


def _momentum_cause(op: dict, side=None, levels=None, fld: str = "", cols=None, work=None, equation=None) -> str:
    """THE CAUSE OF A FAILED MOMENTUM CHECK, MEASURED ON THE FIELD (attached to the catalogue's FAIL; it decides
    nothing). The wrong stiffness forms seen across the recorded elastic runs each solve the right equation with a
    different material: mu eps(u):eps(v) where 2 mu eps(u):eps(v) belongs is elasticity with mu/2, and
    mu grad(u):grad(v) + lambda div u div v is elasticity with (lambda - mu, mu); a body force that entered the solve
    with the opposite sign or twice or half its size solves the stated equation with c f (a deal.II side's assembly
    subtracted it; FEBio sides integrated it with 0.25 for a hex8's 1/8, or with a wrong Jacobian; a Kratos side's
    volume load carried the opposite sign in three dimensions).

    ONE MEASUREMENT FOR ANY DIMENSION AND ANY DECLARED DOMAIN: THE CHECK THAT FAILED, ASKED AGAIN WITH ONE DATUM
    CHANGED. `side` is the side as the catalogue read it (core.catalogue_inputs.read_sides), `levels`, `fld`, `cols`
    the field's levels and columns, `equation` the failed check's equation: the same weak-form check
    (catalogue_inputs.weak_form_check: the declared equation and kinematics, the domain the declaration states, the
    declared order and print digits, the cells each level declares, the catalogue's pass rule) judges the same dumps
    with the declaration changed in that one datum (_declared_with). Until then the re-judgment was a reader of its own
    (x, y, ux, uy on a 2-D box with small-strain elasticity), and a three-dimensional side, or one whose domain is no
    box, got no cause (measured: a 3-D side whose load carried the opposite sign and nothing else was told three times
    that its momentum check fails, and the cause sentence was silent; with its three sources times -1 the same check
    passes at rate 2.10). The two stiffness forms are asked where the side states one material (lam and mu numbers at
    its top level, no region its own): across a jump of mu the second identity does not hold, and the sentence states
    one lambda and mu.
    EVERY CHANGE IS ASKED AND EVERY CHANGE UNDER WHICH THE CHECK PASSES IS NAMED, with the relation it measures: the
    load scaled by c is the same equation as the stiffness scaled by 1/c, so the force times -1 measures that the load
    and the stiffness enter the solve with opposite signs relative to each other (a load of the wrong sign, a stiffness
    of the wrong sign, or, with every held value zero, a right solve written negated, give the same field), and the
    force times 2 or 1/2 measures the ratio of load to stiffness (a load twice its size and a stiffness half its size
    give the same field); at lambda = 0 the force times 2 and mu halved are one equation, and on an irrotational field
    mu halved and lambda - mu are one. Until then the changes were asked in a fixed order and the first that passed was
    named as the cause (measured: a right solve written negated, and a solve with lambda and mu halved, were told that
    the load entered with the opposite sign or twice its size; a doubled load at nu = 0, 0.001 and 0.003, that the
    factor 2 on mu was missing). Where several changes pass, each is said, and that on this field they are one
    equation; the mend names what each relation can come from. "" when no change passes or the side cannot be read."""
    el = op.get("elastic") or {}
    if not el or side is None or not levels or not cols or work is None:
        return ""
    try:
        cfg = side.cfg if isinstance(side.cfg, dict) else {}
        d = len(cols)
        one_material = not any(isinstance(r, dict) and any(r.get(k) is not None for k in _MATERIAL_KEYS)
                               for r in (cfg.get("regions") or []))
    except Exception:                                      # noqa: BLE001
        return ""
    names = _force_names(d)
    # what each measured relation can come from, in the order the mend names them
    form, signs, ratio = ("the strain form", "the signs of the load and of the stiffness in its solve",
                          "the factor between the load and the stiffness in its solve")
    # (the change, what the field then satisfies and the equation that is the same, what that relation can come from)
    tried = [({"force": -1.0}, f"the body force times -1 ({names} times -1), which is the same equation as the "
                               "stiffness times -1: the load and the stiffness enter this side's solve with opposite "
                               "signs relative to each other", signs),
             ({"force": 2.0}, f"the body force times 2 ({names} times 2), the same equation as the stiffness halved: "
                              "the ratio of load to stiffness is twice the stated one", ratio),
             ({"force": 0.5}, f"the body force times 0.5 ({names} times 0.5), the same equation as the stiffness "
                              "doubled: the ratio of load to stiffness is half the stated one", ratio)]
    if one_material:
        lam, mu = el["lam"], el["mu"]
        tried += [({"material": (lam, 0.5 * mu)},
                   f"lambda = {lam:g}, mu = {0.5 * mu:g}, which is what the stiffness form mu eps(u):eps(v) solves "
                   "where 2 mu eps(u):eps(v) belongs (the factor 2 on mu is missing)", form),
                  ({"material": (lam - mu, mu)},
                   f"lambda = {lam - mu:g}, mu = {mu:g}, which is what the stiffness form mu grad(u):grad(v) + lambda "
                   "div(u) div(v) solves (a gradient inner product where the symmetric strain eps(u) = (grad u + "
                   "grad u^T)/2 belongs)", form)]
    passed = _passes_with(tried, side, levels, fld, cols, work, equation)
    if not passed:
        return ""
    mends = [m for m in (form, signs, ratio) if any(m == m_ for _s, m_ in passed)]
    many = {2: "two", 3: "three", 4: "four", 5: "five"}.get(len(passed), str(len(passed)))
    return (" MEASURED ON YOUR FIELD: it DOES satisfy the stated equation with "
            + "; and with ".join(s for s, _m in passed)
            + (f"; on this field the {many} are one equation" if len(passed) > 1 else "")
            + ". Check " + (", ".join(mends[:-1]) + " and " if len(mends) > 1 else "") + mends[-1] + " first.")


def _momentum_not_checked(work: Path, side: str, op: dict, since=None) -> list[dict]:
    """Why an elastic side's displacement is not checked against its momentum equation, where the catalogue judged
    no level of it (ONE SET OF CHECKS, D5, 7 Nov 2026: the catalogue's weak-form check decides; until then a second
    judge here, the momentum stencil, gave its own verdicts as well -- 68 duplicate passes on the 128 correct
    results). Its config.json states no body force, or fewer than two of its dumps carry ux, uy, or the catalogue
    read none of them."""
    el = op.get("elastic")
    if not el or "box" not in op:
        return []
    seq = f"momentum check side {side}"
    fx, fy = el.get("fx"), el.get("fy")
    if fx is None or fy is None:
        # SAID, NOT SKIPPED. A side that states its material and no body force was
        # passed over with no note at all, and its audit read as a checked one.
        return [{"sequence": seq, "values": [], "priority": 26, "informational": True, "finding": (
            f"SIDE {side}'S DISPLACEMENT WAS NOT CHECKED AGAINST ITS MOMENTUM EQUATION: its "
            f"./config.json states the material but not "
            + ("source_ux or source_uy" if fx is None and fy is None
               else ("source_ux" if fx is None else "source_uy"))
            + ". State both body-force components as your task writes them (\"0\" when "
            f"there is none) and this audit judges the displacement against them.")}]
    dumps = _dump_level_sets(op["dir"], op["box"], "vector", since=since)
    if len(dumps) < 2:
        return [{"sequence": seq, "values": [], "priority": 26, "informational": True, "finding": (
            f"SIDE {side}'S DISPLACEMENT WAS NOT CHECKED AGAINST ITS MOMENTUM EQUATION: "
            f"fewer than two of its own mesh dumps (field_level<k>.csv with ux, uy and the cells_level<k>.json "
            f"beside each, in {op['dir'].name}/) were found"
            + "".join(f"; not read: {u}" for u in [_unread_dumps(op["dir"], work)] if u) + ".")}]
    return [{"sequence": seq, "values": [], "priority": 26, "informational": True, "finding": (
        f"SIDE {side}'S DISPLACEMENT WAS NOT CHECKED AGAINST ITS MOMENTUM EQUATION (NOT CHECKED): the catalogue "
        f"reads a side's levels from its field_level<k>.csv dumps with the cells each declares in "
        f"cells_level<k>.json, and it read no level of {op['dir'].name}/'s {len(dumps)} dumps: "
        + (_unread_dumps(op["dir"], work) or "declare each level's cells beside its dump") + ".")}]


# SETTING (decides no verdict): the fewest rows of an interface file the zero-channel finding reads; a shorter file is
# not read by it (a refusal to judge, said here, never a verdict: no label is given or withheld by it). Not derived: two
# rows suffice to show the field beside a channel varying, and a file of two rows (two points, such as a segment's two
# ends) has never been read by this finding; the setting keeps that.
_ZERO_CHANNEL_MIN_ROWS = 3


def zero_channel_findings(work: Path) -> list[dict]:
    """A flux channel that is identically zero at every interface point while the field it belongs to varies.

    MEASURED on a delivered thermo-elastic run: side A's exported heat flux qn was 0.0 at all 31
    interface nodes at every level (its SCATRA FLUX CALC line condition did not sit on the interface
    line) while its tractions were right; the run's temperature converged cleanly to a function 13 %
    off on both sides, its displacement was right to 1e-7, the interface trace agreed, and the
    "transmitted nothing" check stayed silent because the traction channels were not zero. The agent
    saw the zeros, called them a limitation of the served recovery, and handed in. One dead channel is
    one dead exchange; it is named per side and per channel from the agent's own interface files.
    """
    out: list[dict] = []
    import csv as _csv2
    seen = {}
    for q in sorted(work.rglob("interface_level*.csv")):
        m = _LEVEL_FILE.match(q.name)
        if not m or not (m.group("side") or ""):
            continue
        try:
            with q.open() as fh:
                rd = _csv2.reader(fh)
                header = next(rd, None)
                if not header:
                    continue
                cols = [c.strip().strip('"').lower() for c in header]
                rows = []
                for row in rd:
                    try:
                        rows.append([float(x) for x in row])
                    except ValueError:
                        continue
        except OSError:
            continue
        if len(rows) < _ZERO_CHANNEL_MIN_ROWS:
            continue
        flux_cols = [i for i, c in enumerate(cols) if c in ("qn", "q", "flux", "tx", "ty", "tz", "qx", "qy")]
        field_cols = [i for i, c in enumerate(cols) if c in ("t", "u", "ux", "uy", "uz", "p", "phi", "value")]
        if not flux_cols or not field_cols:
            continue
        import numpy as _np
        arr = _np.asarray(rows, dtype=float)
        varies = any(float(_np.ptp(arr[:, i])) > 0 for i in field_cols if i < arr.shape[1])
        if not varies:
            continue
        for i in flux_cols:
            if i < arr.shape[1] and float(_np.max(_np.abs(arr[:, i]))) == 0.0:
                key = (m.group("side"), cols[i])
                seen.setdefault(key, []).append(int(m.group("k")))
    for (side, ch), levels in sorted(seen.items()):
        out.append({"sequence": f"zero channel {ch} side {side}", "values": [], "priority": 12,
                    "finding": (
            f"CHANNEL {ch} IS IDENTICALLY ZERO ON SIDE {side} at level(s) {sorted(levels)} -- every "
            f"interface point, while the field beside it varies. Nothing was exchanged on that channel: "
            f"the partner solved with a zero {ch}, and a coupling that converges around a zero channel "
            f"converges to the wrong function on BOTH sides while its interface trace agrees. This is "
            f"not a limitation of the recovery: a boundary-flux output that is zero everywhere means the "
            f"flux condition does not sit on the interface (the flux-calc line's E id names a line other "
            f"than the interface, or its topology lists other nodes) or the exported column was never "
            f"filled. Fix the exchange before any level is refined.")})
    return out


def _dumps_newer_than_the_files(side_dir: Path, work: Path) -> bool:
    """A side's dump rewritten after the per-level files were delivered is not what
    they show (measured: a level-1 dump overwritten by a later test run on another
    mesh, beside delivered files that held the right answer); the delivered files
    decide then."""
    try:
        dumps = [q.stat().st_mtime for q in Path(side_dir).glob("field_level*.csv")]
        files = [q.stat().st_mtime for q in Path(work).glob("solution_level*.csv")]
    except OSError:
        return False
    return bool(dumps and files) and max(dumps) > max(files) + 1.0


def _passed(v) -> bool:
    """A verdict of pde_consistency that confirms the field (pde_consistency.verdict_passed: its residual falls, or it
    solves its rebuilt discrete system)."""
    from .pde_consistency import verdict_passed
    return verdict_passed(v)


def _failed(v) -> bool:
    """A verdict of pde_consistency that condemns the field (pde_consistency.verdict_failed)."""
    from .pde_consistency import verdict_failed
    return verdict_failed(v)


def _judged(v) -> bool:
    """A verdict of pde_consistency that decides (it passed or it failed)."""
    return _passed(v) or _failed(v)


def _verdict_finding(side: str, what: str, op_txt: str, dres, vres, folder: str, roots=()) -> dict:
    """One finding from the verdict on the side's own dumps (`dres`) and on its
    delivered files (`vres`). The dumps are the solver's field and decide what
    the FIELD is; the delivered files decide only whether they carry it. `roots`: the folders the evaluation recipe
    looks for the participant library in (_own_cell_read)."""
    seq = f"{what} check side {side}"
    dv = str((dres or {}).get("verdict")) if dres else None
    vv = str((vres or {}).get("verdict")) if vres else None
    judged = [r for r in (dres, vres) if r and _judged(r.get("verdict"))]
    vals = [l.get("relative_weak_residual") for l in (judged[0] if judged else (dres or vres or {})).get("levels", [])]
    eq = "EQUATION" if what == "equation" else "MOMENTUM EQUATION"
    src_d = f"its own mesh dumps ({folder}/field_level<k>.csv)"
    if _failed(dv) or (not _judged(dv) and _failed(vv)):
        on = src_d if _failed(dv) else "the per-level files you delivered"
        r = dres if _failed(dv) else vres
        return {"sequence": seq, "values": vals, "priority": 5, "finding": (
            f"SIDE {side}'S FIELD DOES NOT SATISFY THE {eq} ITS OWN CONFIG STATES ({op_txt}), "
            f"judged on {on}: {r.get('explanation', '')} Check the source term you "
            f"implemented against the one your task states, the coefficient, which "
            f"subdomain each belongs to, and whether the linear system was SOLVED at all.")}
    if _passed(dv) and _failed(vv):
        return {"sequence": seq, "values": vals, "priority": 6, "finding": (
            f"SIDE {side}'S SOLVER FIELD SATISFIES ITS {eq} ({op_txt}; {src_d}: "
            f"{_resid_text(dres)}), BUT THE PER-LEVEL FILES YOU DELIVERED DO NOT "
            f"({_resid_text(vres)}): the check passes on the field and fails on your files, "
            f"so the files do not carry that field faithfully. Rebuild them from the dumps, each value at "
            f"a prescribed point {_own_cell_read(*roots)}, rather than changing the solver. "
            + _own_cell_script(*roots))}
    if _passed(dv) or (dv is None and _passed(vv)):
        on = src_d + (" and on the per-level files you delivered" if _passed(vv) else "") \
            if _passed(dv) else "the per-level files you delivered"
        r = dres if _passed(dv) else vres
        return {"sequence": seq, "values": vals, "priority": 26, "informational": True, "finding": (
            f"SIDE {side} SATISFIES ITS OWN {eq} {op_txt}, judged on {on}: "
            f"{r.get('explanation', '')} This measures the residual of the equation your config "
            f"states, with the source you gave it, across the levels; it compares the field with no "
            f"reference solution.")}
    unsettled = next((r for r in (dres, vres) if r and str(r.get("verdict")) == "UNSETTLED"), None)
    if unsettled:
        on = src_d if unsettled is dres else "the per-level files you delivered"
        return {"sequence": seq, "values": vals, "priority": 7, "finding": (
            f"SIDE {side}'S {eq} CHECK CANNOT SETTLE ({op_txt}), judged on {on}: "
            f"{unsettled.get('explanation', '')}")}
    why = "; ".join(_whole_or_cut(x.get("explanation") or "", 300) for x in (dres, vres) if x)
    return {"sequence": seq, "values": vals, "priority": 26, "informational": True, "finding": (
        f"SIDE {side}'S {eq} CHECK COULD NOT JUDGE IT (NOT CHECKED): {why}")}


def _timed_verdict(side: str, what: str, op_txt: str, dres, vres, side_dir: Path, work: Path) -> dict:
    """The verdict from the side's dumps and its delivered files, saying which is newer.

    DUMPS NEWER THAN THE FILES ARE NOT ALWAYS THE ONES TO BELIEVE, NOR ALWAYS THE ONES TO
    DROP. Measured both ways: a level-1 dump overwritten by a later test run on another
    mesh, beside delivered files that held the right answer; and delivered files left
    from before a re-run, which read "DOES NOT SATISFY" of a side whose current field
    satisfies its equation to round-off -- the run gave up on it. So both are judged and,
    where they disagree, both are said with their ages."""
    dv = str((dres or {}).get("verdict")) if dres else None
    vv = str((vres or {}).get("verdict")) if vres else None
    newer = _dumps_newer_than_the_files(side_dir, work)
    if dres and (_judged(dv) or dv == "UNSETTLED") and not newer:
        return _verdict_finding(side, what, op_txt, dres, None, side_dir.name, (side_dir, work))
    if not (newer and _judged(dv) and _judged(vv) and _passed(dv) != _passed(vv)):
        return _verdict_finding(side, what, op_txt, None if vres else dres, vres, side_dir.name, (side_dir, work))
    if _passed(dv) and _failed(vv):
        f = _verdict_finding(side, what, op_txt, dres, vres, side_dir.name, (side_dir, work))
        f["finding"] += (" The delivered files are OLDER than this side's latest dumps: they are "
                         "the last run's, not this one's.")
        return f
    eq = "EQUATION" if what == "equation" else "MOMENTUM EQUATION"
    def say(v):
        return "satisfy it" if _passed(v) else "do not satisfy it"
    return {"sequence": f"{what} check side {side}", "values": [], "priority": 8, "finding": (
        f"SIDE {side}'S DELIVERED FILES AND ITS NEWER DUMPS DISAGREE ON ITS {eq} ({op_txt}): the "
        f"delivered files {say(vv)} ({_resid_text(vres)}); its own mesh dumps, written after them, "
        f"{say(dv)} ({_resid_text(dres)}). The two come from different runs. Write the delivered "
        f"files and the dumps from the same run, then check again.")}


def _transient_marks(side_dir: Path) -> list:
    """What says a side is time-dependent: time-step keys in its config.json, or the window
    constants (T_END, N_STEPS) the served transient contracts set in their scripts. The
    equation check models the steady operator only, and a transient side's final-time field
    judged against it would read as a wrong field."""
    marks = []
    try:
        cfg = json.loads((Path(side_dir) / "config.json").read_text() or "{}")
    except Exception:                                        # noqa: BLE001
        cfg = {}
    if isinstance(cfg, dict):
        # "dt" and "nt" only in lower case: "dT" is a temperature step on a steady side
        keys = [str(q) for q in cfg if q in ("dt", "nt") or str(q).lower() in (
            "t_end", "t_final", "n_steps", "nsteps", "num_steps", "time_steps", "time_scheme", "dt_over_h")]
        if keys:
            marks.append("its config.json states " + ", ".join(keys))
    # (its scripts are not read: no word in a script decides a check, 7 Nov 2026; a script's T_END or N_STEPS made a
    # side transient until then)
    return marks


def _transient_note(side: str, marks: list) -> dict:
    return {"sequence": f"equation check side {side}", "values": [],
            "priority": 26, "informational": True, "finding": (
                f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: it is "
                f"time-dependent ({'; '.join(marks)}), and this check judges the steady equation "
                f"-div(k grad u) + c u = f only, so it does not judge this side.")}


def _k_not_one_number(side_dir: Path):
    """How a side's config.json states k when the check cannot judge it (a list that is no 2x2
    matrix, an object, a text), or None. The equation check judges one k over one box -- one
    number, or one 2x2 matrix, nested or four numbers row by row -- and says so rather than
    asking such a side for "a numeric k" it cannot give. A 2x2 matrix is judged, so it is never
    the reason: measured, a side whose config stated a 2x2 k and no source_expr was told its k
    was the reason it went unchecked."""
    try:
        k = json.loads((Path(side_dir) / "config.json").read_text() or "{}").get("k")
    except Exception:                                        # noqa: BLE001
        return None
    if k is None or _k_as_matrix(k) is not None:
        return None
    try:
        float(k)
        return None
    except (TypeError, ValueError):
        pass
    if isinstance(k, list):
        if k and all(isinstance(r, (list, tuple)) for r in k):
            return f"a {len(k)}x{len(k[0])} matrix (a tensor conductivity)"
        return f"a list of {len(k)} values"
    if isinstance(k, dict):
        return "an object with keys " + ", ".join(str(q) for q in list(k)[:4]) + (" ..." if len(k) > 4 else "")
    return f"the text {str(k)[:40]!r}"


def _f_src_in_script(side_dir: Path) -> bool:
    """True when a participant script of the side defines F_SRC, the source function the served
    wrappers carry beside the config keys."""
    for q in sorted(Path(side_dir).glob("participant*.py")):
        if _is_backup(q):
            continue
        try:
            if re.search(r"^def F_SRC\s*\(", q.read_text(errors="ignore"), re.M):
                return True
        except OSError:
            continue
    return False


def data_compatibility_findings(work: Path) -> list[dict]:
    """Two conditions a smooth solution puts on the data a side states -- an ADVISORY.

    (i) Where two edges held at one constant meet at a right angle, u_xx = 0 along one
    and u_yy = 0 along the other, so -k lap(u) + c u = f leaves f = c u there. (ii) At an
    end of a straight interface on such a held edge, both sides have zero second
    derivative along the edge and share the trace's along the interface, so
    (f - c u)/k is the same on both sides there. MEASURED (a critical review, over every
    coupled result set on record whose configs state a box, a scalar k and a source: 168
    of them): both conditions flag the same 8, every one failed or wrong -- a constant
    of the source transcribed 10x too small or too large -- and no correct one. It reads
    only the data the configs state, never a task file. A problem whose solution has a
    genuine corner singularity also trips it, so it advises and never stops.

    WHICH EDGES A SIDE HOLDS, AND AT WHAT, IS WHAT ITS config.json DECLARES, read by the boundary check's own reader
    (core.catalogue_inputs.held_boundary: the declared outer boundary less the declared interface and the pieces
    stated natural), and a held edge enters the conditions where its declared datum is one number. Nothing is read
    from a field dump (7 Nov 2026: until then, where config.json stated none, an edge along which the finest dump was
    constant counted as held, and the interface edge could come from where a partner's box lay). ONE RULE FOR n = 1
    AND n = 2 (7 Nov 2026; until then a single-code result was not judged): (i) is judged on every side, at every
    corner of two held edges that does not lie on a declared interface; (ii) where an interface exists, which n = 1
    does not have. A side of a coupled result that declares no interface, and any side that declares no Dirichlet
    data, is told which config.json key would let the advisory judge it. THE SCALE of the zero test is the source's
    largest magnitude at the nodes of the side's finest declared cells (its own points, no lattice of the audit's).

    ITS SCOPE, AND A REASON FOR EVERY SIDE IT DOES NOT JUDGE (7 Nov 2026, Christian Cyron's review N2; until then a
    side outside the scope got no word): it judges a side whose config.json declares a 2-D box (x0, x1, y0, y1), one
    number k and a source, a steady equation and no limited regularity. Every other side, and every side on which no
    condition could be evaluated, gets a NOT CHECKED note that says why, in one form. A SIDE THAT DECLARES ITS
    REGULARITY (config.json "regularity", the order the solution's smoothness allows its error, vv_standards; infinite
    when not stated) states that its solution is not smooth, and both conditions are those of a solution smooth at the
    corners and at the interface's ends: it is not judged on them (measured: -lap(u) = 1 with u = 0 on a square, whose
    solution is not smooth at its corners, gave four findings, one per corner)."""
    out: list[dict] = []
    try:
        import numpy as _np
        from .pde_consistency import _eval_source
        from core import catalogue_inputs as _CI
    except Exception:                                        # noqa: BLE001
        return out
    _all = _side_operators(work)

    def _not_judged(side, why):
        out.append({"sequence": f"data compatibility side {side}", "values": [], "priority": 26,
                    "informational": True, "finding": (
            f"THE STATED-DATA ADVISORY DID NOT JUDGE SIDE {side} (NOT CHECKED): {why}.")})

    # THE SIDES IT CANNOT JUDGE, EACH WITH ITS REASON: its two conditions are those of -k lap(u) + c u = f, k one
    # number, at the corners of a 2-D box where two held edges meet and at a straight interface's ends
    ops = {}
    for side, op in sorted(_all.items()):
        why = []
        if op.get("three_d"):
            why.append("its field is three-dimensional, and its two conditions are those of the corners of a 2-D box")
        elif not op.get("box"):
            why.append("its config.json declares no box (x0, x1, y0, y1), and its two conditions are those of the "
                       "corners of a box, where two straight held edges meet at a right angle")
        if op.get("k_tensor"):
            why.append("its coefficient k is a matrix, and the conditions are those of -k lap(u) + c u = f with k "
                       "one number")
        elif not isinstance(op.get("k"), float):
            try:
                _eqn = str(json.loads((Path(op["dir"]) / "config.json").read_text() or "{}").get("equation") or "")
            except (OSError, ValueError, AttributeError):
                _eqn = ""
            why.append("its config.json states no number k" + (f" (its equation is {_eqn!r})" if _eqn else "")
                       + ", and the conditions are those of -k lap(u) + c u = f with k one number")
        if not op.get("source"):
            why.append("its config.json states no source (source_expr), which both conditions read")
        # THE ONE RULE (_undetermined_of): data whose statement is not determined are judged against neither statement
        _und = _undetermined_of(op["dir"]) if op.get("dir") else ""
        if _und:
            why.append(f"its problem or declaration is not determined ({_und})")
        if why:
            _not_judged(side, "; and ".join(why))
        else:
            ops[side] = op
    # a participant folder with no config.json states no data to judge
    for d in _side_dirs(work):
        if not (d / "config.json").is_file() and d.name not in _all:
            _not_judged(d.name, "its folder holds no config.json, so it states no data to judge")
    if not ops:
        return out
    _E = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0), "top": (1, 1)}

    def _one_number(v):
        """The declared datum as one number, or None (an expression, a list, nothing)."""
        if isinstance(v, bool) or v is None:
            return None
        try:
            x = float(v)
        except (TypeError, ValueError):
            return None
        return x if math.isfinite(x) else None

    def _f(op, x, y):
        v = _eval_source(op["source"], [(float(x), float(y))], 2)
        return float(_np.asarray(v).ravel()[0])

    ends = {}
    for side, op in sorted(ops.items()):
        try:
            cfg = json.loads((Path(op["dir"]) / "config.json").read_text() or "{}")
        except (OSError, ValueError):
            cfg = {}
        S = _CI.Side(name=side, dir=Path(op["dir"]), op=op, cfg=cfg if isinstance(cfg, dict) else {})
        fld = op.get("field") or "u"
        _reg = S.cfg.get("regularity")
        if _reg not in (None, ""):
            try:
                _rv = float(_reg)
                _rwhy = (None if math.isinf(_rv) and _rv > 0 else
                         f"it declares the regularity {_reg!r} (config.json \"regularity\"): its solution is stated "
                         f"not to be smooth, and both conditions are those of a solution smooth at the corners and at "
                         f"the interface's ends")
            except (TypeError, ValueError):
                _rwhy = (f"its stated regularity {_reg!r} (config.json \"regularity\") is not a number, so whether "
                         f"its solution is smooth, which both conditions assume, is not stated")
            if _rwhy:
                _not_judged(side, _rwhy)
                continue
        _tm = _transient_marks(Path(op["dir"]))
        if _tm:
            # ITS CONDITIONS ARE THE STEADY EQUATION'S: a time-dependent side's corner holds its time derivative too
            out.append({"sequence": f"data compatibility side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": (
                f"THE STATED-DATA ADVISORY DID NOT JUDGE SIDE {side} (NOT CHECKED): its two conditions are those of "
                f"the steady equation -k lap(u) + c u = f, and the side is time-dependent ({'; '.join(_tm)}).")})
            continue
        gamma, gwhy = _CI._gamma_pieces(S)
        data, dwhy = _CI._outer_data(S, fld, 1, 2)
        # the interface exists where the result has two or more sides (n = 1 has none: nothing is missing)
        miss = ([gwhy] if gamma is None and len(_all) > 1 else []) + ([dwhy] if not data else [])
        if miss:
            out.append({"sequence": f"data compatibility side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": (
                f"THE STATED-DATA ADVISORY DID NOT JUDGE SIDE {side} (NOT CHECKED): it judges the edges a "
                f"config.json declares held, never edges read from a field, and " + "; and ".join(miss) + ".")})
            continue
        held_pcs, _nat, _uns, _how, _why, _notes, on_gamma = _CI.held_boundary(S, fld, 1, 2, gamma)
        if held_pcs is None:
            _not_judged(side, f"its held boundary could not be read ({_why})")
            continue
        boxed = [n for n in (on_gamma or []) if n in _E]     # (ii) needs an interface that is one whole edge
        raw, _key = _CI._per_face_declaration(S, fld, 1)
        g_all = next((S.cfg[k] for k in ((f"{fld}_outer", "outer") if fld != "u" else ("outer", "u_outer"))
                     if S.cfg.get(k) is not None and not isinstance(S.cfg.get(k), dict)), None)
        held = {}
        for pc in held_pcs:
            v = _one_number(g_all if pc.get("data_id") == "*" else (raw or {}).get(pc["name"]))
            if pc["name"] in _E and v is not None:
                held[pc["name"]] = v
        if not held:
            _not_judged(side, "no edge of its box that it holds has a datum that is one number (its held edges' "
                              "data are expressions, or it holds none), and both conditions read one held value")
            continue
        (x0, x1), (y0, y1) = op["box"]
        # THE SOURCE'S SCALE AT THE SIDE'S OWN POINTS: the nodes of its finest declared cells (until 7 Nov 2026 a
        # lattice of 41 x 41 points of the audit's own)
        try:
            _s = _CI.read_sides(work, [Path(op["dir"])])[0]
            _lv = max(lv for lv in _s.dumps if lv in _s.cells)
            _X = _CI._coords(*_s.dumps[_lv])
        except Exception:                                    # noqa: BLE001
            out.append({"sequence": f"data compatibility side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": (
                f"THE STATED-DATA ADVISORY DID NOT JUDGE SIDE {side} (NOT CHECKED): the scale of its zero test is "
                f"the source's largest magnitude at the nodes of the side's finest declared cells, and no level of "
                f"it declares cells (field_level<k>.csv with cells_level<k>.json).")})
            continue
        try:
            fmax = float(_np.max(_np.abs(_eval_source(op["source"], [tuple(p) for p in _X[:, :2]], 2))))
        except Exception as exc:                             # noqa: BLE001
            out.append({"sequence": f"data compatibility side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": (
                f"THE STATED-DATA ADVISORY DID NOT JUDGE SIDE {side} (NOT CHECKED): its config's source_expr could "
                f"not be evaluated at the nodes of its finest declared cells ({type(exc).__name__}: "
                f"{str(exc)[:160]}).")})
            continue
        if not fmax > 0:
            _not_judged(side, "its source is zero at every node of its finest declared cells, and the scale of the "
                              "zero test is the source's largest magnitude there")
            continue
        c = op.get("reaction", 0.0)
        _evaluated = 0                                       # the conditions evaluated on this side
        from core.interface_refinement import _on_piece as _onp
        _tolc = _CI._side_tol(S)                              # the side's own coordinate identity
        for ex in ("left", "right"):                          # (i) every corner where two held edges meet
            for ey in ("bottom", "top"):
                if ex not in held or ey not in held or abs(held[ex] - held[ey]) > _RF0 * max(abs(held[ex]), abs(held[ey])):
                    continue
                px, py = (x0, x1)[_E[ex][1]], (y0, y1)[_E[ey][1]]
                if gamma and any(bool(_onp(_np.asarray([[px, py]], float), g, _tolc)[0]) for g in gamma):
                    continue                                 # a corner on the declared interface: not two held edges
                try:
                    fc = _f(op, px, py)
                except Exception:                            # noqa: BLE001
                    continue
                _evaluated += 1
                want = c * held[ex]
                if abs(fc - want) > _RF0 * fmax:
                    out.append({"sequence": f"data compatibility side {side}", "priority": 8,
                                "values": [abs(fc - want) / fmax], "finding": (
                        f"SIDE {side}'S STATED SOURCE IS NOT WHAT A SMOOTH SOLUTION NEEDS AT A HELD CORNER: at "
                        f"({px:g}, {py:g}), where two edges held at {held[ex]:g} meet, your config's source_expr "
                        f"gives f = {fc:.4g} ({abs(fc - want) / fmax:.0%} of its largest value on the box), and a "
                        f"solution smooth there needs f = {want:g} (u is constant along both edges, so "
                        f"-k(u_xx + u_yy) + c u = f leaves f = c u). Either the problem's solution is not smooth "
                        f"at that corner, or a term of source_expr differs from the problem statement: compare it "
                        f"term by term with your task, and the same terms in the participant script. This reads "
                        f"only the data your config states.")})
        if len(boxed) != 1:
            if not _evaluated:
                _not_judged(side, "no corner off the interface where two of its edges held at one value meet, and "
                                  + ("no interface that is one whole edge of its box, whose ends (ii) reads"
                                     if len(_all) > 1 else "no interface (a single-code result has none)"))
            continue                                         # no interface that is one whole edge: (ii) does not apply
        ax, end = _E[boxed[0]]
        at = ((x0, x1), (y0, y1))[ax][end]
        for n, (bx, bend) in _E.items():                      # (ii) the interface's ends on held edges
            if n == boxed[0] or bx == ax or n not in held:
                continue
            t = ((x0, x1), (y0, y1))[bx][bend]
            px, py = (at, t) if ax == 0 else (t, at)
            try:
                _dec = _identity_decimals(_ctol(None, max(x1 - x0, y1 - y0), [[x0, y0], [x1, y1]]))
                # with the scale of (f - c u)/k from the data the config states: the source's largest magnitude at
                # the side's own points plus |c| times the largest held value (the u the condition holds), over k --
                # the zero rule's size of the quantity, not its value at the end, where the terms of f may cancel
                ends.setdefault((round(px, _dec), round(py, _dec)), []).append(
                    (side, (_f(op, px, py) - c * held[n]) / op["k"],
                     (fmax + abs(c) * max(abs(v) for v in held.values())) / abs(op["k"])))
                _evaluated += 1
            except Exception:                                # noqa: BLE001
                continue
        if not _evaluated:
            _not_judged(side, "no corner off the interface where two of its edges held at one value meet, and no "
                              "end of its interface on an edge it holds with a datum that is one number")
    for (px, py), vals in sorted(ends.items()):
        if len(vals) != 2:
            continue
        (sa, a, za), (sb, b, zb) = vals
        scale = max(abs(a), abs(b))
        if scale > 0 and abs(a - b) > _RF0 * max(za, zb):
            out.append({"sequence": "data compatibility interface", "priority": 8,
                        "values": [abs(a - b) / scale], "finding": (
                f"THE TWO SIDES' STATED DATA DISAGREE AT AN END OF THE INTERFACE, ({px:g}, {py:g}): a solution "
                f"smooth there needs (f - c u)/k to be the same on both sides (the held edge fixes u, and the "
                f"trace along the interface is shared), and your configs give {a:.4g} on side {sa} and {b:.4g} "
                f"on side {sb} ({abs(a - b) / scale:.0%} apart). Either the solution is not smooth there, or a "
                f"coefficient or a source term of one side differs from the problem statement: compare both "
                f"sides' source_expr and k term by term with your task.")})
    return out


class _Decided(Exception):
    """The discrete check has decided a side; the weak identity is not asked."""


def _datum_text(v) -> str:
    """A stated datum as the printed equation names it: a number with %g, a list of numbers or expressions in
    parentheses, an expression as written (cut at 60 characters)."""
    def one(x):
        if isinstance(x, bool):
            return str(x)
        if isinstance(x, (int, float)):
            return f"{x:g}"
        s = str(x)
        return s[:60] + (" ..." if len(s) > 60 else "")
    if isinstance(v, (list, tuple)):
        return "(" + ", ".join(one(x) for x in v) + ")"
    return one(v)


def _op_text(op: dict) -> str:
    """The equation a side's config states, as its findings name it: the WHOLE operator the check judges, the
    reaction term included when it is 0, the advection term b . grad u where b is stated and a transient side's
    capacity term rhoc du/dt (B4, 18 Nov 2026: every term the weak-form engine reads), the source and the box, and
    every key the check took a default for (measured: "-div(1 grad u) = f" was printed for a side whose reaction its
    config stated under a name nothing read, and the verdict read as a pass)."""
    src = str(op.get("source") or "")
    box = op.get("box")
    div = f"-div(K grad u)" if op.get("k_tensor") else f"-div({op['k']:g} grad u)"
    cap = (("du/dt " if op.get("rhoc_text") in (None, "") else f"{op['rhoc_text']} du/dt ")
           if op.get("transient") else "")
    withs = ([f"K = {_k_text(op['k'])}"] if op.get("k_tensor") else []) + (
        [f"b = {op['b_text']}"] if op.get("b_text") else [])
    txt = (cap + ("- " + div[1:] if cap else div)
           + (" + b . grad u" if op.get("b_text") else "")
           + f" + {op['reaction']:g} u = f"
           + (" with " + " and ".join(withs) if withs else "")
           + (f", f = {src[:70]}{' ...' if len(src) > 70 else ''}" if src else "")
           + (f", on [{box[0][0]:g}, {box[0][1]:g}] x [{box[1][0]:g}, {box[1][1]:g}]"
              if isinstance(box, (list, tuple)) and len(box) == 2 else ""))
    if op.get("defaulted"):
        txt += "; DEFAULTED: " + "; ".join(op["defaulted"])
    return txt


def _discrete_verdict(op: dict, since=None, gaps=(), level=None):
    """pde_consistency.check_levels_discrete on a side's own dumps (the levels that fill its box,
    one level when `level` is given), as a dict; None when there is nothing to judge."""
    raw = {lv: rows for lv, rows in _dump_raw_levels(op["dir"], op.get("field"), since).items()
           if lv not in gaps and (level is None or lv == level)}
    if not raw:
        return None
    try:
        from .pde_consistency import check_levels_discrete
        return check_levels_discrete(raw, op["source"], op["k"], op["box"], reaction=op["reaction"],
                                     solver_tol=op.get("solver_tol"), solver_test=op.get("solver_test"),
                                     cells=_dump_cells(op["dir"], raw)).as_dict()
    except Exception:                                        # noqa: BLE001
        return None


# A CODE THAT INTEGRATES A CELL WITH THE SIGN OF THE CELL'S OWN MEASURE AND SAYS NOTHING: {code key: (what a cell whose
# nodes run the other way round does, measured on this install; the code's own mend)}. A code that stops on such a cell,
# or takes its measure without the sign, has no entry: measured in development round 11, 66 of the 67 right results of one
# code among FEniCSx, DUNE-fem and scikit-fem whose plane cells were dumped hold clockwise cells.
_SIGNED_CELLS = {
    "kratos": ("Kratos integrates an element built with CreateNewElement with its signed area (or volume), so such a "
               "cell enters the system with the opposite sign and nothing is raised",
               "KM.TetrahedralMeshOrientationCheck(model_part, False).Execute() after the elements are created, or each "
               "element's nodes in counter-clockwise order")}


def _code_that_ran(home, side: str = "") -> str:
    """The key of the code a side is declared for (side_declared_code); where none is declared, of the one code whose own
    lines its run logs hold (codes_held); '' where they hold no code's or several codes'."""
    code = side_declared_code(home, side)[0]
    if code:
        return code
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        def strip_terminal_noise(t):                              # noqa: E306
            return t
    held: set = set()
    for q in sorted(Path(home).glob("run_level*.log")) + sorted(Path(home).glob("participant_output_level*.log")):
        try:
            held |= set(codes_held(strip_terminal_noise(q.read_text(errors="ignore"))))
        except OSError:
            continue
    return held.pop() if len(held) == 1 else ""


def _clockwise_cells(X, cells) -> tuple:
    """(cells whose nodes run clockwise (a tetrahedron: whose volume is negative), cells read) of a plane mesh of triangles
    and quadrilaterals or of a mesh of tetrahedra, any degree (VTK order: the corners first); (0, 0) for other cells."""
    import numpy as np
    X = np.asarray(X, float)
    neg = read = 0
    by_len: dict = {}
    for c in cells:
        by_len.setdefault(len(c), []).append(c)
    for n, cs in by_len.items():
        P = X[np.asarray(cs, int)]
        if X.shape[1] == 2 and n in (3, 6, 10, 4, 8, 9, 16):
            q = P[:, :3 if n in (3, 6, 10) else 4]
            r = np.roll(q, -1, axis=1)
            m = (q[..., 0] * r[..., 1] - r[..., 0] * q[..., 1]).sum(axis=1)
        elif X.shape[1] == 3 and n in (4, 10) and np.ptp(X[:, 2]) > 0:
            m = np.linalg.det(P[:, 1:4] - P[:, :1])
        else:
            continue
        neg += int((m < 0).sum())
        read += len(cs)
    return neg, read


def _signed_cells_note(s, levels, side: str = "") -> str:
    """'' UNLESS THE CODE THAT RAN THE SIDE TAKES A CELL'S SIGN (_SIGNED_CELLS) AND ITS DUMPED CELLS HOLD CLOCKWISE ONES;
    then that count per level, what the code does with them, and the code's own mend. Said beside a failed equation check
    alone. Measured, development round 11: three runs of one supplied mesh type handed in a field built on 127 of 290, 510
    of 1094 and 2062 of 4273 such triangles, and three more gave up; each had been told of it, once, in the text served
    before its first script, and the failed check at the end named the source, the coefficient and the assembly."""
    from core import catalogue_inputs as _CI
    said = _SIGNED_CELLS.get(_code_that_ran(s.dir, side))
    if not said:
        return ""
    found = []
    for k in levels:
        try:
            cells, _deg = _CI.level_cells(s, k)
            neg, read = _clockwise_cells(_CI.level_points(s, k, _CI._coords(*s.dumps[k])), cells)
        except Exception:                                    # noqa: BLE001
            continue
        if neg:
            found.append(f"{neg} of {read} at level {k}")
    if not found:
        return ""
    does, mend = said
    return (f" MEASURED ON YOUR DUMPED CELLS: clockwise are {', '.join(found)}. {does}. Where your script gives the solver "
            f"these cells as they stand, that is a defect of every level; its mend: {mend}.")


def _residual_place_note(s, levels, fld, cols, equation) -> str:
    """'' UNLESS THE RESIDUAL OF THE FAILED EQUATION IS FORMED CELL BY CELL (core.catalogue_inputs.residual_near_boundary:
    a form whose integrand is the residual r times the test function); then, for each level, the share of the integral
    of r^2 that the cells touching the boundary hold, beside their share of the cells; and where they hold most of it
    (more than half: what "most" means, no tuned share) at every level, the cause class that marks, the check having
    failed (its residual does not fall as a field solving the equation makes it fall). Said beside a failed equation
    check alone. Measured, development round 16: a Navier-Stokes field whose pressure space held the value 0 on the
    whole boundary, which its problem does not state, kept 85 %, 87 % and 89 % of |div u_h|^2 in the cells touching the
    boundary, 40 %, 21 % and 11 % of the cells, and the failed check named the source, the coefficient and the
    assembly; a right field of that problem keeps 67 %, 43 % and 25 % there."""
    if not equation:
        return ""
    from core import catalogue_inputs as _CI
    got = _CI.residual_near_boundary(s, levels, fld, cols, equation)
    if not got:
        return ""
    each = "; ".join((f"{100 * b:.0f} % at level {lvl}, where they are {100 * c:.0f} % of the cells" if i == 0 else
                      f"{100 * b:.0f} % at level {lvl}, where they are {100 * c:.0f} %") for i, (lvl, b, c) in enumerate(got))
    said = (f" WHERE ITS RESIDUAL LIES: of the integral of r^2, r the residual of {equation} at each point (a(u_h; v) - "
            f"l(v) is the integral of r v), the cells that touch the boundary hold {each}.")
    if all(b > 0.5 for _lvl, b, _c in got):
        said += (" Most of it lies in those cells at every level, and the check's residual does not fall as it does for "
                 "a field that solves the equation: that points to a condition on the boundary that the problem does "
                 "not state, for example a Dirichlet condition set on the space of a field for which the problem gives no "
                 "boundary data, such as the pressure.")
    return said


def _judged_on(note: str) -> str:
    """The joint between a failed equation check's opening and what it was judged on: ', judged on ', with a measured fact
    of the side's cells (_signed_cells_note) between them where there is one: before the long reason, whose end a step
    that quotes the finding cuts."""
    return f".{note} The check was judged on " if note else ", judged on "


def _catalogue_weak_form_findings(work: Path, side_dir: Path, side: str, since=None, op=None) -> list[dict]:
    """The catalogue's weak-form checks of one side's fields (core.catalogue_inputs.weak_form_check over the levels
    its dumps hold), as findings in the words the agent was told before: a FAIL says the field does not satisfy the
    equation its config states and ranks with the result defects, a PASS says it satisfies it, a check that could
    not run is NOT CHECKED with its reason."""
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    out: list[dict] = []
    seq = f"equation check side {side}"
    try:
        s = _CI.read_sides(work, [side_dir], since=since)[0]
    except Exception as exc:                                 # noqa: BLE001
        return [{"sequence": seq, "values": [], "priority": 26, "informational": True,
                 "finding": f"SIDE {side}'S FIELD COULD NOT BE READ FOR ITS EQUATION CHECK ({type(exc).__name__})."}]
    levels = sorted(s.dumps)
    if not levels:
        return out
    # THE ONE RULE (_undetermined_of): a side whose problem or declaration is not determined is judged against neither
    # statement; its equation check says NOT CHECKED with the reason, as couple_levels' and the catalogue's do; and
    # through a dump at the deformed (current) coordinates no check judges the field (current_coordinates_why), nor the
    # levels as one where a coupling that did not converge wrote one level's files (unconverged_why)
    _und = _CI.undetermined_why(s, levels) or _CI.current_coordinates_why(s, levels) or _CI.unconverged_why(s, levels)
    # BUT FOR A FAILURE THAT HOLDS UNDER EVERY READING OF CONTRADICTED PRINT DIGITS (the catalogue's one rule,
    # catalogue_inputs.failing_under_every_reading): the side's checks as the catalogue makes them, at each reading
    _found = _CI.failing_under_every_reading(
        [s], levels, lambda read: _CI.side_checks(read[id(s)], levels, work)[0]) if _und else None
    try:
        op_txt = _op_text(op) if op and not op.get("missing") and "k" in op and "reaction" in op else ""
    except Exception:                                        # noqa: BLE001
        op_txt = ""
    on = f"its own mesh dumps ({Path(side_dir).name}/field_level<k>.csv)"
    newer = _dumps_newer_than_the_files(side_dir, work)
    # a tensor side's own discrete system, rebuilt (pde_consistency.check_levels_discrete), is said beside the weak
    # identity with its numbers; it decides nothing (the weak identity decides, one rule)
    disc = ""
    if op_txt and op.get("k_tensor"):
        try:
            _d = _discrete_verdict(op, since)
            disc = (" The discrete check: " + str(_d.get("explanation") or "")) if _d else ""
        except Exception:                                    # noqa: BLE001
            disc = ""
    for fld, cols in _CI.CF.fields_of(s.dumps[levels[0]][0]).items():
        # A VECTOR FIELD OF AN ELASTIC SIDE IS ITS DISPLACEMENT, judged against the momentum equation its config
        # states; the scalar operator labels a scalar field only (until 7 Nov 2026 a thermo-elastic side's
        # displacement was labelled with its heat equation)
        mom = bool(op and op.get("elastic") and len(cols) > 1)
        for c in (_CI.with_held([_CC.Check("weak_form", _CI._subject(s.name, fld), _CC.NOT_CHECKABLE, _und)], _found)
                  if _und else _CI.weak_form_check(s, levels, fld, cols, work)):
            why = c.reason[len("the equation: "):] if c.reason.startswith("the equation: ") else c.reason
            if mom:
                out.extend(_catalogue_momentum_finding(c, side, on, why, op, since, newer,
                                                       f"momentum check side {side}",
                                                       judged=(s, levels, fld, cols, work)))
                continue
            eq = (op_txt if len(cols) == 1 else "") or str(c.numbers.get("equation") or "its declared equation")
            fname = f"SIDE {side}'S FIELD" + (f" {fld}" if fld not in ("u", "") else "")
            head = f"SIDE {side}" + (f"'S FIELD {fld}" if fld not in ("u", "") else "")
            if c.status == _CC.PASS:
                out.append({"sequence": seq, "values": c.numbers.get("residuals") or [], "priority": 26,
                            "informational": True, "finding": (
                    f"{head} SATISFIES ITS OWN EQUATION {eq}, judged on {on}: {why}.{disc} This measures "
                    f"the residual of the equation your config states, with the source you gave it, across the "
                    f"levels; it compares the field with no reference solution.")})
            elif c.status == _CC.FAIL:
                out.append({"sequence": seq, "priority": 5, "values": c.numbers.get("residuals") or [],
                            "finding": (
                    f"{fname} DOES NOT SATISFY THE EQUATION ITS OWN CONFIG STATES ({eq})"
                    + _judged_on(_load_cause(s, levels, fld, cols, work, c.numbers.get("equation"))
                                 + _signed_cells_note(s, levels, side)
                                 + _residual_place_note(s, levels, fld, cols, c.numbers.get("equation")))
                    + f"{on}: {why}.{disc} " + _LOOK
                    + " Check too whether the linear system was SOLVED at all, and whether the domain your config.json "
                    "states is your mesh's (the weak form is integrated over the declared domain: a notch or a removed "
                    "part is stated as regions, or as boundary)."
                    + (" These dumps are NEWER than the per-level files you delivered: they come from a later "
                       "run than those files; write the delivered files and the dumps from the same run, then "
                       "check again." if newer else ""))})
            elif c.status == _CC.NOT_CHECKABLE:
                out.append({"sequence": seq, "values": [], "priority": 26, "informational": True,
                            "finding": (f"SIDE {side}'S EQUATION CHECK" + (f" OF FIELD {fld}" if fld not in ("u", "") else "")
                                        + f" COULD NOT JUDGE IT (NOT CHECKED): {why}.")})
    return out


_LOOK = ("Look at the source term first -- a sign, a missing term, or an expression evaluated in element-local "
         "instead of global coordinates -- then the coefficient, then an element-local assembly defect.")


def _catalogue_momentum_finding(c, side: str, on: str, why: str, op: dict, since, newer: bool, seq: str,
                                judged=None) -> list:
    """The catalogue's weak-form check of an elastic side's displacement, in the momentum words: a PASS says it
    satisfies the momentum equation its config states, a FAIL says it does not, with the cause measured on the field
    where one fits (_momentum_cause: `judged` is what the check judged, the side as the catalogue read it, its levels,
    the field with its columns and the work folder), a check that could not run is NOT CHECKED with its reason. The
    body force is named by the components the field has (source_ux, source_uy, and source_uz in three dimensions)."""
    from core import consistency as _CC
    eq = _momentum_op_text(op["elastic"])
    _s, _levels, _fld, _cols, _work = judged if judged else (None, None, "", None, None)
    _forces = ", ".join(_BODY_FORCE_KEYS[:len(_cols)] if _cols and len(_cols) > 1 else _BODY_FORCE_KEYS[:2])
    if c.status == _CC.PASS:
        return [{"sequence": seq, "values": c.numbers.get("residuals") or [], "priority": 26, "informational": True,
                 "finding": (
            f"SIDE {side}'S DISPLACEMENT SATISFIES ITS OWN MOMENTUM EQUATION {eq}, judged on {on}: {why}. This "
            f"measures the residual of the equation your config states, with the body force and the temperature you "
            f"gave it; it compares your displacement with no reference solution.")}]
    if c.status == _CC.FAIL:
        return [{"sequence": seq, "priority": 5, "values": c.numbers.get("residuals") or [], "finding": (
            f"SIDE {side}'S DISPLACEMENT DOES NOT SATISFY THE MOMENTUM EQUATION ITS OWN CONFIG STATES ({eq})"
            + _judged_on(_signed_cells_note(_s, _levels, side) if _s is not None and _levels else "")
            + f"{on}: {why}. Refining will not fix this and your convergence study cannot see it."
            + _momentum_cause(op, _s, _levels, _fld, _cols, _work, c.numbers.get("equation"))
            + " Check the stiffness form (2 mu eps(u):eps(v) + lambda div(u) div(v), with eps the SYMMETRIC strain), "
              f"the body force your solve applies against {_forces} in your config, the thermal term if "
              "your side has one (beta and the temperature it multiplies), lambda and mu and which subdomain each "
              "belongs to, and whether the linear system was SOLVED at all."
            + (" These dumps are NEWER than the per-level files you delivered: they come from a later run than those "
               "files; write the delivered files and the dumps from the same run, then check again." if newer else ""))}]
    return [{"sequence": seq, "values": [], "priority": 26, "informational": True,
             "finding": f"SIDE {side}'S MOMENTUM EQUATION CHECK COULD NOT JUDGE IT (NOT CHECKED): {why}."}]


def equation_findings(work: Path, since=None) -> list[dict]:
    """Does each side's delivered field satisfy the equation that side states?

    NOT VOLUNTARY, FOR THE REASON THE SIGN CHECK IS NOT. `verify_pde_consistency`
    is the only check that separates a field converging cleanly to the RIGHT
    function from one converging just as cleanly to a wrong one -- a refinement
    study cannot, and the run's own mesh-independence verdict fires on half the
    correct runs. Measured across every coupled cell on disk: 1118 runs, the
    tool called in ONE. Two wordings of the invitation were tried and measured
    (2 calls against 14 asks, then 0 against 7). So it is computed here, from
    files the agent already wrote, and reported whether or not anyone asks.

    It judges the field against the operator the AGENT'S OWN config.json
    states, so it is a self-consistency check and leaks nothing: no task file,
    no key, no reference solution. A side whose config does not state the
    operator is told which key is missing rather than guessed at.
    """
    out: list[dict] = []
    _by_catalogue: set = set()             # the sides the catalogue's weak-form check judged
    _EQS = "the steady scalar equation -div(k grad u) + c u = f and the elastic momentum equation only"
    for side, op in sorted(_side_operators(work).items()):
        # A SIDE WHOSE OWN DUMPS THE CATALOGUE READS is judged by the catalogue's weak-form check (one engine, one
        # rule, every declared equation, the domain its config.json declares: core.catalogue_inputs.weak_form_check)
        # (a side whose dumps the catalogue cannot read as levels is told by the path below what it lacks)
        if any(Path(op["dir"]).glob("field_level*.csv")):
            _cat = _catalogue_weak_form_findings(work, Path(op["dir"]), side, since, op)
            if _cat:
                out.extend(_cat)
                _by_catalogue.add(side)
                continue
        if op.get("fluid"):
            out.append({"sequence": f"equation check side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": _not_judged_as_fluid(
                            f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION", op["fluid"], _EQS)})
            continue
        if op.get("scalar_na") or op.get("dsmc"):
            continue
        if op.get("three_d"):
            out.append({"sequence": f"equation check side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": _not_judged_in_3d(side, "FIELD")})
            continue
        _tm = _transient_marks(op["dir"])
        if _tm:
            out.append(_transient_note(side, _tm))
            continue
        if op.get("missing") and op.get("vector"):
            # A SIDE THAT EXCHANGES A DISPLACEMENT IS ASKED FOR ITS MOMENTUM DATA. Measured on three
            # coupled rounds: every FEBio elastic side was told its config.json lacked "k" and
            # "source_expr", keys of a heat equation its problem does not have.
            out.append({"sequence": f"equation check side {side}", "values": [], "priority": 26,
                        "informational": True, "finding": (
                f"SIDE {side}'S DISPLACEMENT WAS NOT CHECKED AGAINST ITS MOMENTUM EQUATION: it exchanges a "
                f"vector, and its ./config.json does not state its box (x0, x1, y0, y1), its material (E "
                f"and nu, or lam and mu) and its body force (source_ux, source_uy; \"0\" when there is "
                f"none) -- the numbers your code solves with. The elastic contracts read them from that "
                f"file; with them this audit judges the delivered displacement against them.")})
            continue
        if op.get("missing"):
            _kd = _k_not_one_number(op["dir"])
            # WHAT ONE BOX AND ONE k CANNOT STATE IS NOT ASKED FOR (measured: sides with
            # several materials were told to state "the coefficient k").
            _cs = ""      # the domain is the one config.json declares (box or regions): nothing is inferred
            if _cs:
                out.append({"sequence": f"equation check side {side}", "values": [],
                            "priority": 26, "informational": True, "finding": (
                    f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: {_cs}. This "
                    f"check judges -div(k grad u) = f with one k over one box, so it does not judge "
                    f"this side, and no key in its config.json changes that.")})
                continue
            out.append({
                "sequence": f"equation check side {side}", "values": [],
                "priority": 26, "informational": True,
                "finding": (
                    f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: "
                    f"its ./config.json states k as {_kd}. This check judges -div(K grad u) = f "
                    f"with one K over one box -- one number, or one 2x2 matrix [[kxx, kxy], [kyx, "
                    f"kyy]] (four numbers row by row read the same) -- so it does not judge a "
                    f"coefficient stated another way or one that varies by region."
                    if _kd else
                    f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: "
                    f"its ./config.json does not state {', '.join(op['missing'])}."
                    + (" Its script's F_SRC is not read by this check." if _f_src_in_script(op["dir"])
                       and any(m.startswith("source_expr") for m in op["missing"]) else "")
                    + f" State there the subdomain box (x0, x1, y0, y1), the coefficient "
                    f"k, the reaction (0 when there is none) and source_expr -- the "
                    f"numbers your code SOLVES with. The NGSolve, scikit-fem, FEniCSx, deal.II and "
                    f"Kratos-Neumann heat contracts read the box, k and source_expr from "
                    f"that file, and the NGSolve and deal.II ones the reaction too; a side that keeps them "
                    f"as constants in its code must state the same numbers there. With them "
                    f"this audit checks the delivered field against the equation you "
                    f"implemented, which is the one check that separates a field converging "
                    f"to the right function from one converging to a wrong one. It judges "
                    f"STEADY sides only; a time-dependent side is not judged. An ELASTIC "
                    f"side states lam and mu (or E and nu) and source_ux, source_uy instead, "
                    f"and is judged against its momentum equation.")})
            continue
        sets: list = []                     # the delivered files declare no cells: not judged here (see above)
        dumps = _dump_level_sets(op["dir"], op["box"], "scalar", op.get("field"), since)
        # EACH LEVEL'S OWN DISCRETE SYSTEM, rebuilt from its dump: its normwise backward error
        # confirms a tensor side (SOLVES ITS DISCRETE SYSTEM) and condemns nothing (pde_consistency.
        # check_levels_discrete); the weak residual over the levels decides.
        _disc = _discrete_verdict(op, since)
        _factor = False
        if len(dumps) < 2 and not _factor:
            _nf = nonfinite_field_findings(work, dirs=[op["dir"]], since=since, scan=False)
            _files = list(op["dir"].glob("field_level*.csv"))
            _have = len(_files)
            _cut = _cutoff_for(op["dir"], since)
            try:
                _old = sum(1 for q in _files if _cut is not None and q.stat().st_mtime < _cut)
            except OSError:
                _old = 0
            out.append({
                "sequence": f"equation check side {side}", "values": [],
                "priority": 26, "informational": True,
                "finding": (
                    f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: "
                    + (f"its {_have} mesh dump(s) in {op['dir'].name}/ hold non-finite values, "
                       f"so there is no field to judge (see the finding that names them)."
                       if _nf else
                       f"its {_have} mesh dump(s) in {op['dir'].name}/ give {len(dumps)} "
                       f"level(s) this check can use: "
                       + "; ".join(
                           ([f"{_old} older than this run's script and config"] if _old else [])
                           + ([f"{_have - _old - len(dumps)} not readable as rows of x, y and "
                               f"the field on its box {op['box']}"
                               + "".join(f" ({u})" for u in [_unread_dumps(op["dir"], work)] if u)]
                              if _have - _old - len(dumps) > 0 else []))
                       + "."
                       if _have >= 2 else
                       f"fewer than two of its own mesh dumps (field_level<k>.csv in "
                       f"{op['dir'].name}/) were found. The served contracts write the dumps, and "
                       f"the cells_level<k>.json beside each, at every level run; the check reads "
                       f"each level's field on the cells that level declares."))})
            continue
        # ONE SET OF CHECKS (D5, 7 Nov 2026): two or more dumps the catalogue read no level of (its reader takes each
        # level's field_level<k>.csv with the cells it declares in cells_level<k>.json) are not judged by the audit's
        # own older weak identity either, a re-judgment of what the catalogue judges, on levels it could not read
        out.append({"sequence": f"equation check side {side}", "values": [], "priority": 26,
                    "informational": True, "finding": (
            f"SIDE {side}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION (NOT CHECKED): the catalogue reads a "
            f"side's levels from its field_level<k>.csv dumps with the cells each declares in cells_level<k>.json, "
            f"and it read no level of {op['dir'].name}/'s {len(dumps)} dumps: "
            + (_unread_dumps(op["dir"], work) or "declare each level's cells beside its dump") + ".")})

    # ONE SET OF CHECKS (D5, main's F3, 7 Nov 2026): an elastic side's displacement is judged by the catalogue's
    # weak-form check above (its FAIL carries the cause measured on the field, _momentum_cause); a side the catalogue
    # judged no level of is told why (_momentum_not_checked). The momentum stencil gives no verdict of its own.
    for side, op in sorted(_side_operators(work).items()):
        if not op.get("three_d") and not op.get("fluid") and side not in _by_catalogue:
            out.extend(_momentum_not_checked(work, side, op, since))
    # A SIDE WITH NO config.json WAS PASSED OVER IN SILENCE. couple_levels hands
    # each level its keys through the environment and writes no file, so a side
    # whose problem data sit in its code has nothing here to be judged against
    # -- and a clean audit of it read as a checked one.
    stated = set(_side_operators(work))
    for d in _side_dirs(work):
        if d.name in stated or not (d / "exports.json").is_file():
            continue
        if _dumps_are_3d(d):
            out.append({"sequence": f"equation check side {d.name}", "values": [], "priority": 26,
                        "informational": True, "finding": _not_judged_in_3d(d.name, "FIELD")})
            continue
        _cs = ""      # the domain is the one config.json declares: nothing is inferred
        if _cs:
            out.append({"sequence": f"equation check side {d.name}", "values": [],
                        "priority": 26, "informational": True, "finding": (
                f"SIDE {d.name}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: {_cs}. This "
                f"check judges -div(k grad u) = f with one k over one box, so it does not judge "
                f"this side, and no key in a config.json changes that.")})
            continue
        out.append({
            "sequence": f"equation check side {d.name}", "values": [],
            "priority": 26, "informational": True,
            "finding": (
                f"SIDE {d.name}'S FIELD WAS NOT CHECKED AGAINST ITS OWN EQUATION: that "
                f"directory has no ./config.json stating the problem it solved, so this "
                f"audit had nothing to judge the field against. State there the subdomain box "
                f"(x0, x1, y0, y1) and the equation's data -- k, reaction and source_expr for a "
                f"scalar side; lam and mu (or E and nu) with source_ux and source_uy for an "
                f"elastic one. The NGSolve, scikit-fem, FEniCSx, deal.II and Kratos-Neumann heat "
                f"contracts read the box, k and source_expr from that file; the scikit-fem, "
                f"FEniCSx, NGSolve and DUNE elastic contracts read the box and those elastic "
                f"keys; a flow states its \"equation\" (stokes or navier_stokes) with its viscosity and body "
                f"force; a time-dependent side states its time interval (t0, t_end), its initial data (initial) "
                f"and its time_scheme. Data typed only into the code cannot be checked.")})
    return out


def wrong_level_run_log_findings(work: Path) -> list[dict]:
    """A run log that is a copy of ANOTHER level's console. Measured (round 29): four cells coupled
    three refined levels (consoles 54, 187, 693 dofs) and handed in run logs reading 54 at every
    level -- graded as an unchanged mesh. Compares each run_level<k>_<side>.log's NDOF line with the
    side's captured participant_output_level<k>.log and names the file to copy."""
    import re as _re
    out = []
    # the grader reads the FIRST canonical `NDOF = <n>` line of a run log; so does this check
    dof_any = _re.compile(r"^\s*NDOF\s*=\s*(\d+)\s*$", _re.M)
    consoles = {}
    for q in work.rglob("participant_output_level*.log"):
        if _SCRATCH & set(q.relative_to(work).parts[:-1]):
            continue
        m = _re.search(r"participant_output_level(\d+)\.log$", q.name)
        if not m:
            continue
        side_dir = q.parent.name
        try:
            vals = dof_any.findall(q.read_text(errors="ignore"))
        except OSError:
            continue
        if vals:
            consoles.setdefault(int(m.group(1)), {})[side_dir] = (vals[0], q)
    if not consoles:
        return out
    for q in _level_logs(work):
        m = _LEVEL_FILE.match(q.name)
        if not m or not m.group("side"):
            continue
        k, side = int(m.group("k")), m.group("side")
        try:
            vals = dof_any.findall(q.read_text(errors="ignore"))
        except OSError:
            continue
        if not vals or k not in consoles:
            continue
        # the side's console dir: a directory whose name ends with the side letter (side_A, A, sideA ...)
        match = [(d, v) for d, v in consoles[k].items() if d.lower().rstrip("/").endswith(side.lower())]
        if len(match) != 1:
            continue
        d, (ndof, cpath) = match[0]
        if vals[0] != ndof:
            other = [j for j, sides in consoles.items() if sides.get(d, (None,))[0] == vals[0]]
            out.append({"sequence": f"run log level {k} side {side}", "values": [], "priority": 20,
                        "finding": (f"RUN LOG FROM THE WRONG LEVEL: {q.relative_to(work)} carries NDOF {vals[0]} while "
                                    f"side {side}'s captured console for level {k} says NDOF {ndof}"
                                    + (f" -- it is level {other[0]}'s console" if other else "")
                                    + f". Copy {cpath.relative_to(work)} over it verbatim; a run log from another level "
                                    "reads as an unchanged mesh and sinks the whole mesh sequence.")})
    return out


_WORKER_SEES_ONLY_THE_BRIEF = (  # kept for reference; the briefs now carry a <...> block instead
    "THE WORKER SEES ONLY THIS BRIEF, NOT YOUR TASK: paste that subdomain's data from your task into it verbatim -- geometry and interface position, equations and coefficients, source terms as written, boundary values, the level-1 mesh, and the file names your task prescribes for this side. ")


def coupled_ladder(work: Path, converged_now: bool = False) -> dict | None:
    """The next unmet step of a partitioned coupled run, read from the files,
    addressed by the authoring rule (authoring): a step of a side's script to its
    author -- a worker where the sides are coupled, the task holder where one side
    has no partner -- and a step of the coupling or of the hand-in to the task
    holder, for every number of sides.

    A small model that sees the whole job at once judges it too big and gives
    up (measured: 8 of 9 runs in one round, most with 25 minutes left); given
    ONE step whose end is a file it can see, it keeps the served contract and
    finishes the step (measured in single-step trials: 6 of 6 kept it against
    0 of 45 whole-problem runs). So every audit and every couple() reply names
    the next unmet step -- two participant scripts -> each exports standalone
    -> a coupling history per level -> that level's field and interface files
    for both sides -> that level's captured run logs -> the summary -- and
    returns it as a brief. No task knowledge: every
    check reads the agent's own files; the level count is the task's.

    ONE LADDER FOR ANY NUMBER OF SIDES (the third review's T2, 12 Nov 2026):
    the sides are counted from the declarations (declared_sides), never from
    the participant scripts found. One side with no interface is the n = 1
    case of the same steps -- its participant, its standalone run (its
    field_level1.csv), each level run (couple_levels with it as the only
    participant; a level is done by one rule for any n: couple_levels' record
    of every participant's run, and where sides couple the stop test held at
    the history's end: levels_done),
    each level's field file and run log, the summary -- with no partner, no
    coupling history and no interface file. Until then every single-code result
    that followed the one served workflow was told to write a second
    participant.
    """
    import re as _re
    try:
        from blind_eval.evidence import strip_terminal_noise
        sig_pats = solver_line_patterns()
    except Exception:                                   # noqa: BLE001
        sig_pats, strip_terminal_noise = [], (lambda t: t)
    scripts, exports = [], []
    for q in work.rglob("*"):
        if not q.is_file():
            continue
        try:
            rel = q.relative_to(work)
        except ValueError:
            continue
        if _SCRATCH & set(rel.parts[:-1]):
            continue
        if q.suffix == ".py" and ".replaced-" not in q.name and not _is_library(q):
            # (write_participant_contract's backup of a file it replaced is kept
            # for the agent to take back, not run: it was told to "RESTORE THE
            # SERVED CONTRACT" in it)
            try:
                t = q.read_text(errors="ignore")
            except OSError:
                continue
            if "imports.json" in t and "exports.json" in t and not _re.search(
                    r"run_|driver|coupl|orchestr|main_", q.name, _re.I):
                scripts.append(q)          # a participant, not the driver that launches them
        elif q.name == "exports.json":
            try:
                e = json.loads(q.read_text())
                if e.get("normal_fluxes") or e.get("values"):
                    exports.append(q)
            except Exception:                           # noqa: BLE001
                continue
    hist = _history_files(work)
    if not (scripts or exports):
        return None                    # no sign of a partitioned coupling here
    fields = _field_files(work)
    ifaces = _interface_files(work, sided=True)
    logs = _level_logs(work)
    # THE SIDES ARE DECLARED (declared_sides): n of them, coupled where an interface is declared
    _decl = declared_sides(work)
    n_sides, coupled = int(_decl["n"]), bool(_decl["coupled"])
    _one = n_sides == 1                 # the n = 1 case: no partner, no imports, no history, no interface file

    # WHOSE A STEP IS, BY THE AUTHORING RULE with the declared sides put in (authoring): a step of a side's script is
    # its author's, and a step of the coupling, of the hand-in or of the sides' declaration is the task holder's own
    _words = authoring(_decl["sides"], coupled)
    step = _words["step"]
    # STEPS 1 TO 3 ARE ONE TEXT EACH FOR ANY NUMBER OF SIDES (the first level of step 3 too: below), with the words that
    # depend on it put in: the file a side's run alone leaves (authoring's one statement of it: a coupled side its
    # exports.json, one side alone its level-1 field dump), the clause on imports for a side that has a partner
    # (RUN_ALONE), the count, and, where a level is run again, its call (couple_levels with one participant, couple() with
    # coupled sides). Until then each was two literals picked by a flag, which differed by those words
    _left = _words["leaves"]
    _out1 = "./" + _left
    _alone_run = (", " + RUN_ALONE + "," if coupled else "")

    if not n_sides:
        # NOTHING DECLARES A SIDE: how many codes there are, and whether they are coupled, is not stated, and nothing
        # here infers it; the next step is the declaration (a side's config.json, which prepare_coupling writes)
        have = (f"{len(scripts)} participant script(s) found"
                + (f" ({scripts[0].relative_to(work)})" if scripts else ""))
        return step(1, f"DECLARE THE SIDES: {have}, and no problem file (problem_<s>.json) and no side's config.json "
                       f"declares a side, so how many codes there are, and whether they are coupled, is not stated.",
                    "In the folder of EACH side's participant, write ./config.json stating that side's problem -- "
                    "every key of the problem file your task supplies for it, or its domain, equation, coefficients, "
                    "source and boundary data -- and your discretisation (\"element\"), and, for a side that has a "
                    "partner, its interface (\"interface\", \"iface\" or \"interface_legs\"): "
                    "<EACH SIDE'S PROBLEM, COPIED FROM YOUR TASK WORD FOR WORD>. prepare_coupling(sides=[...]) writes "
                    "it with placeholders, for one side or several, in a folder that holds no filled participant. "
                    "CHECK: every participant's folder holds its config.json.", body="declaration", as_is=False)
    if len(scripts) < n_sides:
        have = (f"{len(scripts)} participant script(s) found"
                + (f" ({scripts[0].relative_to(work)})" if scripts else ""))
        _which = ("" if _one else "FIRST " if not scripts else "SECOND " if len(scripts) == 1 else "NEXT ")
        # a coupled side is ONE subdomain: its contract's coupling parts apply, and the data of its subdomain cross to
        # its worker in the step's <...> block; the one side's script is the task holder's own, who may also prepare
        # it with prepare_coupling (the same contract and holes, no imports and no exports: it declares no interface)
        return step(1, f"WRITE THE {_which}PARTICIPANT: {have}.",
                    "Write the participant script of ONE code" + (" for ONE subdomain" if coupled else "")
                    + " in its own directory ./side_<x>: "
                    + ("" if coupled else
                       "prepare_coupling(sides=[{name, solver, work_dir}]) with this one side writes its ./config.json, "
                       "and the served CONTRACT where one is served for it, or ")
                    + "write_participant_contract(solver=<that code>, path=<absolute path of ./side_<x>/participant_<x>.py>, "
                    "variant=<'' for a steady scalar side, else the word for what it solves>) writes the served "
                    "CONTRACT" + (" (imports.json handshake, sign convention, flux recovery, exports schema, export "
                                  "self-check)" if coupled else "")
                    + " and its reply maps each hole and gives that code's facts and traps; fill only "
                    "those hole(s), one fill_hole(path=<that file>, hole=k, code=<your code>) each, with the mesh, "
                    "form, material, source and solve "
                    + ("for this subdomain from THIS DATA, which is all you know of the task: "
                       "<THAT SUBDOMAIN, COPIED FROM YOUR TASK WORD FOR WORD: geometry and interface position; equations "
                       "and coefficients; source terms as written; boundary values; the level-1 mesh; the file names the "
                       "task prescribes for this side>" if coupled else "of your task")
                    + ". Write ./config.json for level 1; "
                    "if the code takes an input deck, run check_input(solver=<that code>, "
                    "input_path=<the deck>) until it names no defect before the binary runs; run "
                    + run_one("participant_<x>.py") + " in ./side_<x>" + _alone_run + f" until {_out1} "
                    f"appears with finite values. CHECK: ./side_<x>/{_left} exists and the script exited 0.",
                    as_is=not coupled)
    # A PARTICIPANT WRITTEN FROM SCRATCH IS THE NEXT STEP, NOT A DETAIL -- JUDGED BY SERVED
    # LINES, the reference the write checks use (participant_lint._served_line_sets and
    # _is_served_contract), with the share it measured said. Measured on three cells: a Neumann
    # side that put zeros in every point load and reported the code could not apply the flux, a
    # Kratos side whose flux condition carried no nodal value and coupled as unresponsive, a
    # thermo-elastic side with no handshake at all; the served self-checks would have refused
    # each export. FOUR COMMENT MARKERS WERE NOT THAT REFERENCE: a side carrying 125 of its 241
    # code lines verbatim, which had run, held its trace and was correct, was told it "carries
    # none of the served contract's lines", and the run restored the empty contract over it.
    # THE DEMAND HOLDS WHEREVER THE SIDE IS NOT THE SERVED CONTRACT, whether or not its script has
    # written an export (development round 4, 20 Nov 2026: it lapsed once a hand-written script had
    # written any exports.json or dump newer than itself, all-zero ones included, and C3 s5's zero-field
    # 4C side turned the ladder from RESTORE to "COUPLE LEVEL 1" while the give-up note in the same reply
    # said that side had not exported; C9 s1 the same). Fires only before the first
    # converged level: a coupling that already converged a level has working scripts.
    # converged_now is couple()'s own word for the call it is replying to, which
    # leaves no history file when it was given no history_path (measured: a run was
    # told to restore the served contract in the reply to its converged coupling).
    # (a level done by the one rule, levels_done: its records and, where sides couple, its stop test)
    _converged_any = bool(converged_now) or bool(levels_done(work, _decl))
    if not _converged_any:
        try:
            from .participant_lint import _is_served_contract, _served_line_sets   # noqa: PLC0415
            _sets = _served_line_sets()
        except Exception:                                   # noqa: BLE001
            _is_served_contract, _sets = None, ()

        unserved = []
        for q in scripts:
            try:
                t = q.read_text(errors="ignore")
            except OSError:
                continue
            if _is_served_contract is None or _is_served_contract(t):
                continue
            have = {ln.strip() for ln in t.splitlines()}
            n, m = max(((len(ls & have), len(ls)) for ls in _sets), key=lambda nm: nm[0] / nm[1], default=(0, 0))
            unserved.append((q, n, m))
        if unserved:
            who = ", ".join(str(q.relative_to(work)) for q, _, _ in unserved[:2])
            share = "; ".join(
                (f"{q.relative_to(work)} carries {n} of the {m} served lines of the contract it is closest "
                 f"to ({n / m:.0%})" if m else f"{q.relative_to(work)} carries no served line")
                for q, n, m in unserved[:2])
            # THE CONTRACT EACH FILE IS CLOSEST TO, WITH THE CALL THAT WRITES IT, AND EVERY PHYSICS
            # WORD. Measured on a fluid-structure round: this brief named one word, 'thermoelastic';
            # two cells then called the writer with 'fsi', got the scalar heat contract over their
            # fluid file, and one wrote down that no fluid-structure contract exists.
            try:
                from .participant_lint import _side_roles                        # noqa: PLC0415
                from .coupling_knowledge import resolve_participant              # noqa: PLC0415
            except Exception:                                   # noqa: BLE001
                _side_roles = resolve_participant = None
            _calls = []
            for q, _n, _m in unserved[:2]:
                try:
                    # the role the write checks read off the file: its own code, then the role whose
                    # own lines it carries (the handshake helpers every contract shares tell none apart)
                    _roles = _side_roles(q.read_text(errors="ignore")) if _side_roles else []
                except OSError:
                    _roles = []
                if len(_roles) != 1:
                    continue                     # no one contract stands out: none is named
                _code, _role = _roles[0]
                _word = "" if _role == "base" else _role
                if resolve_participant is None or resolve_participant(_code, _word)[0] is None:
                    continue
                _calls.append(f"{q.relative_to(work)} is closest to the served {_code} contract"
                              + (f" (variant '{_word}')" if _word else "")
                              + f": write_participant_contract(solver='{_code}'"
                              + (f", variant='{_word}'" if _word else "")
                              + ", path=<absolute path of a NEW file beside it>) writes that contract")
            return step(1, f"RESTORE THE SERVED CONTRACT IN {who}: {share}. A copy of the served contract "
                           f"carries all of them; one written by hand or rewritten does not (measured: such "
                           f"scripts put zeros in every interface load, or coupled as unresponsive, and "
                           f"reported the code could not do it).",
                        f"For {who}: " + ("; ".join(_calls) + ". Otherwise call " if _calls else "call ")
                        + "write_participant_contract(solver=<that code>, path=<absolute path of a NEW file beside "
                        "it>, variant=<the word for what the interface carries: 'thermoelastic' for temperature and "
                        "displacement together, 'elastic' for a displacement, 'transient' for a time-dependent "
                        "problem, '3d' for a three-dimensional domain, 'fsi_fluid' or 'fsi_solid' for a side of a "
                        "fluid-structure pair; '' for a steady scalar one>): it writes the served CONTRACT for this "
                        "code, and its reply maps each hole. Move only your mesh, deck/form, material, source and "
                        "solve into those holes, one fill_hole(path=<the new file>, hole=k, code=<that part of your "
                        "code>) each -- it changes nothing else -- and keep "
                        "every served line, including the EXPORT SELF-CHECK block. "
                        "Then write ./config.json for level 1 and run " + run_one("<the new file's name>")
                        + " in its folder" + _alone_run + f" until {_out1} appears. CHECK: the file contains the "
                        f"served EXPORT SELF-CHECK block and the script exited 0 with {_out1} beside it.")
    dirs_with_export = {q.parent for q in exports}
    # A SIDE THAT WROTE ITS PER-LEVEL DUMPS HAS RUN, whatever became of exports.json
    # (the driver deletes it before every iteration, and a run that deleted it by
    # hand was told "has not exported yet" with three levels on disk -- measured).
    try:
        dirs_with_export |= {d for d in _side_dirs(work)
                             if any(d.glob("field_level*.csv")) or any(d.glob("interface_level*.csv"))}
        # (a participant's own folder counts too: _side_dirs looks one and two levels down, and one side alone may
        # run in the working directory itself, where it leaves its dumps and no exports.json)
        dirs_with_export |= {q.parent for q in scripts if any(q.parent.glob("field_level*.csv"))}
    except Exception:                                       # noqa: BLE001
        pass
    # IN PATH ORDER, AND THE SIDE WHOSE FOLDER SHOWS A STOP FIRST. The folder walk's order decided which
    # side's files were read, and the step named every unrun side as stopped: with side A's logged stop
    # and side B never run, it read "RUN EACH PARTICIPANT STANDALONE" (A's stop unnamed) or "MAKE THE
    # PARTICIPANT RUN in side_A, side_B: ... stopped in Python" (B too), by walk order.
    unrun = sorted((q for q in scripts if q.parent not in dirs_with_export), key=lambda q: str(q))
    if len(dirs_with_export) < n_sides and unrun:
        who = ", ".join(str(q.relative_to(work)) for q in unrun[:2])
        # A 4C SIDE THAT ALREADY RAN THE BINARY: the step is the deck 4C refused, not the
        # whole participant. The side directory holds 4C's own verdict -- its error block
        # in the captured console, the VTU folder of every run that finished, the reaction
        # monitor files -- and the deck defects openPASO can name from the deck text. Put
        # them in the brief, so the worker starts from the defect (measured: a worker
        # handed the whole step again rewrote the deck from scratch and hit the same
        # section a second time). Reads only the agent's own files; writes nothing.
        deck_state, _at = None, None
        for _q in unrun:
            deck_state = _fourc_deck_state(_q.parent, work, _q)
            if deck_state:
                _at = _q
                break
        if deck_state:
            one = str(_at.relative_to(work))
            others = [str(q.relative_to(work)) for q in unrun if q is not _at][:2]
            return step(2, (f"MAKE THE 4C DECK RUN in {one}: " if deck_state.get("fourc", True)
                            else f"MAKE THE PARTICIPANT RUN in {one}: ") + deck_state['what']
                        + (f" ({', '.join(others)} has not written its {_left} yet either.)" if others else ""),
                        f"In the directory of {one}: {deck_state['brief']} Then run {run_one(_at.name)} there "
                        f"again. CHECK: {_out1} appears beside the script with finite values and the script "
                        "exited 0.")
        _run = run_one(unrun[0].name if len(unrun) == 1 else "<its script>")
        return step(2, f"RUN {'EACH' if coupled else 'THE'} PARTICIPANT STANDALONE: {who} has not written its {_left} "
                       f"yet.",
                    f"In the directory of {who}: write ./config.json for level 1; run {_run}" + _alone_run
                    + " with a generous timeout (first runs compile); read the traceback from the top, fix the script, "
                    f"repeat. CHECK: {_out1} appears beside the script with finite values and the script exited 0.")
    rows_by_level: dict[int, int] = {}            # the residuals each level's history holds, said with its step
    for q in hist:
        k = _level_of(q)
        if k is None:
            continue
        rows_by_level[k] = max(rows_by_level.get(k, 0), len(_history_residuals(q)))
    # ONE LEVEL-DONE RULE FOR ANY n (levels_done): couple_levels' record of every participant, and where sides couple
    # the stop test held at the history's end
    done_levels = levels_done(work, _decl)
    def _owned(files, k):
        """({owning side's folder: its declared name}, [the names of the level-k files no side owns]) BY THE ONE
        OWNERSHIP RULE the hand-in check reads (_home_of, the catalogue's owner_of): a result of one side owns
        every file, tagged or not (the tags its files carry stand for it); of several, a file counts for the side whose
        name its tag is, else for the side whose folder holds it, and a file of neither counts for none. Until this the
        steps counted distinct tags: with side B's files under a tag that names no side, the hand-in check said NOT
        CHECKED of them and this ladder said the levels were complete on disk (measured by the math referee on a
        planted layout); and, its files counted only where they carried a tag, a side's own folder holding its files
        untagged gave "field files for no side(s)", and files in the side folders under tags that name no side were
        printed as sides ("field files for ['left', 'right'] side(s)": the referee, ce692609)."""
        own, stray = {}, []
        for q in files:
            if _level_of(q) != k:
                continue
            tag = _side_of(q)
            if _one:
                own.setdefault("-", set()).add(tag or "-")
                continue
            home = _home_of(q, work)
            if home is None:
                stray.append(q.name)
            else:
                own.setdefault(str(home), set()).add(_side_named(home))
        return own, sorted(stray)

    def _side_named(home):
        """The declared side the side folder `home` claims (_claims_side), else the folder's name."""
        return next((x for x in _decl["sides"] if _claims_side(Path(home), x, work)), Path(home).name)

    def _tags(own):
        """The sides that own files (their names), or for one side the tags its files carry."""
        return sorted(set().union(*own.values())) if own else []

    def _console_logs(k):
        """(the level-k run logs that hold a solver's own line, [(run log, capture)] of those that hold none and are the
        console couple_levels kept of their side and level: kept_console_of, the one predicate)."""
        with_console, captured = [], []
        for q in logs:
            if _level_of(q) != k or not (_side_of(q) or _one):      # (with one side an untagged log is that side's)
                continue
            if q.name.startswith("participant_output_level"):
                continue          # the driver's record of the run (the level's done-marker), not the run log handed in
            try:
                txt = strip_terminal_noise(q.read_text(errors="ignore"))
            except Exception:                           # noqa: BLE001
                continue
            if not sig_pats or any(_re.search(pp, txt, _re.IGNORECASE | _re.MULTILINE) for pp in sig_pats):
                with_console.append(q)
                continue
            try:
                cap = kept_console_of(work, q)
                if cap is not None:
                    captured.append((q, cap))
            except Exception:                           # noqa: BLE001
                pass
        return with_console, captured

    for k in done_levels:
        own_f, stray_f = _owned(fields, k)
        own_i, stray_i = _owned(ifaces, k)
        sides_f, sides_i = _tags(own_f), _tags(own_i)
        _stray = stray_f + stray_i
        _no_side = (f"; {', '.join(_stray[:6])}{' and more' if len(_stray) > 6 else ''} "
                    f"name{'s' if len(_stray) == 1 else ''} no side of this result and count{'s' if len(_stray) == 1 else ''} "
                    f"for none" if _stray else "")
        if len(own_f) < n_sides or (coupled and len(own_i) < n_sides):
            # A COUPLED LEVEL WITHOUT ITS PER-LEVEL DUMPS IS RE-RUN, NOT INTERPOLATED FROM NOTHING. Measured
            # (measured on a recorded run): level 1's scripts wrote no interface_level1.csv, the deliverables pass skipped
            # that level's interface files with a warning, and three second-order levels were read as no result.
            _gap = []
            for _sd in sorted({q.parent for q in scripts}):
                try:   # only a side whose script carries the served dump block is expected to leave dumps
                    if not any("field_level" in q.read_text(errors="ignore") for q in _sd.glob("*.py") if not _is_backup(q)):
                        continue
                except OSError:
                    continue
                # the served name or the agent's suffixed variant (an interface dump only where an interface is declared)
                for _stem in ((f"field_level{k}", f"interface_level{k}") if coupled else (f"field_level{k}",)):
                    if not any(_sd.glob(f"{_stem}*.csv")):
                        _gap.append(f"{_sd.name}/{_stem}*.csv")
            if _gap:
                # the level ran (its record is on disk) and left no dump: the served dump block is restored in the script
                # by its author, and the level runs again by the task holder's call (couple_levels with the one
                # participant; couple() with coupled sides, whose dumps include the interface file)
                _again = (f"couple() level {k} again with the same participants" if coupled else
                          f"run level {k} again with couple_levels(participants=<the same one-participant list>, "
                          f"levels=[{k}])")
                _there = (f"both sides' field_level{k}.csv and interface_level{k}.csv exist next to their exports.json"
                          if coupled else f"field_level{k}.csv exists beside the participant")
                return step(3, f"LEVEL {k} {'WAS COUPLED' if coupled else 'RAN'} BUT ITS PER-LEVEL "
                               f"DUMP{'S ARE' if coupled else ' IS'} MISSING ({', '.join(_gap[:4])}): the deliverables "
                               f"cannot be written from {'them' if coupled else 'it'}; the participant that ran level {k} "
                               f"did not carry the served dump block.",
                            f"In {', '.join(sorted({str(q.relative_to(work)) for q in scripts}))}: make sure the served "
                            "block that writes field_level<k>.csv"
                            + (", cells_level<k>.json and interface_level<k>.csv after exports.json" if coupled else
                               " and cells_level<k>.json")
                            + " is present and unchanged (it is part of the contract). CHECK: the block stands in the "
                              "script as served.",
                            then=f"{_again} so its dump{'s appear' if coupled else ' appears'}. CHECK: {_there}.")
            # LEVELS FIRST, DELIVERABLES ONCE -- the ladder says the same as the couple() lead, or the
            # parent copies the ladder's ready-made spawn call and writes level 1's files (measured
            # 2026-09-12: 4 of 4 parents did exactly that while the lead above asked for couple_levels;
            # round 40's C3 6041 lost its third level to the same order). The step carries a <...>
            # block for the levels the task prescribes: the worker sees only the brief.
            nxt = max(done_levels) + 1
            # A SIDE WITHOUT LEVEL-TAGGED OUTPUT IS PRESERVED FIRST, INSIDE THE READY-MADE CALL. Measured
            # (a recorded run; parent test 2026-09-13, 2 of 4): a warning after the one-call text did
            # not move the parent; the spawn call it copies must carry the copy step itself.
            _untagged = []
            for _sd in sorted({q.parent for q in scripts}):
                try:
                    _has = [q.name for q in _sd.glob(f"*level{max(done_levels)}*") if not q.name.startswith("participant_output")]
                except OSError:
                    _has = ["?"]
                if not _has:
                    _untagged.append(_sd.name)
            _preserve = ("" if not _untagged else
                         f"FIRST, in {' and '.join(_untagged)}: this level's outputs carry no level tag (no file named with 'level{max(done_levels)}' "
                         f"beside exports.json), and the next level's run reuses the same names and overwrites them -- copy this level's field "
                         f"file(s), VTU folder and interface data to names containing 'level{max(done_levels)}' NOW (or add the served contract's dump "
                         f"block, which writes field_level<k>.csv and interface_level<k>.csv after exports.json); measured: one output prefix for "
                         f"every level leaves identical solution files for every level and no interface file. THEN: ")
            if _one:
                # one side: the same step with no partner, no history and no interface file
                return step(4, f"LEVEL {k}'S DELIVERABLES ARE NOT WRITTEN (run so far: levels {done_levels}; no field "
                               f"file for level {k}). If your task prescribes levels beyond {max(done_levels)}, they come "
                               f"FIRST in ONE couple_levels call -- a level set with one level missing is no result at "
                               f"all -- and the deliverables of ALL levels follow in ONE pass.",
                            _preserve + f"IF THE TASK PRESCRIBES LEVELS BEYOND {max(done_levels)}, START WITH THIS ONE "
                            f"CALL: couple_levels(participants=<the same one-participant list>, levels=[{nxt}, ...every "
                            f"further level the task prescribes]) -- one participant: no history_pattern; every level "
                            f"keeps field_level<k>.csv and participant_output_level<k>.log beside the participant. THEN, for "
                            "EVERY level k, in ONE script that loops over the levels: read the side's field (its per-level "
                            "dump field_level<k>.csv, columns x,y,<field> nodal values), evaluate it at the probe points "
                            "the task prescribes by interpolating inside the element (never nearest node) and write the "
                            "per-level field file the task names. Each value of the field file is "
                            + _own_cell_read(work) + ". " + _own_cell_script(work) + " P: the probe points. "
                            "No NaN and no guess goes into a file. " + _EDGE_AND_GAP + " Write x, y "
                            "and the value columns in the task's order. Then each level's run log: a VERBATIM copy of "
                            "participant_output_level<k>.log beside the participant (never a summary). CHECK: every "
                            "level has its field file and its run log, none of them holds a NaN, and "
                            "audit_results(work_dir) reports no missing-fields and no run-log finding.", body="hand-in")
            return step(4, f"LEVEL {k}'S DELIVERABLES ARE NOT WRITTEN (coupled so far: levels {done_levels}; field files for "
                           f"{sides_f or 'no'} side(s), interface files for {sides_i or 'no'} side(s){_no_side}). If your task "
                           f"prescribes levels beyond {max(done_levels)}, they come FIRST in ONE couple_levels call -- a level set with "
                           f"one level missing is no result at all -- and the deliverables of ALL levels follow in ONE pass.",
                        _preserve + f"IF THE TASK PRESCRIBES LEVELS BEYOND {max(done_levels)}, START WITH THIS ONE CALL: "
                        f"couple_levels(participants={THE_LIST}, levels=[{nxt}, ...every further level the "
                        f"task prescribes], history_pattern='<the task's per-level history file name with {{k}} in place of the level "
                        f"number>') -- every level keeps field_level<k>.csv, interface_level<k>.csv and participant_output_level<k>.log "
                        f"next to each exports.json. THEN, for EVERY coupled level k and EACH side, in ONE script that loops over "
                        "the levels: read that side's converged field (its per-level dumps "
                        "field_level<k>.csv, columns x,y,<field> nodal values, and interface_level<k>.csv, "
                        "columns x,y,<trace>,<flux> at its interface nodes -- NEVER exports.json, which the next "
                        "level overwrites (measured: level 1 rebuilt from exports.json after level 2 is byte-identical "
                        "to level 2)), evaluate it at the probe points the task "
                        "prescribes by interpolating inside the element (never nearest node) and write the "
                        "per-level field file the task names; write the per-level interface file from that "
                        "side's own converged trace and its own outward flux at the prescribed interface "
                        "points -- BOTH from its interface_level<k>.csv (a Dirichlet side's trace there is the "
                        "value it imposed, identical to the partner's export; measured: a trace re-sampled from the "
                        "field file at the boundary was 2x off while the field was right). Each value of the field "
                        "file is "
                        + _own_cell_read(work) + ". " + _own_cell_script(work) + " P: the probe points; the "
                        "columns in the dump's order are T then ux, uy for a thermo-elastic side. "
                        "No NaN and no guess goes into a file. " + _EDGE_AND_GAP + " Write x, y "
                        "and the value columns in the task's order. Then each level's run log per side: a VERBATIM "
                        "copy of participant_output_level<k>.log next to that side's exports.json (never a summary). "
                        "CHECK: every coupled level has both sides' field files, interface files and run logs, none "
                        "of them holds a NaN, and audit_results(work_dir) reports no missing-fields and no run-log "
                        "finding.", body="hand-in")
        # A WRITTEN FILE IS NOT A READABLE ONE. Measured: every level's field file of one side held NaN
        # at the probes its mesh did not reach, and this ladder counted the level as delivered and said
        # "ARE COMPLETE ON DISK" (see _nonfinite_deliverables).
        _nf = _nonfinite_deliverables(work, levels=set(done_levels))
        if any(t["level"] == k for t in _nf):
            _said = "; ".join(f"{t['rel']} at {t['bad']} of {t['rows']} rows" for t in _nf[:6]) + (
                f"; and {len(_nf) - 6} more file(s)" if len(_nf) > 6 else "")
            return step(4, f"THE DELIVERABLES OF LEVEL(S) {sorted({t['level'] for t in _nf})} HOLD NaN OR inf: "
                           f"{_said}. A reader of the result cannot read such a file.",
                        "Write each of these files again from that side's own per-level dumps "
                        "(field_level<k>.csv, its cells_level<k>.json and interface_level<k>.csv next to its "
                        "exports.json) so that no value is NaN or inf: " + ", ".join(t["rel"] for t in _nf[:6])
                        + ", each value " + _own_cell_read(work) + ". " + _own_cell_script(work) + " "
                        + _EDGE_AND_GAP + " Never fill such a row. "
                        "CHECK: audit_results(work_dir) names no NaN or inf in any per-level file.", body="hand-in")
        _with_console, _captured = _console_logs(k)
        own_l, _stray_l = _owned(_with_console, k)          # a log counts for the side that owns it (the one rule)
        sides_l = _tags(own_l)
        # THE COPY THAT IS THERE IS NOT ASKED FOR AGAIN: where every side without such a log has a run log that holds the
        # console kept of its level (run_log_identity_findings names each), the step is what mends it: the code
        # printing by its own route (_code_routes) and the level run again, every such level in one call. Measured: a
        # side's three run logs were byte for byte the captures, its solver set to print nothing, and this step said
        # "copy that file into the run log"
        own_c, _stray_c = _owned([q for q, _c in _captured], k)
        if len(own_l) < n_sides and own_c and len(set(own_l) | set(own_c)) >= n_sides:
            _at = {kk: _console_logs(kk)[1] for kk in done_levels if kk >= k}
            _at = {kk: got for kk, got in _at.items() if got}
            _ks = sorted(_at)
            _logs = sorted({q.name for got in _at.values() for q, _c in got})
            _where = sorted({str(sc.relative_to(work)) for got in _at.values() for _q, _c in got
                             for sc in scripts if sc.parent == _c.parent}
                            or {f"the participant script in {_c.parent.name}" for got in _at.values() for _q, _c in got})
            _many = len(_logs) > 1
            _lv = f"level{'s' if len(_ks) > 1 else ''} {', '.join(str(x) for x in _ks)}"
            _again = (f"couple_levels(participants={THE_LIST}, levels={_ks}, history_pattern='<the task's per-level "
                      f"history file name with {{k}} in place of the level number>')" if coupled else
                      f"couple_levels(participants=<the same one-participant list>, levels={_ks})")
            return step(5, f"THE RUN LOG{'S' if _many else ''} {', '.join(_logs[:6])}"
                           + (f" (+{len(_logs) - 6} more)" if len(_logs) > 6 else "")
                           + f" HOLD{'' if _many else 'S'} THE CONSOLE OF {'THEIR' if _many else 'ITS'} RUN, AND NO LINE "
                           f"ANY SOLVER EMITS: the copy of participant_output_level<k>.log is there ({_lv}), and that "
                           f"console holds no line of the code that ran.",
                        f"In {' and '.join(_where)}: make the code print its own lines to the console (its banner, its "
                        f"iteration lines), and change nothing else; the side's run log of a level is a copy of that "
                        f"console." + _code_routes()
                        + f" CHECK: {run_one('<that script>')}, run in its folder "
                        + (RUN_ON_THE_COUPLINGS_IMPORT if coupled else "as it is")
                        + ", shows a line the code itself prints.",
                        then=f"run {_lv} again in ONE call, {_again}; then steps 4 and 5 for {_lv} again: the "
                             f"level's files from its new dumps, and each run log a copy of the new "
                             f"participant_output_level<k>.log. CHECK: audit_results(work_dir) reports no run-log "
                             f"finding.")
        if len(own_l) < n_sides and _one:
            return step(5, f"CAPTURE LEVEL {k}'S RUN LOG: level {k} has no log holding the solver's own console "
                           f"output.",
                        f"For level {k}: the per-level run log the task names must hold the solver's OWN console "
                        "output (banner, iteration lines) and the DOF-count line that run printed. couple_levels kept the "
                        f"participant's captured console for THIS level as participant_output_level{k}.log beside "
                        "the participant -- copy that file into the run log, with nothing added; never summarise or retype it. CHECK: "
                        "audit_results(work_dir) reports no run-log finding for this level.", body="hand-in")
        if len(own_l) < n_sides:
            # (a side whose run log is that copy already is said so, so that the copy is asked of the others alone)
            _there = sorted(q.name for q, _c in _captured)
            return step(5, f"CAPTURE LEVEL {k}'S RUN LOGS: level {k} has a log holding the solver's own "
                           f"console output for {sides_l or 'no'} side(s)"
                           + (f"; {', '.join(_stray_l[:6])} name{'s' if len(_stray_l) == 1 else ''} no side of this result"
                              if _stray_l else "")
                           + (f"; {', '.join(_there)} hold{'s' if len(_there) == 1 else ''} the console kept of "
                              f"{'its' if len(_there) == 1 else 'their'} side already, and no line any solver emits (no "
                              f"copy is missing there: the run-log finding of that file says what is)" if _there else "")
                           + ".",
                        f"For level {k}, for EACH side: the per-level run log the task names must hold that "
                        "solver's OWN console output (banner, iteration lines) and the DOF-count line that run printed. The "
                        f"coupling tool kept each participant's captured console for THIS level as "
                        f"participant_output_level{k}.log next to its exports.json (participant_output.log is "
                        "only the latest level's) -- copy that file into the run log, with nothing added; never summarise or retype "
                        "it. CHECK: audit_results(work_dir) reports no run-log finding for this level.", body="hand-in")
    next_level = (max(done_levels) + 1) if done_levels else 1
    short = (f" (its history so far has {rows_by_level.get(next_level, 0)} residual(s)"
             + ("" if _coupling_tol_of(work)[0] is not None else
                "; no config.json states \"coupling_tol\", so its stop test cannot be read")
             + ")" if coupled and next_level in rows_by_level else "")          # (one side has no coupling, so no history)
    if _one and done_levels:
        # one side: the same last steps, its levels run by couple_levels with it as the only participant (no history)
        _call = (f"couple_levels(participants=<the same one-participant list>, levels=[{next_level}, ...every further "
                 f"level the task prescribes]) -- one participant: no history_pattern")
        return step(6, f"LEVELS {done_levels} ARE COMPLETE ON DISK. If your task prescribes more levels, run them ALL "
                       f"in ONE call: {_call}. Otherwise write the summary.",
                    f"If the task prescribes a level {next_level}: call {_call}, ONCE. It runs every remaining level "
                    "in that single call: the side gets its level's nx, ny in the environment (every cell count "
                    "doubled to halve h), and each level's field_level<k>.csv and participant_output_level<k>.log "
                    "are written. Then do steps 4 and 5 for every new level. If the task prescribes no further "
                    "level: write the summary file naming ONLY files that exist, then run audit_results(work_dir). "
                    "CHECK: the audit reports no missing level, no invented name and no missing field file.",
                    body="hand-in")
    if done_levels:
        what = (f"LEVELS {done_levels} ARE COMPLETE ON DISK. If your task prescribes more levels, run them ALL "
                f"in ONE call: couple_levels(participants={THE_LIST}, levels=[{next_level}, ...], "
                "history_pattern='<the task's per-level history file name with {k} in place of the level>'). "
                "Otherwise write the summary.")
        brief = (f"If the task prescribes a level {next_level}: call couple_levels(participants={THE_LIST}, "
                 f"levels=[{next_level}, ...every further level the task prescribes], history_pattern='<the task's "
                 "per-level history file name with {k} in place of the level number>') ONCE. It runs every remaining "
                 "level in that single call: each side gets its level's nx, ny in the environment (every cell count "
                 "doubled to halve h), each level warm-starts from the previous one, and each level's history file and "
                 "participant_output_level<k>.log are written; per-level couple() calls cost several calls a level. "
                 "Then do steps 4 and 5 for every new level. "
                 "If the task prescribes no further level: write the summary file naming ONLY files that exist, then run "
                 "audit_results(work_dir). CHECK: the audit reports no missing level, no invented name and no missing "
                 "field file.")
        return step(6, what, brief, body="hand-in")
    if coupled and converged_now and not hist:
        return step(3, "THE COUPLING THIS REPLY ANSWERS CONVERGED, AND NO RESIDUAL-HISTORY FILE EXISTS ON DISK: couple() "
                       "writes one only when it is given history_path, and it was given none, so no level is on disk as "
                       "coupled yet.",
                    "Call couple again with the same participants and history_path=<absolute path of this level's "
                    "residual-history file, the name your task gives>, or run every level in one couple_levels("
                    "participants=<the same list you passed to couple>, levels=[...], history_pattern='<the per-level "
                    "history file name with {k} in place of the level number>') call. CHECK: the residual-history file "
                    "for this level exists with at least two residuals, the last below the coupling tolerance.",
                    body="coupling")
    # STEP 3, THE FIRST LEVEL, ONE TEXT FOR ANY NUMBER OF SIDES, as the instructions, the must-read and prepare_coupling's
    # next step say it: every level the task prescribes in ONE couple_levels call, after the critic's review is on record.
    # The number of sides enters where a coupling does: its history argument and file, the warm start, the interface
    # dump, and the stop test at the history's end (levels_done). Until then the coupled step coupled level 1 with
    # couple() and a history file, then the rest with couple_levels, and named no review
    return step(3, f"{'COUPLE' if coupled else 'RUN'} LEVEL {next_level}{short}: no level is done yet (a level is done when "
                   f"couple_levels has recorded a run of it that ended: participant_output_level<k>.log beside "
                   f"{'each' if coupled else 'the'} participant, returncode 0"
                   + (", and its history's last residual below the coupling tolerance" if coupled else "") + ").",
                f"Call couple_levels(participants={THE_LIST}, levels=[{next_level}, ...every further level the task "
                "prescribes]" + (", history_pattern='<the task's per-level history file name with {k} in place of the level "
                                 "number>')" if coupled else ") -- one participant: no history_pattern")
                + ", ONCE, after the critic's review of the participant" + ("s and their" if coupled else " and its")
                + " output is on record: it " + ("couples each level, warm-started from the one before," if coupled else
                                                "runs each level once")
                + " and keeps each level's field_level<k>.csv" + (", interface_level<k>.csv" if coupled else "")
                + f" and participant_output_level<k>.log beside {'each' if coupled else 'the'} participant"
                + (", and its history file" if coupled else "")
                + ". Read the reply's next_step and fix what it names. CHECK: participant_output_level<k>.log (returncode "
                f"0) and field_level<k>.csv exist beside {'each' if coupled else 'the'} participant"
                + (", and each level's history ends below the coupling tolerance," if coupled else "")
                + " for every level the task prescribes.", body="coupling")


def missing_fields_findings(work: Path) -> list[dict]:
    """A coupling that ran and wrote no field is not a result yet.

    Measured twice on the honest build: a run coupled three real levels
    (driver histories, eight or nine iterations to 1e-7 each), wrote its run
    logs and its residual histories, and handed in with NO per-level field
    file and NO interface file -- once listing invented names, once honestly
    listing only what existed. Nothing in the audit named the missing piece,
    because generic discovery cannot see a family that was never written.
    The agent's own histories and logs are the evidence that the solves ran,
    so the absence of any field file is a finding, not an unknown.
    """
    hist = _history_files(work)
    logs = _level_logs(work)
    if not (hist or logs):
        return []
    if _field_files(work) or _interface_files(work):
        return []
    levels = sorted({_level_of(q) for q in hist + logs if _level_of(q) is not None})
    # THE DUMP'S NAME HOLDING THE POINTS' VALUES (development round 1, 15 Nov 2026): field_level<k>.csv is the name of a
    # side's dump at its mesh nodes, which no per-level file of point values takes; a run that renamed its files of
    # point values to it was told four times that "no per-level field file" existed. Where the folder's
    # field_level<k>.csv files hold one point set at every level, they are named here by their own names.
    _named = sorted(q.name for q in work.glob("field_level*.csv") if re.fullmatch(r"field_level\d+\.csv", q.name))
    _same = _dumps_same_points(work, "", len(_named)) if len(_named) >= 2 else ""
    _as_dump = (f" Your {', '.join(_named)} hold the same points at every level: they are values at points, and "
                f"field_level<k>.csv is the name of your field's dump at the mesh nodes (read with cells_level<k>.json), "
                f"which no file of point values takes; write the values at your task's points under the name your "
                f"task prescribes, and the dump at each level's mesh nodes under field_level<k>.csv." if _same else "")
    if not declared_sides(work)["coupled"]:
        # NOT A COUPLING (declared_sides; the third review's T2): the same finding with no interface file and no history
        return [{"sequence": "no field files", "priority": 15, "values": [], "finding": (
            f"NO PER-LEVEL FILE OF POINT VALUES EXISTS (the per-level files your task prescribes at its points; "
            f"field_level<k>.csv is your field's dump, not one of them), while {len(logs)} per-level run log(s) do "
            f"(levels {levels}). The solve ran and nothing was written at the points your task prescribes, so there "
            f"is no result to check yet. For EACH level: evaluate the converged field at the prescribed probe points "
            f"(interpolate inside the element, never nearest node) and write the per-level file under the name your "
            f"task prescribes. Every number you already have is on disk in your per-level dumps (field_level<k>.csv "
            f"at the mesh nodes); no re-solve is needed." + _as_dump)}]
    return [{"sequence": "no field files", "priority": 15, "values": [], "finding": (
        f"NO PER-LEVEL FILE OF POINT VALUES AND NO INTERFACE FILE EXISTS, while "
        f"{len(hist)} residual history file(s) and {len(logs)} per-level run "
        f"log(s) do (levels {levels}). The coupling ran and nothing was "
        f"written at the points your task prescribes, so there is no result "
        f"to check yet. For EACH level and EACH side: evaluate that side's "
        f"converged field at the prescribed probe points (interpolate inside "
        f"the element, never nearest node) and write the per-level file of point "
        f"values under the name your task prescribes; write the per-level interface file from that side's own "
        f"converged trace and flux at the prescribed interface points. Every "
        f"number you already have is on disk in your participants' per-level "
        f"dumps (field_level<k>.csv, interface_level<k>.csv; exports.json holds "
        f"only the LAST level); no re-solve is needed." + _as_dump)}]


def summary_names_findings(work: Path) -> list[dict]:
    """Every file the summary names must exist. A summary that lists files it
    never wrote reads as invented, whatever the numbers beside it say.

    Measured: one coupled run listed 21 deliverables in its summary -- six
    per-level field files and six interface files among them -- and had
    written none of the twelve; its three residual histories were real. The
    audit at hand-in said nothing about the names, so the run handed in a
    list. No task knowledge is used: the names come from the agent's own
    summary text, and existence is checked by basename anywhere under the
    working directory outside openPASO's scratch.
    """
    import re as _re
    out: list[dict] = []
    sf = _summary_file(work)
    if sf is None or not sf.is_file():
        return out
    try:
        text = sf.read_text(errors="ignore")
    except OSError:
        return out
    # A REPORT THAT SAYS THE WORK WAS NOT COMPLETED CLAIMS NO FILE. Measured: a run
    # whose honest could-not-complete report listed the files it had not made was told
    # its summary "names files that do not exist", and deleted the report twice.
    if _NOT_COMPLETED.search(text):
        return out
    text = _re.sub(r"\b(?:https?|ftp)://\S+", " ", text)      # links are not files
    # A NAME IN A PLAN OR A PATTERN IS NOT A CLAIM. Measured: a summary's "what remains:
    # ... config.json" and the tail "_A.csv" of a pattern written field_level{k}_A.csv
    # were both listed as files the summary claimed and never wrote.
    _plan = _re.compile(r"\b(?:not (?:yet|written|produced|created|generated|saved|done)|never (?:written|"
                        r"produced|created)|missing|remains?|remaining|to ?do|would|will be|should be|"
                        r"planned|pending|could not|cannot|unable|failed to)\b", _re.I)
    names = set()
    for m in _re.finditer(r"[A-Za-z0-9_./-]+\.(?:csv|log|txt|json|vtu|vtk|pvd|yaml|yml|dat|npy|npz)\b", text):
        if m.start() > 0 and text[m.start() - 1] in "}>*]":
            continue                           # the tail of a pattern, not a file name
        _ls = text.rfind("\n", 0, m.start()) + 1
        _le = text.find("\n", m.end())
        if _plan.search(text[_ls:_le if _le >= 0 else len(text)]):
            continue                           # a line that says the file is not there, or not yet
        names.add(m.group(0).strip("`'\"(),;"))
    names = sorted(names)
    names = [n for n in names if n and n != sf.name and not n.startswith(("http", "www."))]
    if not names:
        return out
    present: set = set()
    skipped: dict = {}                     # a name -> the first folder this check skips that holds it
    for q in sorted(work.rglob("*")):
        if not q.is_file():
            continue
        try:
            if _SCRATCH & set(q.relative_to(work).parts[:-1]):
                skipped.setdefault(q.name, str(q.parent.relative_to(work)))
                continue
        except ValueError:
            continue
        present.add(q.name)
    missing = [n for n in names if Path(n).name not in present]
    if not missing:
        return out
    # A NAMED FILE THAT LIES ONLY IN A FOLDER THIS CHECK SKIPS EXISTS: it is said where it lies, and that it belongs in
    # the working directory. Measured 2026-12-05: six level files a run_simulation script had written into its job
    # folder under simulation_outputs were called files that "do not exist anywhere under your working directory".
    there = [n for n in missing if Path(n).name in skipped]
    if there:
        gone = [n for n in missing if n not in there]
        held: dict = {}
        for n in there:
            held.setdefault(skipped[Path(n).name], []).append(n)
        out.append({"sequence": "summary names", "priority": 10, "values": [],
                    "finding": (
            f"YOUR SUMMARY FILE NAMES {len(missing)} FILE(S) THAT ARE NOT IN YOUR WORKING DIRECTORY: "
            f"{', '.join(missing[:8])}" + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
            + f". {len(there)} of them lie only in folders this check does not read as your working directory "
            f"(openPASO's job and scratch folders): "
            + "; ".join(f"{d} holds {', '.join(ns[:8])}" + (f" (+{len(ns) - 8} more)" if len(ns) > 8 else "")
                        for d, ns in held.items())
            + ". A file your summary names belongs in your working directory: copy each one there, or write it "
            "there."
            + (f" {len(gone)} exist nowhere under your working directory: {', '.join(gone[:8])}"
               + (f" (+{len(gone) - 8} more)" if len(gone) > 8 else "")
               + ". A summary that lists files it never wrote is read as invented however real the rest of the work "
               "is. Write every file you name from the numbers you actually have -- or remove the name."
               if gone else ""))})
        return out
    out.append({"sequence": "summary names", "priority": 10, "values": [],
                "finding": (
        f"YOUR SUMMARY FILE NAMES {len(missing)} FILE(S) THAT DO NOT EXIST "
        f"anywhere under your working directory: {', '.join(missing[:8])}"
        + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else "")
        + ". A summary that lists files it never wrote is read as invented "
        "however real the rest of the work is. Write every file you name "
        "from the numbers you actually have -- or remove the name.")})
    return out


# THE LINES A SOLVER LIBRARY PRINTS ITSELF, BEYOND THE EVIDENCE TABLE. The served deal.II program
# prints deal.II's version and git revision, from the library's headers, through deal.II's own log
# stream (`DEAL::deal.II 9.8.0-pre, git revision <sha>`). With a direct solve it prints no other line
# of the library's, and the checks below called its console, passed through verbatim, "your own
# summary" 15 to 23 times per cell of one coupled round (measured). The evidence table now takes
# that line with a revision of 7 to 40 hex digits; this one also takes a build that prints none.
LIBRARY_LINES = (r"^DEAL::deal\.II \d+\.\d+\.\d+[\w.+-]*, git revision [0-9a-f]*[ \t]*$",)


# SCIKIT-FEM'S OWN MESSAGES UNDER A LOGGING FORMAT OF THE SCRIPT'S (development round 1, 15 Nov 2026). scikit-fem logs
# through Python's logging under its module's name, and the evidence table's signatures take logging's default format
# (`INFO:skfem.utils:Solving linear system, shape=(443, 443).`). A script that sets its own format, such as
# logging.basicConfig(format="%(levelname)s: %(message)s"), prints the same messages as
# `INFO: Solving linear system, shape=(443, 443).`; measured on three runs of the round, whose logs the evidence of their
# runs credits to scikit-fem, this audit said they carry "no line any solver emits". The audit's own acceptance (not the
# evidence table) takes scikit-fem's three message forms (skfem 12.0.1: utils.solve, CellBasis/FacetBasis.__init__,
# Form.assemble) after a level name: the shape tuple, the versioned class names and the quoted form name are the
# library's, not a summary's.
LOG_FORM_LINES = (
    r"^[^\n]*\b(?:DEBUG|INFO)\b:?\s+Solving linear system, shape=\(\d+, \d+\)\.[ \t]*$",
    r"^[^\n]*\b(?:DEBUG|INFO)\b:?\s+Initializing \w*Basis\(Mesh\w+, Element\w+\)[ \t]*$",
    r"^[^\n]*\b(?:DEBUG|INFO)\b:?\s+Assembling '\w+'\.[ \t]*$",
)


def solver_line_patterns() -> list:
    """The patterns of a line a solver emits itself: the evidence table's per-code
    signatures plus LIBRARY_LINES and LOG_FORM_LINES (this audit's own acceptance). Empty when the evidence table
    cannot be read."""
    try:
        from blind_eval.evidence import PER_CODE_SIGNATURES      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        return []
    return [p for plist in PER_CODE_SIGNATURES.values() for p in plist] + list(LIBRARY_LINES) + list(LOG_FORM_LINES)


# A CODE'S OWN TIME-STAMPED LOG LINE IS A LINE A CODE PRINTS ITSELF: dolfinx prints its console through spdlog
# (`[2026-09-24 08:41:03.117] [info] Cell type: 0 ...`) and never its own name.
STAMPED_LINE = re.compile(r"^\[\d{4}-\d\d-\d\d[ T][\d:.]+\] \[(?:info|warning|debug|error)\]", re.M)


def code_line_in(text: str, pats=None, stamped: bool = True) -> str:
    """A LINE OF A CONSOLE THAT A CODE PRINTS ITSELF, '' where it holds none: a code's own time-stamped log line
    (STAMPED_LINE; not with `stamped` False, the reading of one code's lines, as that line names no code), else the
    first pattern of a line a solver emits that the text holds (solver_line_patterns, or `pats` where the caller has
    read them), quoted as the whole line it stands on."""
    text = str(text or "")
    pats = solver_line_patterns() if pats is None else pats
    m = STAMPED_LINE.search(text) if stamped else None
    if m is None:
        for p in pats:
            m = re.search(p, text, re.IGNORECASE | re.MULTILINE)
            if m:
                break
    if m is None:
        return ""
    at = m.start() + len(m.group(0)) - len(m.group(0).lstrip())       # the first character of it that is no space
    line = " ".join(text[text.rfind("\n", 0, at) + 1:].split("\n", 1)[0].split()) or " ".join(m.group(0).split())
    # SETTING (a display cap): a quoted line of at most 240 characters
    return (line if len(line) <= 240 else line[:237] + "...") or "?"


# WHAT AN AGENT WRITES A RUN'S PROGRAM IN: Python, shell, Julia, C++
_PROGRAM_SUFFIXES = (".py", ".sh", ".jl", ".cc", ".cpp")


def program_texts(folder) -> dict:
    """{path: text} of the programs in a folder and below it (_PROGRAM_SUFFIXES; outside hidden folders, no copy moved
    aside and no copy of openPASO's library)."""
    out: dict = {}
    for q in sorted(Path(folder).rglob("*")):
        if (q.suffix in _PROGRAM_SUFFIXES and not _is_backup(q)
                and not any(p.startswith(".") for p in q.relative_to(folder).parts)):
            try:
                out[q] = q.read_text(errors="replace")
            except OSError:
                continue
    return out


def own_text_line(text: str, programs: dict) -> tuple:
    """(a line of a run log, the program that holds it) WHERE THE LINES OF THE LOG THAT READ AS A CODE'S OWN ARE TEXT OF THE
    AGENT'S OWN PROGRAMS: every line that the audit (STAMPED_LINE, solver_line_patterns) or the early checks
    (workspace_advisor._SOLVER_MARKERS) read as a code's stands word for word in one of `programs` (program_texts), and
    the log holds no word that they do not; ('', '') else. The one reader of it for the audit's run-log finding and the
    early check of a run log. A CONSOLE IS NEVER SUCH A LOG UNLESS PROGRAMS OF ITS FOLDER HOLD EVERY WORD OF IT: what a
    code prints of itself is in no program that runs it. Measured on the 2439 per-level logs of the recorded runs of
    development rounds 11 to 13: true of the nine logs that three runs' scripts had filled with such lines, and of no
    other."""
    try:
        from tools.workspace_advisor import _SOLVER_MARKERS as _marks      # noqa: PLC0415
    except Exception:                                                      # noqa: BLE001
        _marks = ()
    held: dict = {}
    for p in [STAMPED_LINE.pattern] + solver_line_patterns() + [re.escape(m) for m in _marks]:
        for m in re.finditer(p, text, re.IGNORECASE | re.MULTILINE):
            at = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
            line = text[text.rfind("\n", 0, at) + 1:].split("\n", 1)[0].strip()
            if line not in held:
                held[line] = next((q for q, t in programs.items() if line in t), None)
                if held[line] is None:
                    return "", ""
    word = re.compile(r"[^\W\d_]{2,}")                                   # (two letters: the e of a printed number is no word)
    if not held or set(word.findall(text)) - {w for t in programs.values() for w in word.findall(t)}:
        return "", ""
    return next(iter(held.items()))


def own_text_said(name: str, size: int, line: str, program: str) -> str:
    """What the audit and the early check say of a log whose lines of a code are text of the agent's own programs
    (own_text_line): the line, the program that holds it, and the log to hand in."""
    return (f"{name}: THIS LOG HOLDS NO LINE ANY SOLVER EMITS ({size} bytes of your own text): its line `{line}` stands "
            f"word for word in {program}, and every other line of it that reads as a solver's stands in a program of yours "
            f"too. A line your own program writes does not show which code ran. " + _the_log_handed_in(name)
            + _code_routes())


# THE CODES, by the key openPASO's registry gives each (core.registry: the key a side is prepared for), with the name a
# finding or a reply says
CODE_NAMES = {"fenics": "FEniCSx", "fourc": "4C", "ngsolve": "NGSolve", "skfem": "scikit-fem", "dune": "DUNE-fem",
              "dealii": "deal.II", "febio": "FEBio", "kratos": "Kratos", "sparta": "SPARTA"}


def code_name(code: str) -> str:
    """The name of the code whose key is `code` (CODE_NAMES); the key itself where it names no code of the table."""
    return CODE_NAMES.get(str(code or "").strip().lower(), str(code or ""))


def code_line_patterns(code: str) -> list:
    """THE PATTERNS OF A LINE CODE `code` PRINTS ITSELF: its own signatures in the evidence table (blind_eval.evidence.
    PER_CODE_SIGNATURES, under the code's key), with this audit's own acceptance of deal.II's library line (LIBRARY_LINES)
    and of scikit-fem's message forms (LOG_FORM_LINES); [] where the table cannot be read or knows no such code."""
    try:
        from blind_eval.evidence import PER_CODE_SIGNATURES      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        return []
    key = str(code or "").strip().lower()
    return (list(PER_CODE_SIGNATURES.get(key) or []) + (list(LIBRARY_LINES) if key == "dealii" else [])
            + (list(LOG_FORM_LINES) if key == "skfem" else []))


def codes_held(text: str) -> dict:
    """WHICH CODES' OWN LINES A CONSOLE HOLDS: {code key: the first such line, quoted}, in CODE_NAMES' order, each read
    by code_line_in with the code's own patterns alone (code_line_patterns); the time-stamped line, which names no code,
    is no code's here. Measured on the 837 per-level logs of 156 recorded final folders: no log held two codes' lines,
    and each of the 92 logs that held a time-stamped line held FEniCSx's own lines too."""
    out = {}
    for code in CODE_NAMES:
        pats = code_line_patterns(code)
        line = code_line_in(text, pats, stamped=False) if pats else ""
        if line:
            out[code] = line
    return out


# THE KEYS OF config.json THAT NAME A CODE: keys only one code's served contract reads, and which name that code (4C's
# binary and its library path, catalogue_inputs.CONTRACT_KEYS)
_CONFIG_CODE_KEYS = {"fourc_bin": "fourc", "fourc_ld": "fourc"}


def side_declared_code(home, side: str = "") -> tuple:
    """(code key, how the side declares it) OF THE SIDE WHOSE FOLDER IS `home`, declared, never read from its logs:
    the code it was prepared for in this session (core.problem_record.prepared_side_of: side `side` by its name, else
    the side prepared in that folder); where the session holds none, the one code its config.json names
    (_CONFIG_CODE_KEYS) or the served participant contract its script carries names (contract_integrity.contract_of:
    the contract this server wrote or prepared there, or the variant of a code the script carries most of; not the code
    its imports alone name). ('', '') where none is declared, or config.json and the contract name two codes."""
    if home is None:
        return "", ""
    home = Path(home)
    try:
        from core.problem_record import prepared_side_of                # noqa: PLC0415
        p = prepared_side_of(home, side)
    except Exception:                                                    # noqa: BLE001
        p = None
    if p is not None:
        return p.code, f"side {p.side} was prepared for {code_name(p.code)} in this session"
    who = f"side {side}" if side else f"the side in {home.name}"
    named: dict = {}
    try:
        cfg = json.loads((home / "config.json").read_text(errors="replace") or "{}")
    except (OSError, ValueError):
        cfg = {}
    for k, code in _CONFIG_CODE_KEYS.items():
        if isinstance(cfg, dict) and k in cfg:
            named.setdefault(code, f"{who} names {code_name(code)} in its config.json (\"{k}\")")
    try:
        from .contract_integrity import contract_of                    # noqa: PLC0415
    except Exception:                                                    # noqa: BLE001
        contract_of = None
    if contract_of is not None:
        for q in sorted(home.glob("participant*.py")):
            if _is_backup(q):
                continue
            try:
                key, _word, how = contract_of(q, q.read_text(errors="ignore"))
            except Exception:                                            # noqa: BLE001
                continue
            if key and how and not how.startswith(("its code, read from its imports",
                                                   "the variant this server wrote for its code")):
                named.setdefault(key, f"{who} runs {code_name(key)}'s served participant contract ({q.name})")
    if len(named) != 1:
        return "", ""
    return next(iter(named.items()))


def another_code(text: str, declared: str, held: dict | None = None) -> dict:
    """{code key: its first line, quoted} OF THE CODES WHOSE OWN LINES A LOG HOLDS WHERE IT HOLDS NONE OF `declared`'s,
    the code its side is declared for (codes_held, or `held` where the caller has read it); {} where the log holds
    `declared`'s lines or no code's, or nothing is declared. The one rule of a side's logs: the run-log finding here,
    as the run-log check (core.consistency.run_log) every label reads decides it."""
    if not declared:
        return {}
    held = codes_held(text) if held is None else held
    return {} if declared in held else dict(held)


def run_log_facts(logs, home, side: str = "") -> dict:
    """THE RUN-LOG CHECK'S INPUT FOR THE SIDE WHOSE FOLDER IS `home` (core.consistency.run_log), from the logs `logs` a
    door read for it (couple_levels: the consoles it kept of the side's levels): {"side", "home", "declared", "how",
    "logs": {log name: [the keys of the codes whose own lines it holds]}}, the code the side is declared for read as
    for every side (side_declared_code), each log by codes_held."""
    code, how = side_declared_code(home, side)
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        def strip_terminal_noise(t):                              # noqa: E306
            return t
    got: dict = {}
    for q in logs:
        try:
            got[Path(q).name] = list(codes_held(strip_terminal_noise(Path(q).read_text(errors="ignore"))))
        except OSError:
            continue
    return {"side": side or Path(home).name, "home": str(home), "declared": code, "how": how, "logs": got}


# A RUN THAT FAILED, in the words its console ends in: Python's traceback (its error line), a program's own last error
# line (participant_lint._own_last_error: a C++ "what():", a violated condition, the C library's heap check, an
# assertion), or the shell, a launcher or the interpreter saying it could not start the program (measured: `stdbuf -oL
# -eL LD_LIBRARY_PATH=... <binary>` wrote "stdbuf: failed to run command 'LD_LIBRARY_PATH=...': No such file or
# directory" into the run log, exit 127; in the German locale "stdbuf: der Befehl ... konnte nicht ausgefuehrt werden:
# Datei oder Verzeichnis nicht gefunden").
_NOT_STARTED = re.compile(
    r"^(?:[\w./-]*/)?(?:(?:ba|da|z)?sh|stdbuf|timeout|nice|nohup|env|ionice|setsid|mpirun|mpiexec|srun|python[\d.]*)"
    r"\b[^\n]*?(?:failed to run command|command not found|No such file or directory|Permission denied|cannot execute|"
    r"can't open file|konnte nicht ausgeführt werden|Befehl nicht gefunden|Datei oder Verzeichnis nicht gefunden|"
    r"Keine Berechtigung)[^\n]*$", re.M)


def traceback_in(text) -> bool:
    """Whether a console holds a Python traceback, or the SyntaxError Python prints without one."""
    text = str(text or "")
    return "Traceback (most recent call last)" in text or "SyntaxError:" in text


def failed_run_line(content: str) -> str:
    """The line a failed run's console ends in, '' where it holds none: the last error line of a Python traceback, a
    program's own last error line, or a launcher's word that it could not start the program."""
    text = content or ""
    line = ""
    if traceback_in(text):
        errs = re.findall(r"^[ \t]*((?:\w+\.)*\w*(?:Error|Exception|Interrupt|Exit)\b:?[^\n]*)$",
                          text.split("Traceback (most recent call last)")[-1], re.M)
        line = errs[-1] if errs else "Traceback (most recent call last):"
    if not line:
        try:
            from tools.participant_lint import _own_last_error                 # noqa: PLC0415
            line = _own_last_error(text)
        except Exception:                                    # noqa: BLE001
            line = ""
    if not line:
        hit = _NOT_STARTED.findall(text)
        line = hit[-1] if hit else ""
    line = " ".join(line.split())
    # SETTING (a display cap): a quoted line of at most 240 characters
    return line if len(line) <= 240 else line[:237] + "..."


def run_log_holds(text: str, pats=None) -> tuple:
    """WHAT A RUN LOG HOLDS, read from its content alone: (a line of it that a code prints itself, code_line_in; the
    last error line of a failed run in it, failed_run_line), each '' where it holds none. A log with neither and with a
    character other than white space is prose. The one reader of a run log's content, for the run-log finding here and
    the early checks of a run log (tools.workspace_advisor)."""
    return code_line_in(text, pats), failed_run_line(text)


def _capture_kept_for(work: Path, f: Path):
    """THE CONSOLE couple_levels KEPT OF THE LEVEL AND SIDE A RUN LOG IS NAMED FOR (participant_output_level<k>.log
    beside the participant), or None: in the folder of the side the log is (_home_of, the one ownership rule: the side
    its tag names, else the folder that holds it, the working directory of one code included), else in the first
    folder whose name ends with the log's side tag. The second was the only rule of the run-log finding until now,
    and one code whose captures lie in its working directory was told that "no captured console of that side and level
    is on disk" with the console beside the log (measured on four run logs of one result, each byte for byte its
    capture)."""
    k, sd = _level_of(f), _side_of(f)
    if not k:
        return None
    name = f"participant_output_level{k}.log"
    try:
        home = _home_of(f, work)
    except Exception:                                    # noqa: BLE001
        home = None
    if home is not None and (Path(home) / name).is_file():
        return Path(home) / name
    if sd:
        for cand in sorted(Path(work).rglob(name)):
            if cand.parent.name.lower().endswith(sd.lower()):
                return cand
    return None


def kept_console_of(work, f, text=None):
    """THE CONSOLE couple_levels KEPT OF THE SIDE AND LEVEL A RUN LOG IS NAMED FOR, WHERE THE LOG HOLDS IT AND NOTHING
    ELSE: that console's path, else None. The one predicate of "this run log is the kept console", for the run-log
    finding and the ladder's step here (`work`: the result's folder) and for the early check of a run log
    (tools.workspace_advisor._kept_console_of, which passes the log's folder, the only one it knows). The console is
    _capture_kept_for's in `work`. The log holds it where both have the same non-blank lines in the same order after
    terminal noise is stripped, the run-log contract's own line apart (NDOF = <n>, _DOF_LINE: the line a run log adds
    where the console prints none); both files are read alike, each with errors="replace" (`text`: the log as its
    caller read it so, else read here), so that a byte for byte copy holds its console whatever bytes it carries. Until
    this the audit read the log with errors="ignore" and the console with errors="replace", and a copy that carries a
    byte that is no UTF-8 was not its console; on the 187 run logs beside a kept console in the final folders of the
    recorded runs the audit's reading and the early check's said the same of every one (175 hold it, 12 do not)."""
    cap = _capture_kept_for(Path(work), Path(f))
    if cap is None:
        return None
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        def strip_terminal_noise(t):                              # noqa: E306
            return t
    try:
        mine = Path(f).read_text(errors="replace") if text is None else str(text)
        kept = cap.read_text(errors="replace")
    except OSError:
        return None

    def lines(t: str) -> list:
        return [ln.strip() for ln in strip_terminal_noise(t).splitlines() if ln.strip() and not _DOF_LINE.match(ln)]
    own = lines(mine)
    return cap if own and own == lines(kept) else None


def _path_shown(q, work) -> str:
    """A file of the result as a finding names it: its path in the result's folder, else its name."""
    try:
        return str(Path(q).relative_to(work))
    except ValueError:
        return Path(q).name


def _captured_console_text(name: str, level, size: int, capture: str) -> str:
    """The run-log finding of a log that holds the console kept of its side and level and no line any solver emits
    (run_log_identity_findings): what the file is, what mends it (the code's own route, _code_routes, and the level
    run again), and why the log matters."""
    return (f"{name}: THIS LOG IS THE CONSOLE THE RUN OF LEVEL {level} PRINTED, AND IT HOLDS NO LINE ANY SOLVER EMITS "
            f"({size} bytes, the lines of {capture}, the console the coupling tool kept of that side at that level). "
            f"Nothing is left to copy: the side's code has to print. Make it print its own lines to the console (its "
            f"banner, its iteration lines), run level {level} again, and copy the new console into this file. The task "
            f"wants that subdomain's solver console output, captured verbatim, because that is what establishes WHICH "
            f"code ran on that side; a side whose log holds no line of its code cannot be credited to that code however "
            f"right its numbers are." + _code_routes())


def _the_log_handed_in(name: str) -> str:
    """Which log a level hands in, and why: said by the run-log findings of a failed run's console and of an empty
    log."""
    return (f"The log to hand in is the console of the run that produced this level's results, captured verbatim (its "
            f"iteration lines, its banner) by that run's own redirect, `<the run's command> > {name} 2>&1`, with the "
            f"NDOF line: that console establishes WHICH code ran on that side, and a side whose log holds no line of its "
            f"code cannot be credited to that code however right its numbers are.")


def _failed_run_console_text(name: str, size: int, line: str) -> str:
    """The run-log finding of a log that holds a failed run's console and no line any solver emits (run_log_holds, the
    early checks' reader): what the file is, its last error line, and the log to hand in."""
    return (f"{name}: THIS LOG IS THE CONSOLE OF A RUN THAT FAILED, AND IT HOLDS NO LINE ANY SOLVER EMITS ({size} bytes "
            f"whose last error line is `{line}`). " + _the_log_handed_in(name) + _code_routes())


def _empty_log_text(name: str, size: int) -> str:
    """The run-log finding of a log that holds nothing but white space: what the file is, and the log to hand in."""
    return (f"{name}: THIS LOG IS EMPTY, AND IT HOLDS NO LINE ANY SOLVER EMITS ({size} bytes). "
            + _the_log_handed_in(name) + _code_routes())


def _code_routes() -> str:
    """HOW A CODE'S OWN LINES REACH ITS CONSOLE, in the words of the one routes text (tools.workspace_advisor.
    _console_routes: whatever it returns is said, each code's route as that function states it; '' where it cannot be
    read)."""
    try:
        from tools.workspace_advisor import _console_routes          # noqa: PLC0415
        return str(_console_routes() or "")
    except Exception:                                                # noqa: BLE001
        return ""


def _run_log_texts(work: Path) -> list:
    """THE RUN LOGS OF A RESULT'S SIDES, as the run-log findings and the run-log check read them: (path, text) of each
    per-side log (run_level<k>_<side>.log) and of each log of a run-log family (_run_log_kinds) whatever its tag, its
    text with the terminal's noise stripped; [] where the codes' own lines cannot be read."""
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
    except Exception:                                             # noqa: BLE001
        return []
    if not solver_line_patterns():
        return []
    entries = _level_files(work, "log")
    kinds = _run_log_kinds(entries)
    out = []
    for f, kind, _k, _s in entries:
        if not _side_of(f) and kind not in kinds:
            continue
        try:
            out.append((f, strip_terminal_noise(f.read_text(errors="ignore"))))
        except Exception:                                         # noqa: BLE001
            continue
    return out


def side_run_logs(side: str, folders, root=None) -> list:
    """THE RUN LOGS OF SIDE `side` ON DISK, by the names of the per-level logs the checks read for a side's runs
    (_LEVEL_FILE, a .log; _level_files, outside openPASO's own scratch folders): one tagged with the side's name
    (<kind>_level<k>_<side>.log) under one of the side's folders `folders` or under the session's folder `root`, and an
    untagged one (<kind>_level<k>.log, the consoles couple_levels keeps among them) under one of the side's folders.
    The code a side was prepared for holds from the side's first run, the first of these files
    (core.problem_record.record_prepared)."""
    name = str(side or "").strip().lower()
    out: list = []
    for folder, own in [(f, True) for f in folders or [] if f] + ([(root, False)] if root else []):
        try:
            entries = _level_files(Path(folder), "log") if Path(folder).is_dir() else []
        except OSError:
            continue
        for q, _kind, _k, tag in entries:
            if (tag.lower() == name or (own and not tag)) and q not in out:
                out.append(q)
    return out


def _log_declared(work: Path):
    """The reader of the side a run log of `work` is declared for: log -> (code, how, name, home) by
    side_declared_code, the side being the one ownership rule's (_home_of; the log's own folder where no side folder
    owns it), named by the log's tag, else by the problem its folder claims."""
    _declared_of: dict = {}

    def _declared(f: Path) -> tuple:
        try:
            home = _home_of(f, work)
        except Exception:                                # noqa: BLE001
            home = None
        home = Path(home) if home is not None else f.parent
        names = [_side_of(f)] if _side_of(f) else []
        if not names:
            try:
                from core.catalogue_inputs import side_claim as _side_claim   # noqa: PLC0415
                names = list(reversed(_side_claim(home)[0] or []))
            except Exception:                            # noqa: BLE001
                names = []
        key = (str(home), tuple(n.lower() for n in names))
        if key not in _declared_of:
            got = ("", "", "", str(home))
            for n in names or [""]:
                got = (*side_declared_code(home, n), n or home.name, str(home))
                if got[0]:
                    break
            _declared_of[key] = got
        return _declared_of[key]
    return _declared


def run_log_groups(work: Path) -> list:
    """THE RUN-LOG CHECK'S INPUT FOR A RESULT'S FOLDER `work` (core.consistency.run_log), the logs the run-log findings
    read (_run_log_texts): per side whose logs hold any code's own lines, {"side", "home", "declared", "how", "logs":
    {log name: [the keys of the codes whose own lines it holds]}}, the side and its declared code read for each log as
    the run-log findings read them (_log_declared). The hand-in audit's catalogue reads them (catalogue_findings)."""
    declared = _log_declared(work)
    by: dict = {}
    programs = program_texts(work)
    for f, text in _run_log_texts(work):
        held = codes_held(text)
        if not held or own_text_line(text, programs)[0]:             # (text of the agent's own programs: no code's line)
            continue
        code, how, side, home = declared(f)
        e = by.setdefault((side, code, how, home), {"side": side, "home": home, "declared": code, "how": how,
                                                    "logs": {}})
        name = f.name if f.name not in e["logs"] else str(f.relative_to(work)) if f.is_relative_to(work) else str(f)
        e["logs"][name] = list(held)
    return list(by.values())


def run_log_identity_findings(work: Path) -> list[dict]:
    """A per-level run log must carry the named solver's OWN console output.

    A side is credited to a code only when its log holds a line that code
    emits (a solver-iteration line, a banner with a number). A log of the
    agent's own summary -- `NDOF = 54`, `solve completed`, `max|u| = ...` --
    is prose, and a side whose log is prose cannot be credited to that code
    however right its numbers are. Measured on one real coupled run: a side
    labelled DUNE-fem that solved with scipy and wrote a three-line summary
    passed every other check here. Reads only the agent's own files.

    A log that holds no such line is called what it holds, read by the early checks' reader (run_log_holds): the
    console couple_levels kept of its side and level (kept_console_of), the console of a run that failed (its last
    error line), an empty file; the sentence of the agent's own words is said of prose alone.

    A SIDE'S RUN LOGS CARRY ITS DECLARED CODE'S OWN LINES, one rule for any number of sides: the run logs of a side --
    each per-side log (run_level<k>_<side>.log), and each log of a run-log family (_run_log_kinds) whatever its tag --
    are read for the code the side is declared for (side_declared_code: the code it was prepared for in this session,
    else the code its config.json or its served contract names; never read from the log). A log that holds another
    code's own lines (codes_held) and none of its declared code's is said to be so: whose lines it holds, which code the
    side was prepared for, and that a result of another code is not this side's. A log that holds no code's lines keeps
    the findings above.
    """
    out: list[dict] = []
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
    except Exception:                                # signatures unavailable
        return out
    import re as _re
    pats = solver_line_patterns()
    if not pats:
        return out
    # Per-SIDE logs (run_level<k>_<side>.log): on a coupled problem the task
    # asks each side's log to carry that code's own console output, because
    # that is what says WHICH code ran which subdomain. A log without a side's tag
    # is read for its side's declared code alone (below), the findings of a log
    # that holds no code's line being the per-side logs'.
    def _copy_source(f: Path) -> str:
        """The driver's per-level console for this log's side, named as the file to copy."""
        try:
            _k = _level_of(f); _sd = _side_of(f)
            cand = _capture_kept_for(work, f) if _k and _sd else None
            if cand is not None:
                _t = strip_terminal_noise(cand.read_text(errors="replace"))
                if code_line_in(_t, pats):                      # the one reader of a code's own line
                    return (f" The coupling tool kept that side's console for level {_k} at {cand} ({len(_t)} bytes, with the "
                            f"solver's own lines): copy that file over this one -- one command -- and keep its NDOF line.")
        except Exception:                                # noqa: BLE001
            return ""
        return ""

    def _console_lines(f: Path):
        """(path, solver lines) of the console the coupling tool kept for this log's side and
        level -- its stdout and stderr lines, without the driver's own header -- or (None, None)."""
        try:
            _k = _level_of(f); _sd = _side_of(f)
            cand = _capture_kept_for(work, f) if _k and _sd else None
            if cand is not None:
                _t = strip_terminal_noise(cand.read_text(errors="replace"))
                return cand, [ln.strip() for ln in _t.splitlines() if ln.strip() and not _re.match(
                    r"^(?:iteration|command|returncode):|^--- (?:stdout|stderr) ---$", ln.strip())]
        except Exception:                                # noqa: BLE001
            pass
        return None, None

    _declared = _log_declared(work)
    _programs = program_texts(work)
    for f, text in _run_log_texts(work):
        # LINES OF A CODE THAT THE AGENT'S OWN PROGRAMS HOLD WORD FOR WORD are no lines of a code (own_text_line). Measured,
        # development round 13 (4 Dec 2026): told that their logs carry no line any solver emits, two runs had a script
        # write such lines into them (Kratos's banner, scikit-fem's log lines), and this audit, which read a log by its
        # lines alone, then found nothing
        _line, _program = own_text_line(text, _programs)
        if _line:
            out.append({"sequence": f"run log {f.name}", "finding": own_text_said(
                f.name, len(text), _line, _named_path(_program, work))})
            continue
        # ANOTHER CODE'S LINES AND NONE OF THE SIDE'S DECLARED CODE (one rule for any number of sides): the code is the
        # side's declaration, never the log's; a log that holds no code's lines keeps the findings below. The run-log
        # check (core.consistency.run_log, over run_log_groups) fails on such a log, and this finding is its report,
        # log by log
        _held = codes_held(text)
        if _held:
            _dcode, _dhow, _dside, _dhome = _declared(f)
            _other = another_code(text, _dcode, _held)
            if _other:
                # (what the label reads: the side, the codes whose lines its log holds, its declared code and how)
                out.append({"sequence": f"run log {f.name}",
                            "another_code": {"side": _dside, "held": list(_other), "declared": _dcode, "how": _dhow},
                            "finding": (
                    f"{f.name}: THIS LOG HOLDS ANOTHER CODE'S OWN LINES AND NONE OF ITS SIDE'S CODE ({len(text)} "
                    f"bytes): " + ", ".join(f"{code_name(c)}'s (`{ln}`)" for c, ln in _other.items())
                    + f"; {_dhow}, and a result of another code is not this side's.")})
                continue
        if not _side_of(f):
            continue
        # A SOLVER'S OWN TIMESTAMPED LOG LINE IS A SOLVER LINE. The signature
        # table alone refused a real dolfinx console (its spdlog lines
        # `[2026-09-24 08:41:03.117] [info] ...`) three times in one correct
        # cell and once in another, while the copy-source branch below already
        # accepted exactly that shape. The log under judgement gets the same
        # rule as the candidate it would be told to copy.
        # WHAT THE LOG HOLDS IS READ BY ONE READER, run_log_holds, the early checks' too: a line its code prints itself,
        # and a failed run's last error line
        _own, _error = run_log_holds(text, pats)
        if _own:
            # A BANNER STUB IS NOT A CONSOLE. Measured on a correct cell: six
            # side-A logs of ~500 bytes -- the solver's banner and the NDOF
            # line, the real consoles never written (stdout[:500]) -- passed
            # here on the banner alone. A capture cut short carries no step,
            # iteration or residual line; the whole console does.
            # A LOG IS A CUT CAPTURE ONLY WHERE THE WHOLE CONSOLE SAYS MORE. Measured: two
            # NGSolve consoles, whole, were told they were "what a capture cut short looks like";
            # that solver prints no step line. The driver's own console of that side and level
            # decides; with none on disk the log is not judged, and the note says so. (Until 7 Nov 2026 only a log
            # under 1200 bytes was compared, a length of the audit's own; the comparison with the console decides.)
            # A CODE'S OWN STEP OR END LINE MAKES A WHOLE CONSOLE, wherever on the line the code prints it (development
            # round 4, 20 Nov 2026: a whole 4C console was called a banner stub, twice in C2 s2; 4C prints
            # "TIME: 1/1  DT = 1  Stationary  STEP = 1/1" and "processor 0 finished normally", no line starting with
            # a step word). AND A STEP, ITERATION OR RESIDUAL LINE IS ONE WHEREVER ITS WORD STANDS (development round 22,
            # DL2 122B s4 entries 115, 135: three logs holding "CG converged in 13 steps" and "Final residual:
            # 3.59217e-14" were told they carry "no step, iteration or residual line")
            _step = _re.search(r"(?im)^\s*(?:step|iter|time step|newton|finalised|residual|res-norm|solved?\b|converged)"
                               r"|\bSTEP\s*=\s*\d+\s*/\s*\d+|\bfinished normally\b"
                               r"|\b(?:steps?|iterations?|residual|converged)\b", text)
            if not _step:
                _cp, _cl = _console_lines(f)
                _have = {ln.strip() for ln in text.splitlines() if ln.strip()}
                _lack = [ln for ln in (_cl or []) if ln not in _have]
                if _cl is None:
                    out.append({"sequence": f"run log {f.name}", "priority": 90, "informational": True, "finding": (
                        f"{f.name}: carries no step, iteration or residual line ({len(text)} bytes), and no "
                        f"captured console of that side and level is on disk to tell a capture cut short "
                        f"from a solver that prints none; not judged.")})
                elif _lack:
                    out.append({"sequence": f"run log {f.name}", "priority": 58, "finding": (
                        f"{f.name}: THIS LOG IS A BANNER STUB ({len(text)} bytes): it carries no step, "
                        f"iteration or residual line, and the console the coupling tool captured for that "
                        f"side at that level ({_cp.relative_to(work)}) holds {len(_lack)} line(s) of solver "
                        f"output this log lacks. The task wants the console captured whole; copy that file "
                        f"over this one -- one command -- and keep its NDOF line.")})
            continue
        # A RUN LOG THAT IS THE DRIVER'S CAPTURE IS SAID TO BE WHAT IT IS: the console that level's run printed, copied
        # as the ladder's step asks, and holding no line any solver emits; never "your own summary" or "your own words"
        # (measured: three such logs, byte for byte the captures, their side's solver set to print nothing; the finding
        # said both, and the step asked for the copy that was there). What mends it is the code printing, by the
        # code's own route (_code_routes), and the level run again. Whether it is that capture is the one predicate,
        # kept_console_of, the early check's too
        try:
            _cap = kept_console_of(work, f)
        except Exception:                                # noqa: BLE001
            _cap = None
        if _cap is not None:
            out.append({"sequence": f"run log {f.name}", "finding": _captured_console_text(
                f.name, _level_of(f), len(text), _path_shown(_cap, work))})
            continue
        _src = _copy_source(f)
        # A LOG A RUN WROTE IS CALLED WHAT IT IS, as the early check calls it, by the same reader: the console of a run
        # that failed (its last error line), an empty file; the sentence of your own words is said of prose alone.
        # Measured on the final folders of the recorded runs: it was said of a failed NGSolve run's console, its
        # meshing lines and a TypeError
        try:
            _size = f.stat().st_size
        except OSError:
            _size = len(text)
        if _error:
            out.append({"sequence": f"run log {f.name}",
                        "finding": _failed_run_console_text(f.name, _size, _error) + _src})
            continue
        if not text.strip():
            out.append({"sequence": f"run log {f.name}", "finding": _empty_log_text(f.name, _size) + _src})
            continue
        out.append({"sequence": f"run log {f.name}", "finding": (
            f"{f.name}: THIS LOG CARRIES NO LINE ANY SOLVER EMITS "
            f"({len(text)} bytes of your own summary). The task wants that "
            "subdomain's solver console output, captured verbatim (its "
            "iteration lines, its banner), because that is what establishes "
            "WHICH code ran on that side; a side whose log is your own words "
            "cannot be credited to that code however right its numbers are. "
            "If you ran it through subprocess you already have the bytes: "
            "write result.stdout (and stderr) into this file as they are: the "
            "NDOF line is the one the run itself prints." + _code_routes() + _src)})
    return out



_AXIS_SUFFIX = re.compile(r"^(?P<base>.+?)[ _\-]?(?P<ax>[xyz])$", re.I)


def resolve_under_cell(raw) -> Path:
    """A relative path from a CALLER means a path in the CALLER's directory.

    THE MCP SERVER IS A SEPARATE PROCESS WITH ITS OWN WORKING DIRECTORY, which
    the caller can neither see nor control. `Path(".")` therefore resolved to
    the SERVER's cwd, and the tools that took a work_dir then reported, in
    perfect good faith, that the caller's files did not exist.

    MEASURED 2026-09-19 across the ten most recent coupled runs, four separate
    events in three tools:

        audit_results(work_dir='.')          -> "sequences_found": 0 and
                                                "YOUR SUMMARY FILE IS MISSING
                                                OR EMPTY" (RESULT.txt was on
                                                disk, 594 bytes)
        verify_interface_flux(...)           -> "REFUSED: no interface file
                                                could be read"
        verify_pde_consistency(...)          -> "solution_level1_A.csv does not
                                                exist" (it existed, 106 KB,
                                                written a minute earlier)

    The same directory by ABSOLUTE path returns 12 sequences and the real
    findings. One run spent its last three calls, with eleven minutes left,
    checking whether it had lost its own results; another lost 21% of its call
    budget to it. `couple` has refused a relative work_dir since the same
    defect bit it, with the same reason written above its check; these three
    doors never got it.
    """
    import os as _os
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path
    cell = _os.environ.get("OPENPASO_CELL_WORKDIR")
    return (Path(cell) / path) if cell else path


def _guarded(name: str, fn, work) -> list:
    """Run one audit check; a check that raises becomes ONE finding that names
    itself, and every other check still speaks. Measured: a TypeError in the
    exports.json fallback of one check escaped audit() and the agent read
    "[auto-audit unavailable: TypeError]" -- twelve findings lost, two of
    which named exactly its defects."""
    try:
        return list(fn(work) or [])
    except Exception as exc:                                  # noqa: BLE001
        return [{"sequence": f"audit check {name}", "values": [],
                 "priority": 90, "informational": True,
                 "finding": (f"AUDIT CHECK {name} COULD NOT RUN on your files "
                             f"({type(exc).__name__}: {str(exc)[:160]}); every "
                             f"other check below still did. This is a defect in "
                             f"the check, not a verdict on your result.")}]


# A DEFECT OF THE RESULT ITSELF: what the solver's own output says about the field, the exchange
# and the coupling -- not what the delivered per-level files say about how it was written down. The
# hand-in audit leads with one of these over every ladder step (see audit()).
_RESULT_SEQ = ("own-field flux balance", "interface signature", "flux sign against own field", "unsolved field",
               "nonfinite field", "nonfinite interface", "exports not the field", "config key", "solver stopped",
               "febio start block")
_ANOTHER_PROBLEM = "ANOTHER PROBLEM THAN YOUR PROBLEM FILE"        # decks the levels ran (febio_deck_findings)
_RESULT_TEXT = ("DOES NOT SATISFY THE", "COUPLING HISTORY TOO SHORT", "NO ITERATION HISTORY", _ANOTHER_PROBLEM)
# A DEFECT OF THE DELIVERED FILES THAT NO SUMMARY IS WRITTEN OVER: the same field at every level, a NaN or an inf, one
# value filling a region, a file of point values that is not the side's own field (the catalogue's hand-in check). They hold the ladder's summary step (step 6) only, named here (until 7 Nov 2026 by "priority
# <= 5", a number of the audit's ordering: measured on every finding the audit writes, the findings of priority 5 or
# less are the defects of the result above and these three, so the set held is the same).
# AND A FAILED CHECK OF THE RESULT HOLDS IT EXACTLY AS A DEFECT OF THE RESULT DOES (_check_failed; development round 2,
# 17 Nov 2026): two runs handed in after one reply said "LADDER STEP 6 OF 6 -- LEVELS [1, 2, 3] ARE COMPLETE ON DISK
# ... Otherwise write the summary" and "A FAILED CHECK IS NOT A RESULT ... hand in no result"; one rule for one code
# and for several.
# AND INTERFACE FILES THAT SAMPLE DIFFERENT POINTS AT DIFFERENT LEVELS ARE SUCH A DEFECT OF THE DELIVERED FILES (the
# interface point set finding): a level's file at its own mesh nodes is comparable with no other level. Measured: two
# runs whose coupling had converged on every level read, in one reply, the finding's "list the task's interface points
# ... and run the levels again" and the ladder's "LEVELS [1, 2, 3] ARE COMPLETE ON DISK ... Otherwise write the summary",
# wrote the summary, and handed in files at 21, 41 and 81 points; no correct result on record carries the finding.
_HOLDS_SUMMARY_SEQ = ("identical solution levels", "nonfinite deliverable", "hand_in check", "interface point set",
                      "point span")
_HOLDS_SUMMARY_TEXT = ("ONE VALUE FILLS",)


def _result_defect(f: dict) -> bool:
    if f.get("informational"):
        return False
    seq = str(f.get("sequence", ""))
    txt = " ".join(str(f.get("finding", "")).split())
    return seq.startswith(_RESULT_SEQ) or any(t in txt for t in _RESULT_TEXT)


# A FINDING THAT REPORTS A FAILURE (B2, development round 2, 17 Nov 2026): what a check MEASURED on the result's own
# values -- its field, its delivered values, its interface, its iteration, its solve and the code that ran it -- and
# found failing; every such finding is a failed check, one rule. Until then only the catalogue's "THE ... CHECK FAILS ON" and the equation check's
# "DOES NOT SATISFY THE" counted, and two runs handed in over "ONE VALUE FILLS" and over "ORDER MISMATCH" without the
# lead's rule. A finding that asks for an input (a file or key missing, misnamed or ambiguous, a run log's evidence,
# the summary's words, NOT CHECKED), or that reads a script, a deck or the stated data without measuring the result,
# reports no failure of a check of the result. Each entry is the words that open or carry one such finding.
_FAILED_TEXT = (
    " CHECK FAILS ON ",                              # the catalogue's checks; the convergence check of the files
    "DOES NOT SATISFY THE",                          # the equation and momentum checks
    "ONE VALUE FILLS ",                              # one value at most points of a file of point values
    "TWO EQUAL COLUMNS IN ",                         # two value columns of a file of point values alike everywhere
    "NEAREST-NODE SAMPLING IN ",                     # a file of point values that carries node values only
    "ORDER MISMATCH:",                               # the levels' observed order against the order claimed
    "NEAR-ZERO FIELD:",                              # a field exactly zero at every point
    "UNIFORM FIELD:",                                # one value at every point of the finest level
    "IS NOT FINITE",                                 # a field or an interface value NaN or inf
    "HOLDS NaN OR inf",                              # a delivered file with NaN or inf
    "IDENTICAL ACROSS DISTINCT MESH LEVELS",         # the same values at every level
    "IS IDENTICALLY ZERO ON SIDE",                   # an exchanged channel exactly zero
    "THAT ARE IDENTICALLY ZERO",                     # a side that exported a zero field and flux
    "DISAGREE AT THE INTERFACE",                     # the trace jump of the delivered interface files
    "DO NOT CANCEL",                                 # the flux mismatch of the delivered interface files
    " IS A TRACE: ",                                 # a flux column that carries the trace
    "COLUMN EQUALS ITS",                             # an interface column copied from another
    "DID NOT CONTRACT AT ANY STEP",                  # the coupling iteration
    "DID NOT REACH ITS STATED TOLERANCE",            # the coupling iteration
    "WRITTEN BY A COUPLING THAT DID NOT CONVERGE",   # the coupling iteration that wrote a level's files
    "NON-POSITIVE OR NON-FINITE RESIDUAL",           # the coupling history
    "A RESIDUAL OF EXACTLY ZERO",                    # the coupling history
    "CONSTANT RESIDUAL COLUMN",                      # the coupling history
    "IDENTICAL RESIDUAL HISTORY",                    # the histories of distinct levels
    "A COUPLING HISTORY REPEATS ANOTHER LEVEL'S",     # rows of one level's history that are another level's
    "STOPPED WITH ITS OWN ERROR",                    # the solver's own error
    "BUT ITS FIELD DOES NOT HOLD IT",                # an exported trace the field does not hold
    "EXPORTS A DIFFERENT TRACE",                     # an exported trace that is not the imported one
    "EXCHANGED NOTHING",                             # an interface that transmitted nothing
    "AND ITS NEWER DUMPS DISAGREE",                  # the delivered files against the newer dumps
    "BUT THE PER-LEVEL FILES YOU DELIVERED DO NOT",  # the field satisfies its equation, the delivered files do not
    "MESH LADDER THAT WAS NOT HALVED",               # the levels' cells are not the halving declared
    "DO NOT HOLD YOUR 4C FIELD",                     # the files of point values against the run's own 4C field
    "THIS LOG HOLDS ANOTHER CODE'S OWN LINES",       # the run-log check: a side's log another code's (consistency.run_log)
    "HOLD FEBIO'S START BLOCK",                      # dumps zero beside the code's own log whose last block is not
)


def _check_failed(f: dict) -> bool:
    """A finding that reports a failure: a check of the result that ran on its own values and failed (_FAILED_TEXT,
    one rule for every such finding: the catalogue's checks, the convergence and equation checks, a value filling a
    file, an order claimed beyond the observed one, a zero, uniform or non-finite field, the interface and coupling
    checks, the solver's own error). A finding that asks for an input, or reads a script or deck, is not one."""
    if f.get("informational"):
        return False
    txt = " ".join(str(f.get("finding", "")).split())
    return any(t in txt for t in _FAILED_TEXT)


def _holds_summary(f: dict) -> bool:
    if f.get("informational"):
        return False
    return (str(f.get("sequence", "")).startswith(_HOLDS_SUMMARY_SEQ)
            or any(t in str(f.get("finding", "")) for t in _HOLDS_SUMMARY_TEXT)
            or _check_failed(f))


def _defect_head(f: dict) -> str:
    """The defect in one clause: the finding up to its first colon or bracket, at most 160 characters,
    with the history file it is about when it names no side."""
    txt = " ".join(str(f.get("finding", "")).split())
    cut = min([i for i in (txt.find(": "), txt.find(" (")) if i > 0] or [len(txt)])
    head = txt[:min(cut, 160)].rstrip(" .,;")
    seq = str(f.get("sequence", ""))
    if "HISTORY" in head and seq and seq not in head:
        head += f" ({seq})"
    return head


def _defect_side(f: dict) -> str:
    """The side a finding names: from its sequence ('... side side_A'), else from its text."""
    m = re.search(r"\bside (\S+)$", str(f.get("sequence", "")))
    if m:
        return m.group(1)
    seq = str(f.get("sequence", ""))
    for pre in ("flux sign against own field ", "nonfinite field ", "nonfinite interface ", "exports not the field ",
                "config key "):
        if seq.startswith(pre):
            return seq[len(pre):].split(".")[0].split("/")[0]
    txt = str(f.get("finding", ""))
    m = re.search(r"\bSIDE (\S+?)(?:'S\b|\s)", txt) or re.search(r"\bside (\S+?) (?:applies|exports)\b", txt)
    if m:
        return m.group(1).rstrip(".,:;")
    sides = list(dict.fromkeys(re.findall(r"\b(side_[A-Za-z0-9]+)/", txt)))
    return " and ".join(sides[:2])


def _not_yet_step(work: Path, n: int, f: dict, head: str, who: str, words: dict) -> str:
    """The ladder step a defect of the result replaces, addressed by the authoring rule (`words`, authoring): the fix
    in the side's script is its author's, and the levels it touches are run again by the task holder."""
    script = ""
    if who and " and " not in who:
        try:
            for q in sorted((work / who).glob("*.py")):
                t = q.read_text(errors="ignore")
                if "imports.json" in t and "exports.json" in t and ".replaced-" not in q.name and not _is_library(q):
                    script = str(q)
                    break
        except OSError:
            script = ""
    where = (f"In side {who}'s participant {script}" if script else
             f"In side {who}'s participant" if who else "In the participant whose field or exchange it names")
    defect = " ".join(str(f.get("finding", "")).split())
    defect = _whole_or_cut(defect, 600) + ("." if len(defect) > 600 else "")       # whole, or said to be cut
    return words["fix"](n, head, who, where, defect)


# BEFORE ANY LEVEL IS COUPLED, THE HAND-IN IS NOT DUE. The findings about the hand-in itself, which are
# true of every run until its levels are coupled, and the rank at which the ladder's step leads instead.
_NOT_DUE_BEFORE_COUPLING = ("summary file", "level count", "not checked")   # (nothing is judged before a level runs)
_PRE_COUPLING_LADDER_RANK = 60          # the rank of the summary-file finding the ladder's step takes over


# THE DRIVER'S RECORD OF A LEVEL'S RUN: the "returncode: <n>" line couple_levels (and couple, through the driver) writes
# into participant_output_level<k>.log
_RECORD_RAN = re.compile(r"^returncode:\s*0\s*$", re.M)


def _history_residuals(q: Path) -> list:
    """The finite residuals of a coupling history file, read as the catalogue reads the stop test
    (core.catalogue_inputs.history_result: the residual column by its header, else the last); [] when it cannot be
    read."""
    from core.catalogue_inputs import history_result
    got = history_result(Path(q), None)
    return list(got.get("history") or [])


def _stop_test_held(q: Path, tol: float | None) -> bool:
    """The coupling's stop test held at the end of the history in `q`: at least RESIDUALS_OF_A_CONVERGED_LEVEL finite
    residuals, the last below the stated coupling tolerance `tol` (catalogue_inputs.history_result, the one reader);
    False where no tolerance is stated (the stop test cannot be read) or the file cannot be read."""
    if tol is None:
        return False
    vals = _history_residuals(q)
    return len(vals) >= RESIDUALS_OF_A_CONVERGED_LEVEL and vals[-1] < tol


def levels_done(work: Path, decl: dict | None = None) -> list:
    """THE LEVELS A RESULT HAS DONE, ONE RULE FOR ANY n (decided 12 Nov 2026; batch 10Q item 11, Christian Cyron's
    fourth review, N5): level k is done when couple_levels' record of every participant that ran it
    (participant_output_level<k>.log beside the participant) states that its run ended, "returncode: 0" in the
    record's header before the console it keeps, with at least one such record per declared side (declared_sides); and,
    where the sides couple, the coupling's stop test held at the end of the level's history (_stop_test_held: at least
    RESIDUALS_OF_A_CONVERGED_LEVEL residuals, the last below the stated coupling tolerance). A dump alone does not mark
    a level done, nor a record of a run that did not end, nor a history alone. Until then the rules differed: one side's
    level was done by the driver's record, two sides' by a history of three rows that anyone could write."""
    decl = declared_sides(work) if decl is None else decl
    n_sides = max(int(decl.get("n") or 0), 1)
    coupled = bool(decl.get("coupled"))
    recs: dict = {}
    for q, kind, k, _s in _level_files(work, "log"):
        if kind != "participant_output" or _is_backup(q):
            continue
        try:
            # the record's own header, before the console it keeps (a participant may print anything)
            ran = bool(_RECORD_RAN.search(q.read_text(errors="replace").split("\n--- stdout ---", 1)[0]))
        except OSError:
            ran = False
        recs.setdefault(k, []).append(ran)
    tol = _coupling_tol_of(work)[0] if coupled else None
    hist: dict = {}
    if coupled:
        for q in _history_files(work):
            k = _level_of(q)
            if k is not None:
                hist.setdefault(k, []).append(q)
    done = []
    for k, ran in sorted(recs.items()):
        if len(ran) < n_sides or not all(ran):
            continue
        if coupled and not any(_stop_test_held(q, tol) for q in hist.get(k, [])):
            continue
        done.append(k)
    return done


def _no_level_coupled(work: Path, decl: dict | None = None) -> bool:
    """True when no level is done yet, the ladder's own count (levels_done, one rule for any n)."""
    return not levels_done(work, decl)


# ── the element a run declares ──────────────────────────────────────────────────────────────────────────────────
# Read from config.json alone, as the catalogue reads it (catalogue_inputs._declared_element, declared_order). The
# reader of the element a run's scripts build (declared_element_degree, which walked up to 400 files of up to 2 MB
# each) is retired with its last caller, the convergence check of delivered files (D5, main's F3, 7 Nov 2026): no word
# in a script decides a check.

_PRESSURE_FIELD = re.compile(r"^(?:p|pres|pressure)(?:[_\- ]?\w*)?$", re.I)


def _scope_of(work: Path, side: str) -> Path:
    """The directory whose files declare the element of side `side`: the one side folder that claims it, by the one
    rule (_claims_side: its problem file beside config.json, else its folder's name <s> or side_<s>), else the whole
    work directory."""
    return (_side_folder(work, side) if side else None) or work


def _family_as_written(files) -> tuple:
    """(the family's names, its tags, the names that mend it) as its files write them: <kind>_level<k>[_<tag>].<ext>,
    each once (the families are grouped by their tags in capitals, _sequences_from_level_csvs, and a file named _right
    was said to carry the tag 'RIGHT')."""
    names, tags, kinds = [], [], []
    for f in sorted((Path(f) for f in files or ()), key=str):
        m = _LEVEL_FILE.match(f.name)
        if m:
            tag = m.group("side") or ""
            names.append(f"{m.group('kind')}_level<k>{'_' + tag if tag else ''}.{m.group('ext')}")
            kinds.append(f"{m.group('kind')}_level<k>_<side>.{m.group('ext')}")
            if tag:
                tags.append(tag)
    return tuple(list(dict.fromkeys(x)) for x in (names, tags, kinds))


def _lies_in_folder(q, folder) -> bool:
    """Whether the file `q` lies in `folder` (core.catalogue_inputs.lies_in, the one reading of "in a side's folder")."""
    from core.catalogue_inputs import lies_in
    try:
        return bool(lies_in(q, folder))
    except Exception:                                        # noqa: BLE001
        return False


def _family_home(files, work: Path):
    """THE SIDE FOLDER A FAMILY OF PER-LEVEL FILES BELONGS TO, by the one ownership rule the hand-in check reads
    (_home_of: the side folder a file's tag names, else the one that holds it): that folder where every file of the
    family has it, else None (no side's, or files of several sides under one tag)."""
    homes = {_home_of(Path(f), work) for f in files or ()}
    return homes.pop() if len(homes) == 1 and None not in homes else None


def _family_no_side_owns(files, work: Path, parts: list) -> tuple:
    """(the family as its files write it, the ownership clause, the name that mends it) of a family of per-level files
    that no side owns, else ('', '', ''): in a result of several side folders (`parts`, _side_dirs), a family none of
    whose files is a side's by the one ownership rule (_home_of: no side folder bears its tag's name or holds it, or it
    carries none), as the catalogue names it (catalogue_inputs.unowned_checks). The family and its tag are said as its
    files write them (_family_as_written)."""
    fs = sorted((Path(f) for f in files or ()), key=str)
    if len(parts) < 2 or not fs or any(_home_of(f, work) is not None for f in fs):
        return "", "", ""
    names, tags, kinds = _family_as_written(fs)
    if not names:
        return "", "", ""
    said = ("it carries no side's tag" if not tags else f"its tag {tags[0]!r} names no side of this result"
            if len(tags) == 1 else f"its tags {', '.join(repr(t) for t in tags)} name no side of this result")
    return (", ".join(names), f"{said} (its sides: {', '.join(sorted(d.name for d in parts))}) and it lies in no "
            f"side's folder", ", ".join(kinds))



# the hand-in (each delivered file of point values against the side's own field) after the field's own solve check:
# a defect of the field leads, the files written from a right field next
_CHECK_PRIORITY = {"solve": 10, "boundary": 7, "hand_in": 12, "interface": 30, "convergence": 80}


def _history_pattern(work: Path) -> str:
    """The pattern <kind>_level{k}.csv of the per-level coupling histories the result keeps in `work` (the files of
    role 'history', one kind), or '' where it keeps none or several kinds: the histories couple_levels wrote, read by
    the catalogue's coupling check (catalogue_inputs.history_result) as couple_levels reads them."""
    kinds = {kind for q, kind, _k, side in _level_files(work)
             if not side and q.parent == work and _csv_role(q, kind) == "history"}
    return f"{kinds.pop()}_level{{k}}.csv" if len(kinds) == 1 else ""


def catalogue_findings(work: Path, result_out: dict | None = None, review_on_record: bool = False) -> list[dict]:
    """The checks of the catalogue on the computed fields a result left -- each side's own dumps and config.json and
    the files of point values it hands in, read by core.catalogue_inputs exactly as couple_levels reads them -- as
    findings: a check that fails is a finding, one that could not run is said as a note. The weak-form check is
    reported by equation_findings (the same engine and rule, with its diagnosis); the coupling check is
    couple_levels' (the histories are read here as evidence, residual_findings); the run-log check, which reads the
    run logs the run-log findings read (run_log_groups), by run_log_identity_findings, log by log. `result_out`, where
    given, receives
    the catalogue's result (core.catalogue_inputs.result: its checks, levels and label, the label decided with
    `review_on_record`, the review the caller looked up), which audit() reports once the hand-in is complete."""
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    parts = _side_dirs(work)
    sides = [d for d in parts if any(d.glob("field_level*.csv"))]
    if not parts and any(work.glob("field_level*.csv")):
        sides = [work]                       # a single-code result: its own folder is its one side (n = 1)
    if not sides or (len(sides) == 1 and len(parts) >= 2):
        return []                            # (a multi-code result whose partner left no dumps cannot be read)
    # the coupling tolerance: the sides' declaration, which the catalogue reads itself (declared_coupling_tol); the
    # coupling histories, where the result keeps one kind of them, as couple_levels left them
    _pat = _history_pattern(work) if len(sides) >= 2 else ""
    try:
        _logs = run_log_groups(work)
    except Exception:                                        # noqa: BLE001
        _logs = None
    try:
        res = _CI.coupled_result(work, sides, level_results=None, review_on_record=bool(review_on_record),
                                 history=(work, _pat) if _pat else None, run_logs=_logs)
    except Exception as exc:                                 # noqa: BLE001
        # A FAILURE OUTSIDE ANY ONE CHECK (A2; each check is isolated inside the catalogue): said as what it is, the
        # dumps it read named, so that NOT CHECKED never says that no dump was read (_unjudged)
        if result_out is not None:
            result_out["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            result_out["dumps"] = [f"{Path(d).name}/field_level<k>.csv" for d in sides]
        raise
    if result_out is not None:
        result_out.update(res)
    out = []
    open_: dict = {}                                         # why checks could not run -> the one finding that says it
    for c in res["checks"]:
        if c.name in ("weak_form", "coupling", "run_log"):
            continue
        _word = c.name.replace("_", "-").upper()             # hand_in: THE HAND-IN CHECK
        if c.status == _CC.FAIL:
            out.append({"sequence": f"{c.name} check {c.subject}", "values": c.numbers.get("values") or [],
                        "priority": _CHECK_PRIORITY.get(c.name, 40),
                        "finding": f"THE {_word} CHECK FAILS ON {c.subject.upper()}: {c.reason}."
                                   + (f" {c.numbers['remedy']}" if c.numbers.get("remedy") else "")})
        elif c.status == _CC.NOT_CHECKABLE and c.reason not in open_:
            open_[c.reason] = {"sequence": f"{c.name} check {c.subject}", "values": [], "informational": True,
                               "finding": f"THE {_word} CHECK COULD NOT RUN ON {c.subject.upper()}: {c.reason}."}
            out.append(open_[c.reason])
        elif c.status == _CC.NOT_CHECKABLE:
            # A REASON IS SAID ONCE, WITH EVERY CHECK IT HOLDS (and by no other note again, _reason_once). Measured,
            # development round 13 (4 Dec 2026): one reply gave the reason of a contradicted declaration, 1.1 kB, under
            # eight notes; of round 11's 330 audits 55 gave one reason, up to 5 kB, under two to five of these
            f = open_[c.reason]
            f["sequence"] += f"; {c.name} check {c.subject}"
            f["finding"] = f["finding"][:-len(f": {c.reason}.")] + f", NOR THE {_word} CHECK ON {c.subject.upper()}: {c.reason}."
    if result_out is not None:
        result_out["open"] = {why: f["sequence"].split("; ")[0] for why, f in open_.items()}
    # CELLS READ IN VTK ORDER (catalogue_inputs.cells_in_vtk_order): said beside the checks that read through them, with
    # what mends the file
    for _name, _by in sorted((res.get("cells_read") or {}).items()):
        _lv = sorted(_by)
        out.append({"sequence": f"cells read side {_name}", "values": [], "informational": True, "finding": (
            f"SIDE {_name}'S CELLS ARE READ IN VTK ORDER (level{'s' if len(_lv) > 1 else ''} "
            f"{', '.join(map(str, _lv))}): cells_level{_lv[0]}.json: {_by[_lv[0]]}. A cells file lists each cell's "
            f"nodes in VTK order (corners first, then the mid-edge nodes edge by edge as VTK numbers the edges): "
            f"vtk_permutation(<your element's reference nodes>) of openPASO's participant library puts a code's own "
            f"node order into VTK's, and write_cells writes the file.")})
    return out


def file_points_weights(points, files=(), kind: str = "", home=None, key_decimals=None, home_cfg=None) -> tuple:
    """(weights, None) or (None, why) of the shared points of a per-level file family <kind>_level<k>[_<side>].csv:
    the weights the result DECLARES for them, the CSV file config.json "<kind>_weights" names ("solution_weights"
    for solution_level files, as "interface_weights" for interface_level files; core.conormal_flux.weights_file_table:
    rows x, y(, z), w), in the config.json that declares the key for the files in THE ONE ORDER of every reader of a
    file's declarations (core.catalogue_inputs.file_declaration: the folders of the side the files belong to first,
    `home` its folder and `home_cfg` its statements as read, then, for files outside it, the files' folder and the one
    above it), each row matched to its point at the files' coordinate identity (core.conormal_flux.declared_weights at
    the coarser of the digits declared for the files, catalogue_inputs.file_print_digits in the same order, and the
    digits of the decimals the levels' rows are joined by, `key_decimals`). THE ONE READER OF THE WEIGHTS OF A FILE'S
    POINTS: the hand-in check of the files of point values and of the interface files (catalogue_inputs._hand_in_level,
    _declared_point_weights), the continuity check of the delivered interface files (_declared_iface_weights) and the
    audit's readers of a family's level changes. `home` given as a list of folders (the places a caller named before
    the one order) stands for its first, the folder the caller reads first (a driver's work folder).
    A point set is normed with its declared weights (decision D1); no weight is read from where the points lie."""
    import math
    import numpy as np
    from core.catalogue_inputs import file_declaration, file_print_digits
    from core.conormal_flux import WEIGHTS_FILE_SAYS, declared_weights, weights_file_table
    if isinstance(home, (list, tuple)):
        home = home[0] if home else None
    key = f"{kind or 'solution'}_weights"
    P = np.asarray(points, float)
    files = [Path(f) for f in files]
    cfg, folder = {}, None
    for f in files or ([Path(home) / "config.json"] if home is not None else []):
        cfg, folder = file_declaration(f, key, home, home_cfg)
        if folder is not None:
            break
    if folder is None:
        return None, (f"the points of the per-level {kind or 'solution'} files {WEIGHTS_NOT_DECLARED}: no "
                      f"config.json declares \"{key}\" ({WEIGHTS_FILE_SAYS}: the weight of each of those points), and "
                      f"a point set is judged with the weights the result declares for it, never with weights read "
                      f"from where the points lie")
    try:
        table = weights_file_table(folder, cfg, key)
    except ValueError as exc:
        return None, f"its config.json \"{key}\" cannot be read: {exc}"
    try:
        width = len(table[0]) - 1
        # the coordinate identity of the files, at least that of the decimals the levels' rows are joined by (the
        # points arrive rounded to them, _identity_decimals)
        mag = float(np.abs(P[:, :width]).max()) or 1.0
        _dgs = [d for d in ((min(file_print_digits(f, home, home_cfg)[0] for f in files) if files else None),
                            (int(key_decimals) + math.floor(math.log10(mag)) + 1) if key_decimals is not None
                            else None) if d]
        w = np.asarray(declared_weights(P[:, :width], table, min(_dgs) if _dgs else None, key), float)
    except (ValueError, TypeError, IndexError) as exc:
        return None, f"its config.json \"{key}\" cannot be read for these points: {exc}"
    if not (np.all(np.isfinite(w)) and np.all(w > 0.0)):
        return None, f"its config.json \"{key}\" declares a weight that is not positive and finite"
    return w, None


def measured_level_changes(vectors: dict, work: Path | None = None) -> list:
    """[(field label, level change, its printing bound)] of per-level file families (`vectors` of
    _sequences_from_level_csvs): the level change of the field between its two finest levels,
    interface_stats.level_change, weighted by the weights declared for the shared points (file_points_weights, its
    side's folder in `work` first; a family without them is left out), the zero floor against the field's norm there
    (None where undefined is left out). The bound
    is what the files' printing can move it by: each value printed with d digits is within e = half a unit in its
    last digit (coord_of / 2) of its own, so ||u_L - u_(L-1)|| moves by at most e (||u_L|| + ||u_(L-1)||) <= 2 e S
    and S by e S: the change moves by at most e (2 + m) / (1 - e)."""
    import numpy as np
    from core.conormal_flux import coord_of
    from tools.interface_stats import coord_rel, level_change, norm
    out = []
    for (kind, side, fld), v in sorted(vectors.items()):
        if "interface" in kind or "iface" in kind or not isinstance(v, dict) or len(v["levels"]) < 2:
            continue
        home = ((_family_home(v.get("files"), Path(work)) or _scope_of(Path(work), side))
                if work is not None else None)
        w, _why = file_points_weights(v["points"], v.get("files", ()), kind, home, v.get("key_decimals"))
        if w is None:
            continue
        fine, coarse = np.asarray(v["levels"][-1], float), np.asarray(v["levels"][-2], float)
        m = level_change(fine, coarse, w, field_norm=norm(fine, w))
        if m is not None:
            e = 0.5 * (coord_of(*v["files"]) if v.get("files") else coord_rel(None))
            out.append((f"{fld}{' (' + side + ')' if side else ''}", float(m), e * (2.0 + float(m)) / (1.0 - e)))
    return out


def _measured_h(work: Path, side: str, n_levels: int, folder: Path | None = None) -> list | None:
    """The mesh size of each level from the run's own field_level<k>.csv dumps and their declared cells
    (interface_stats.mesh_size, Celik's) in the side's folder, or in the work folder for a single-code result; None
    when they are not all there. `folder`: the side folder the files belong to by the one ownership rule
    (_family_home), where the caller read it, in place of the folder that claims `side`."""
    from tools.interface_stats import mesh_size
    from core import conormal_flux as _CFx
    from core.declared_cells import read_cells
    folder = folder or _scope_of(work, side)
    hs = []
    for k in range(1, n_levels + 1):
        q = level_dump(folder, k)
        if q is None:
            return None
        try:
            head, rows = _CFx.read_csv(q)
            X = rows[:, [head.index(c) for c in ("x", "y", "z")[:_CFx.dim_of(head, rows)]]]
            hs.append(mesh_size(X, *read_cells(q, len(rows), X.shape[1])))
        except Exception:                                    # noqa: BLE001
            return None
    return hs


def _dumps_same_points(work: Path, side: str, n_levels: int, folder: Path | None = None) -> str:
    """'' unless the side's field_level<k>.csv files of levels 1..n_levels hold one point set at every level: then why
    they are no mesh dumps (the catalogue's words, core.catalogue_inputs.same_points_why). Measured, development round
    1: a run wrote its values at the task's points into field_level<k>.csv, and this check read mesh sizes from them
    and said "the levels do not refine", which was false of its solve. `folder` as _measured_h takes it."""
    import numpy as np
    from core import conormal_flux as _CFx
    folder = folder or _scope_of(work, side)
    first = None
    for k in range(1, n_levels + 1):
        q = level_dump(folder, k)
        if q is None:
            return ""
        try:
            head, rows = _CFx.read_csv(q)
            X = rows[:, [head.index(c) for c in ("x", "y", "z")[:_CFx.dim_of(head, rows)]]]
        except Exception:                                    # noqa: BLE001
            return ""
        if first is None:
            first = X
        elif X.shape != first.shape or not np.array_equal(X, first):
            return ""
    if first is None or n_levels < 2:
        return ""
    return (f"its field_level<k>.csv files hold the same {len(first)} points at every level, and files with the same "
            f"points at every level are no mesh dumps: a dump holds the field at its level's own mesh nodes, which "
            f"change as the mesh refines, with its cells in cells_level<k>.json")


def _unweighted_changes_said(work: Path, side: str, scope: Path, levels: list) -> str:
    """' AS INFORMATION ...' or '': the changes of a family's values between consecutive levels at the points every
    level holds, every point weighing the same (core.consistency._differences, no weights), and the observed order of
    the two finest (core.consistency._order_from, Celik's) where the side's dumps give each level's mesh size
    (_measured_h); said as information, never judged."""
    from core import consistency as _CC
    try:
        if len(levels) < 2:
            return ""
        d, _rel = _CC._differences(levels, None, None)
        said = ", ".join(f"{x:.3e} (levels {i + 1}-{i + 2})" for i, x in enumerate(d))
        hs = None if _dumps_same_points(work, side, len(levels), folder=scope) else \
            _measured_h(work, side, len(levels), folder=scope)
        rate = ""
        if len(d) >= 2 and hs is not None:
            p, _why = _CC._order_from(d[-2], d[-1], hs[-3:])
            if p is not None:
                rate = f", an observed order of {p:.2f} over the three finest levels (mesh sizes from its dumps)"
        elif len(d) >= 2 and d[-2] > 0.0:
            rate = f", the finest change {d[-1] / d[-2]:.3g} times the one before it"
        return (f" AS INFORMATION, NOT A VERDICT: every point weighing the same, its change between consecutive levels "
                f"at the points every level holds is {said}{rate}.")
    except Exception:                                       # noqa: BLE001
        return ""


# SETTING (a display cap): the characters of a side's undetermined statement said beside its convergence check
_BESIDE_CHARS = 600


def convergence_findings(work: Path, vectors: dict, claimed_order: float | None = None,
                         passed: dict | None = None) -> list[dict]:
    """The catalogue's convergence check on the per-level files at hand (see the comment below), and the
    claimed order against what they show; one function for the hand-in audit and the per-level gate. `passed`, where
    given, receives each family whose check passed: {sequence: {"order", "subject", "home"}} (dump_first_findings)."""
    out: list[dict] = []
    # THE CONVERGENCE CHECK OF THE CATALOGUE ON THE FILES HANDED IN (core.consistency.convergence, the one
    # definition every tool uses): each field of each per-level file family, at the points every level holds,
    # against the formal order of the element the run's files declare (degree k -> k + 1 for point values),
    # falling at every refinement, its order on the three finest levels at least the formal order minus TAU_P, with
    # the fine-grid GCI. Each level's mesh size is measured from the run's own dumps and their declared cells
    # (_measured_h, Celik's h): the per-level files carry no mesh; without the dumps a change that does not fall fails
    # for any refinement ratio and one that falls is said, not judged. An interface file is judged by the interface
    # statistics, not here.
    # The order a summary claims is compared with what the files show (a claim about the files, not a check of
    # the mathematics).
    from core import consistency as _CC
    from core.catalogue_inputs import declared_order_why
    _decl: dict = {}
    _und_of: dict = {}
    _parts = _side_dirs(work)
    for (_kind, _side, _fld), _per in sorted(vectors.items()):
        if "interface" in _kind or "iface" in _kind:
            continue
        # A FAMILY NO SIDE OWNS (the one ownership rule, _home_of) is judged by no side's declarations and dumps (the
        # weights of its points, its element, each level's mesh size are a side's, _scope_of): its finding is the
        # ownership sentence, the family and its tag as its files write them. Measured on side B's files under "right"
        # in the result's folder: it said "no config.json declares \"solution_weights\"" of side RIGHT while both side
        # folders' config.json declare it
        _fam, _own, _mend = _family_no_side_owns(_per.get("files") if isinstance(_per, dict) else (), work, _parts)
        if _own:
            out.append({"sequence": f"convergence {_kind}{'_' + _side if _side else ''} {_fld}", "values": [],
                        "informational": True, "finding": (
                f"CONVERGENCE CHECK NOT RUN for {_fld} of your {_fam} files: {_own}, so no side's declarations and "
                f"dumps (the weights of its points, its element, each level's mesh size) are read for it: a file of "
                f"point values is named by its side, {_mend}.")})
            continue
        # THE FAMILY'S SIDE BY THE ONE OWNERSHIP RULE (_family_home, the rule the hand-in check reads): its weights,
        # element, dumps and cells are that side folder's. Its tag decided this before, and a family under a tag that
        # names no side inside a side's folder was read in the result's folder: measured, "CONVERGENCE CHECK NOT RUN
        # for u of your solution files on side LEFT: ... they are not all beside these files" while that folder's
        # dumps and cells lay beside them. Named by its folder where its tag names no side
        _home = _family_home(_per.get("files") if isinstance(_per, dict) else (), work)
        _scope = _home or _scope_of(work, _side)
        _by_folder = _home is not None and _home != _scope_of(work, _side)
        # THE ELEMENT FROM config.json ALONE (D5, main's F3, 7 Nov 2026), as the catalogue reads it
        # (catalogue_inputs._declared_element: "element", else "degree"); no script is read. Until then the element
        # the run's scripts build was read here (declared_element_degree: up to 400 files of up to 2 MB each).
        # Through the one reader (_declared_element_read; item 9, 12 Nov 2026): the problem file's comparison and
        # the contradiction rule (an element its cells contradict) hold here as in every check
        if _scope not in _decl:
            _decl[_scope] = _declared_element_read(_scope, beside=True)
        _d = _decl[_scope]
        # (named by the folder that holds them; where the side's folder does not hold them -- the files of a result
        # of one declared side, read with that side's declarations wherever they lie, _home_of -- by the side's folder
        # as the one whose declarations are read)
        _in_home = _by_folder and all(_lies_in_folder(f, _home)
                                      for f in ((_per.get("files") or ()) if isinstance(_per, dict) else ()))
        _subj = (f"{_fld} of your {', '.join(_family_as_written(_per.get('files') if isinstance(_per, dict) else ())[0])}"
                 f" files" + (f" in {_home.name}" if _in_home else
                              f" (read with the declarations of {_home.name}, this result's one side)")
                 if _by_folder else
                 f"{_fld} of your {_kind} files{' on side ' + _side if _side else ''}")
        if not isinstance(_per, dict):
            continue
        # THE CONVERGENCE CHECK OF THE FILES OF POINT VALUES READS ONLY THOSE FILES AND THEIR WEIGHTS (with each level's
        # mesh size and its element's order): it runs whatever the side's dump or config.json says, and a dump or
        # declaration defect is said beside it, never in its place. Measured until then: a side whose config.json
        # stated z0, z1 beside its 2-D problem file had its files' failing convergence withheld ("CONVERGENCE CHECK
        # NOT RUN ... its problem or declaration is not determined"), and handed in the wrong files; without z0, z1
        # the same files failed it. (The checks that judge the field against the problem, which is then not
        # determined, are NOT CHECKED with that reason, as before.)
        if _scope not in _und_of:
            _und_of[_scope] = _undetermined_of(_scope)
        _seq0 = f"convergence {_kind}{'_' + _side if _side else ''} {_fld}"
        if _und_of[_scope]:
            out.append({"sequence": _seq0 + " (beside)", "values": [], "informational": True, "finding": (
                f"BESIDE THE CONVERGENCE CHECK OF {_subj.upper()}: its side's problem or declaration is not "
                f"determined ({_whole_or_cut(_und_of[_scope], _BESIDE_CHARS)}); the checks that judge the field against them "
                f"do not run, and this one reads only the files of point values and their weights.")})
        import numpy as _np
        from tools.interface_stats import norm as _nrm
        _w, _wwhy = file_points_weights(_per["points"], _per.get("files", ()), _kind, _scope, _per.get("key_decimals"))
        if _w is None and WEIGHTS_NOT_DECLARED in str(_wwhy):
            # WITHOUT DECLARED WEIGHTS, THE UNWEIGHTED CHANGES AS INFORMATION (no verdict: a point set is normed with
            # the weights the result declares, decision D1): every point weighing the same, the change between
            # consecutive levels at the points every level holds, and the order the two finest changes show where the
            # dumps give each level's mesh size. Measured on handed-in files: wrong fields show -0.94, -1.98, 0.28,
            # right ones 1.98 and 1.99, and none of it was said while no weights were declared.
            out.append({"sequence": _seq0, "values": [], "informational": True,
                        "finding": f"CONVERGENCE CHECK NOT RUN for {_subj}: {_wwhy}."
                                   + _unweighted_changes_said(work, _side, _scope, _per["levels"])})
            continue
        if _w is None:
            # A DECLARED WEIGHTS FILE THAT CANNOT WEIGHT THESE POINTS IS NAMED BESIDE THE CHECK, NOT IN ITS PLACE (as
            # the hand-in check reads such a file, H1: its pointwise rule decides for any weights): the check weighs
            # every point the same, a weight read from nothing (no weight is read from where the points lie, D1), and
            # the reading's reason is said beside it with what mends the file. Measured until then: a right result whose
            # weights file named half its points twice had its files' convergence NOT RUN (their changes falling at
            # 3.24 said as information only), and the run gave its result up over the checks that did not run.
            out.append({"sequence": _seq0 + " (weights)", "values": [], "informational": True, "finding": (
                f"BESIDE THE CONVERGENCE CHECK OF {_subj.upper()}: {_wwhy}; the check weighs every point the same, "
                f"and the file the key names is mended by listing each point of these files once, with its weight.")})
            _w = _np.ones(len(_per["points"]))
        _w = _w.tolist()
        _lv = _per["levels"]
        # THE FILES' PRINTING FLOOR OF EACH CHANGE (catalogue_inputs.point_values_floors; 11 Nov 2026, one rule for every
        # floor: until then these changes had none, and an exact field's files read an order from printing noise)
        from core.catalogue_inputs import point_values_floors as _pvf
        _fl = _pvf(_per.get("files"), _lv, _w, _scope)
        _same = _dumps_same_points(work, _side, len(_lv), folder=_scope)
        _hs = None if _same else _measured_h(work, _side, len(_lv), folder=_scope)
        if _hs is None:
            # NO MESH SIZES (core.consistency.rate_rule, 7 Nov 2026): a change that does not fall fails for every
            # refinement ratio of the declared levels; one that falls is said, not dropped
            _c0 = _CC.convergence(_subj, [None] * len(_lv), {"its values at the points every level holds": (
                _lv, None, True, _w, _nrm(_lv[-1], _w), _fl)}, formal_order=None)
            _unread = _unread_files([level_dump(_scope, k) for k in range(1, len(_lv) + 1)], work)
            out.append({"sequence": f"convergence {_kind}{'_' + _side if _side else ''} {_fld}", "values": [],
                        **({} if _c0.status == _CC.FAIL else {"informational": True}), "finding": (
                f"THE CONVERGENCE CHECK FAILS ON {_subj.upper()}: {_c0.reason}" if _c0.status == _CC.FAIL else
                f"CONVERGENCE CHECK NOT RUN for {_subj}: the mesh size of each level is measured from the run's "
                f"own field_level<k>.csv dumps and their declared cells (cells_level<k>.json), and "
                + (_same if _same else f"not all of them are read ({_unread})" if _unread else
                   "they are not all beside these files") + " (NOT CHECKED: no mesh sizes).")})
            continue
        # THE FORMAL ORDER AS THE CATALOGUE TAKES IT (catalogue_inputs.declared_order_why, the one reader: the element
        # config.json declares, else its Lagrange degree, k + 1 for point values; a pressure-like field of a mixed
        # element at its own order; for a transient field min(space, time) with the declared time integrator; and
        # none, with the reason, where the side's problem file and config.json differ or a declaration is
        # contradicted: item 9, 12 Nov 2026, from 10M)
        try:
            _p_formal, _p_why = declared_order_why(_scope, _fld, beside=True)
        except Exception:                                   # noqa: BLE001
            _p_formal, _p_why = None, ''
        _c = _CC.convergence(_subj, _hs,
                             {"its values at the points every level holds": (_lv, None, True, _w,
                                                                             _nrm(_lv[-1], _w), _fl)},
                             formal_order=_p_formal)
        if _p_formal is None and _p_why and _c.status == _CC.NOT_CHECKABLE:
            _c.reason += f" ({_p_why})"
        _q = (_c.numbers.get("quantities") or [{}])[0]
        _seqname = f"convergence {_kind}{'_' + _side if _side else ''} {_fld}"
        if passed is not None and _c.status == _CC.PASS:
            passed[_seqname] = {"order": _q.get("observed_order"), "subject": _subj, "home": _scope,
                                "formal": _q.get("formal_order"), "field": _fld,
                                "within_floor": bool(_q.get("within_floor"))}
        if _c.status == _CC.FAIL:
            out.append({
                "sequence": _seqname, "values": [], "priority": 80,
                "observed_order": _q.get("observed_order"), "formal_order": _q.get("formal_order"),
                "finding": (
                    f"THE CONVERGENCE CHECK FAILS ON {_subj.upper()}: {_c.reason} (mesh sizes measured from the "
                    f"run's dumps; element from {_d.get('how') or 'no declaration in config.json'}). A field converging at less than its element's "
                    f"order is not yet a converged result: look for an element of lower degree than declared, a "
                    f"first-order time integrator tied to h, volumetric locking, a low-order projection in "
                    f"post-processing, a constraint that never reaches the solved system (boundary values applied "
                    f"to the right-hand side or to the solution only) or one written into the system's own "
                    f"equations instead of its own added row and column (a mean's multiplier written into an "
                    f"existing unknown's column, so that every continuity equation gains a term), or -- on "
                    f"a coupled run -- an exchanged datum recovered to first order or a "
                    f"field converging to the solution of another problem (the equation and boundary checks "
                    f"of each side tell that apart).")})
        elif _c.status == _CC.NOT_CHECKABLE:
            out.append({
                "sequence": _seqname, "values": [], "informational": True,
                "finding": (f"CONVERGENCE CHECK NOT RUN for {_subj}: {_c.reason}"
                            + (f" ({_d.get('why')})" if _p_formal is None and _d.get("why")
                               and str(_d.get("why")) not in _c.reason else "") + ".")})
        _p_obs = _q.get("observed_order")
        if claimed_order is not None and _p_obs is not None and _p_obs < float(claimed_order) - _CC.TAU_P:
            out.append({
                "sequence": _seqname + " (claimed order)", "values": [claimed_order],
                "finding": (f"ORDER MISMATCH: you are about to claim order {claimed_order:g} but the observed order "
                            f"of your own levels of {_subj} is {_p_obs:.2f} over the three finest levels (the "
                            f"convergence check's observed order; tolerance {_CC.TAU_P:g}).")})
    return out


# ── NOT CHECKED: A RESULT WHOSE CHECKS DID NOT RUN IS NO CLEAN RESULT (development round 1, 15 Nov 2026) ───────────
#
# Measured on the round's records: in 15 runs that handed in a wrong result the last audit said clean, or named only
# its summary or its logs, while the convergence check of the delivered files, the equation check and the boundary
# check had not run, and its lead read that the checks "found nothing". A check that did not run judged nothing: the
# audit says NOT CHECKED, names each check that did not run with its reason, and leads with the inputs that are
# missing, each with the file or key that mends it.

def _files_order_at(work: Path, per: dict, kind: str, side: str, home: Path, formal: float):
    """The convergence check of a family of files of point values (`per`, an entry of _sequences_from_level_csvs'
    vectors) at the formal order `formal`, made as convergence_findings makes it (the declared weights, every point
    weighing the same where a declared table cannot be read; the files' printing floors; each level's mesh size from
    the side's dumps), or None where it cannot be made (no weights declared, no mesh sizes)."""
    from core import consistency as _CC
    from core.catalogue_inputs import point_values_floors as _pvf
    from tools.interface_stats import norm as _nrm
    import numpy as _np
    w, why = file_points_weights(per["points"], per.get("files", ()), kind, home, per.get("key_decimals"))
    if w is None and WEIGHTS_NOT_DECLARED in str(why):
        return None
    w = (_np.ones(len(per["points"])) if w is None else w).tolist()
    lv = per["levels"]
    if _dumps_same_points(work, side, len(lv), folder=home):
        return None
    hs = _measured_h(work, side, len(lv), folder=home)
    if hs is None:
        return None
    return _CC.convergence("the files", hs, {"its values at the points every level holds": (
        lv, None, True, w, _nrm(lv[-1], w), _pvf(per.get("files"), lv, w, home))}, formal_order=formal)


def files_beyond_their_dump(work: Path, passed: dict, vectors: dict | None = None) -> tuple:
    """({side folder: what its dump holds}, {side folder: (field, order, formal order, the cells' degree)}): THE FILES
    OF POINT VALUES AGAINST THE DEGREE OF THEIR SIDE'S DUMP.
      The first: a side whose declared element writes the field with degree k while its dump's cells are of a lower
    degree (catalogue_inputs.lower_degree_cells, a dump at the vertices of a field of degree 2), and whose files of
    point values (`vectors`, _sequences_from_level_csvs') pass the convergence check at that element's order k + 1
    (_files_order_at; the check of the files itself does not run there, the order the contradicted declaration states
    being undetermined): the field is of the declared degree and the dump holds its vertices only.
      The second: a side whose dump's cells are of the declared element's degree and whose files converge beyond that
    element's order by more than TAU_P (`passed` of convergence_findings): where the field is of a higher degree,
    dumped at the nodes of a lower one, the checks that read the dump judge its interpolant (said beside the equation
    check as measured, the higher degree a condition, not a reading: _reach_said). A family whose changes lie within
    their printing floor reads no order and is not counted."""
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    vertex, beyond = {}, {}
    sides: dict = {}

    def side_of(home):
        key = str(Path(home).resolve())
        if key not in sides:
            try:
                sides[key] = _CI.read_sides(work, [home])[0]
            except Exception:                                # noqa: BLE001
                sides[key] = None
        return key, sides[key]
    for (kind, tag, fld), per in sorted((vectors or {}).items()):
        if "interface" in kind or "iface" in kind or not isinstance(per, dict):
            continue
        home = _family_home(per.get("files"), work) or _scope_of(work, tag)
        key, s_ = side_of(home)
        if s_ is None or key in vertex:
            continue
        low = _CI.lower_degree_cells(s_, sorted(s_.dumps), fld)
        if low is None:
            continue
        k, cdeg, lv = low
        try:
            c = _files_order_at(work, per, kind, tag, Path(home), float(k + 1))
        except Exception:                                    # noqa: BLE001
            c = None
        q = ((c.numbers.get("quantities") or [{}])[0]) if c is not None else {}
        if c is None or c.status != _CC.PASS or q.get("within_floor") or q.get("observed_order") is None:
            continue
        vertex[key] = (f"its files of point values of {fld} converge at {float(q['observed_order']):.2f}, passing the "
                       f"convergence check at the order {k + 1} of the element its config.json declares (degree {k}), "
                       f"and the cells of its dump are of degree {cdeg} (level{'s' if len(lv) > 1 else ''} "
                       f"{', '.join(map(str, lv))}): the field is of the declared degree, and its dump holds it at the "
                       f"{'vertices' if cdeg == 1 else 'nodes of cells of degree ' + str(cdeg)} only, which cannot "
                       f"carry it. Write field_level<k>.csv at the nodes of cells of degree {k}"
                       + (" (the vertices and the edge midpoints: 6-node triangles, 9-node quadrilaterals)"
                          if k == 2 else "")
                       + " with those cells, in VTK order, in cells_level<k>.json, and keep the declared element: the "
                         "checks then judge the field itself")
    for rec in passed.values():
        order, formal, fld, home = rec.get("order"), rec.get("formal"), rec.get("field"), rec.get("home")
        if order is None or formal is None or home is None or rec.get("within_floor"):
            continue
        key, s_ = side_of(home)
        if s_ is None:
            continue
        levels = sorted(s_.dumps)
        cdegs = {int(s_.cells[lv][1]) for lv in levels if s_.cells.get(lv)}
        if (len(cdegs) == 1 and min(cdegs) > 0 and abs(float(formal) - (min(cdegs) + 1)) < 1e-9
                and float(order) > float(formal) + TAU_P):
            beyond[key] = (fld, float(order), float(formal), min(cdegs))
    return vertex, beyond


def _reach_said(findings: list, beyond: dict, work: Path) -> list:
    """The equation check's pass on a side whose files of point values converge beyond the order of the element its
    dump is written with (files_beyond_their_dump), with what the check judged said beside it: the dump's interpolant
    of a field of a higher degree, whose residual falls at the dump's own rate whatever the field solves within that
    interpolant's error. Measured: Navier-Stokes fields of degree 2 dumped at their vertices -- the right one, one
    without its convection and one with it of the other sign -- each satisfied the momentum check at the dump's rate,
    and dumped at the vertices and the edge midpoints the two wrong ones failed it."""
    if not beyond:
        return findings
    names = {}
    for key, rec in beyond.items():
        names[Path(key).name] = rec
    out = []
    for f in findings:
        seq = str(f.get("sequence") or "")
        side = seq.rsplit(" side ", 1)[-1] if (" side " in seq and seq.startswith(("equation check side",
                                                                                  "momentum check side"))) else ""
        rec = names.get(side)
        if rec and f.get("informational") and "SATISFIES" in str(f.get("finding") or ""):
            fld, order, formal, cdeg = rec
            f = dict(f, finding=str(f["finding"]) + (
                f" ITS REACH: the files of point values of {fld} converge at {order:.2f}, beyond the order {formal:g} "
                f"of the element its dump is written with (+ TAU_P), and this check judged the dump, of degree {cdeg} "
                f"(the field at its {'vertices' if cdeg == 1 else 'nodes'}): where the field is of a higher degree, "
                f"that is its interpolant, whose residual falls at the dump's own rate whatever the field solves "
                f"within the interpolant's error (a Navier-Stokes field of degree 2 without its convection, or with "
                f"it of the other sign, satisfies it alike on such a dump). Dumped at the nodes of the element its "
                f"field is computed with (for degree 2, the vertices and the edge midpoints), with that element "
                f"declared, the field itself is judged."))
        out.append(f)
    return out


def dump_first_findings(work: Path, findings: list, passed: dict, cat: dict) -> list:
    """THE DUMP FIRST: where a side's files of point values converge by themselves (their convergence check passed,
    `passed` of convergence_findings), the hand-in check finds them departing from the field the side's dump holds (it
    FAILS on a measured departure, not on points outside every cell), and the dump departs from the stated boundary
    data at its own boundary nodes (the catalogue's boundary check of the side FAILS) or lists a point more than once
    with two values (two rows within the coordinate identity of its declared digits, as repeated_points_why tells two
    points apart, whose values differ by more than two printings of one value can, 10^(1 - digits) of the larger: a
    code that writes one row per element corner repeats a point with one value), or fails its own convergence check of
    a field whose files pass theirs (the catalogue's convergence check of the side FAILS on that field), the dump is the
    first suspect: that is said, measured, and no
    equation check of the side is said as a verdict through that dump (its FAIL is NOT CHECKED with this reason, and so
    is its pass: development round 22, DL2 122B s3 entry 219 said "The side's equation is not judged through this dump"
    beside "SIDE work'S DISPLACEMENT SATISFIES ITS OWN MOMENTUM EQUATION ... judged on its own mesh dumps").
    Measured: two results whose files of point values converged at order 1.98 were given up after "NOT READY ... DOES
    NOT SATISFY THE MOMENTUM EQUATION", read through a dump with values on its boundary rows where the stated data are
    zero, and through a dump that listed each node three times. The hand-in check's departure is part of the rule: a
    solve that never applied its boundary data leaves files and dump that agree, and then the dump is not the suspect.
    THE THIRD SIGN (development round 22): files read from the field a solve computed converge only where that field
    does, so a dump that holds that field converges with them; one that does not is not it. Measured, SK2 397B seed 5
    (entries 169, 185): a Morley coefficient vector written as the dump, zero on its clamped boundary rows and each node
    once, failed its convergence check at rate 0.01 beside files passing theirs, the hand-in check measured a departure
    of 1.41, and the reply led with the equation check's verdict through that dump; seed 3 got the same reply. It is said
    where neither of the first two signs holds (they and their mend are said as before where one does), with the mend
    of a row (DUMP_ROW_VALUES).
    `cat`: the catalogue's result (catalogue_findings); returns the findings with these said."""
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    checks = list((cat or {}).get("checks") or [])
    if not checks or not passed:
        return findings
    out = list(findings)
    homes = {}
    for v in passed.values():
        if v.get("home") is not None:
            homes.setdefault(Path(v["home"]), []).append(v)
    for home, fams in sorted(homes.items(), key=lambda kv: str(kv[0])):
        name = home.name
        mine = [c for c in checks if str(getattr(c, "subject", "")).startswith(f"side {name},")]
        if not any(c.name == "hand_in" and c.status == _CC.FAIL and not (c.numbers or {}).get("outside")
                   for c in mine):
            continue
        departs = any(c.name == "boundary" and c.status == _CC.FAIL for c in mine)
        repeats = ""
        try:
            import numpy as _np
            from scipy.spatial import cKDTree as _Tree
            s = _CI.read_sides(work, [home])[0]
            rel = 10.0 ** (1 - _CI.declared_print_digits(s.cfg))
            for k in sorted(s.dumps):
                head, rows = s.dumps[k]
                X = _CI._coords(head, rows)
                V = rows[:, [i for i, h in enumerate(head) if h not in ("x", "y", "z")]]
                pairs = _Tree(X).query_pairs(r=float(_CI._side_tol(s)), p=_np.inf, output_type="ndarray")
                if len(pairs):
                    a, b = V[pairs[:, 0]], V[pairs[:, 1]]
                    pairs = pairs[_np.any(_np.abs(a - b) > rel * _np.maximum(_np.abs(a), _np.abs(b)), axis=1)]
                if len(pairs):
                    later = _np.unique(pairs.max(axis=1))
                    i = int(later[0])
                    j = int(pairs[pairs.max(axis=1) == i].min(axis=1).min())
                    repeats = (f"lists {len(later)} of its {len(X)} rows at a point an earlier row lists with another "
                               f"value (level {k}: row {i + 1} at (" + ", ".join(f"{c:.6g}" for c in X[i])
                               + f") repeats the point of row {j + 1}, within the coordinate identity of its digits)")
                    break
        except Exception:                                   # noqa: BLE001
            repeats = ""
        # THE THIRD SIGN (see the docstring): the dump's own convergence check of a field whose files passed theirs fails
        flds = {str(v.get("field")) for v in fams if v.get("field") is not None}
        unconv = any(c.name == "convergence" and c.status == _CC.FAIL
                     and str(getattr(c, "subject", "")).rsplit(", field ", 1)[-1] in flds for c in mine)
        if not departs and not repeats and not unconv:
            continue
        said = "; ".join(f"{v['subject']} at observed order {v['order']:.2f}" if v.get("order") is not None else
                         str(v["subject"]) for v in fams)
        what = (("departs from the stated boundary data at its own boundary nodes (the boundary check fails on it)"
                 if departs else "") + (" and " if departs and repeats else "") + (repeats if repeats else ""))
        mend = ("A dump written from the solution vector your files are read from, at the code's own dof positions, "
                "holds the boundary data to round-off and lists each node once: write it so")
        if not departs and not repeats:
            what = ("does not converge at the order of the element your config.json declares (the convergence check "
                    "fails on it)")
            mend = DUMP_ROW_VALUES + " Write it so"
        for i, f in enumerate(out):
            sq = str(f.get("sequence", ""))
            _verdict = " ".join(str(f.get("finding", "")).split())
            if sq in (f"momentum check side {name}", f"equation check side {name}") and (
                    (not f.get("informational") and "DOES NOT SATISFY THE" in _verdict)
                    or (f.get("informational") and " SATISFIES ITS OWN " in _verdict)):
                out[i] = {"sequence": sq, "values": [], "priority": 26, "informational": True, "finding": (
                    f"SIDE {name}'S EQUATION IS NOT JUDGED THROUGH ITS DUMP (NOT CHECKED): the dump is the first "
                    f"suspect (dump first side {name}), and a residual read through a dump that is not the field is "
                    f"no verdict on the field.")}
        out.append({"sequence": f"dump first side {name}", "values": [], "priority": 5, "finding": (
            f"THE DUMP IS THE FIRST SUSPECT ON SIDE {name}: your files of point values converge by themselves ({said}), "
            f"the hand-in check finds them departing from the field your dump holds, and your field_level<k>.csv "
            f"{what}. {mend}, with its cells, before you change the solve or give up the result. The side's equation "
            f"is not judged through this dump.")})
    return out


def _unjudged(vectors: dict, conv: list, cat: dict, work=None) -> list:
    """[(check, why)] of the checks that judge a result and did not run on it: the convergence check of the delivered
    files (convergence_findings: no family of per-level files of point values judged; the files of point values in the
    result's folder `work` that are on disk and are not read are named with their reason), the equation check (the
    catalogue's weak-form check of a field NOT_CHECKABLE, or no dump read), the boundary check (likewise) and the
    hand-in check (math review of b9b37cfc, M6: a label condition; where it could not run on a file the result hands in,
    its finding is informational, and "clean" means every check that judges a result ran)."""
    from core import consistency as _CC
    out = []
    fams = [key for key in vectors if not ("interface" in key[0] or "iface" in key[0]) and isinstance(vectors[key], dict)]
    seqs = [f"convergence {k}{'_' + s if s else ''} {f}" for k, s, f in fams]
    said = {f.get("sequence"): str(f.get("finding", "")) for f in conv
            if f.get("informational") and "CONVERGENCE CHECK NOT RUN" in str(f.get("finding", ""))}
    if not fams:
        _unread = _unread_files(_field_files(work), work) if work is not None else ""
        out.append(("the convergence check of your delivered files", "no family of per-level files of point values "
                    "(<kind>_level<k>.csv, the same points at every level) holds three levels or more"
                    + (f"; on disk and not read: {_unread}" if _unread else "")))
    elif all(sq in said for sq in seqs):
        whys = [said[sq].split(": ", 1)[-1].rstrip(".") for sq in seqs]
        out.append(("the convergence check of your delivered files", _whole_or_cut("; ".join(dict.fromkeys(whys)), 700)))
    checks = list(cat.get("checks") or [])
    # WHY A CHECK OF THE DUMPS DID NOT RUN, said as what happened (A2): the catalogue failed on the dumps it read, or it
    # read them and the checks of the side could not run (their own reasons), or no dump was read at all
    if cat.get("error"):
        none_why = (f"the catalogue failed on the dumps it read ({', '.join(cat.get('dumps') or [])}: "
                    f"{cat['error']}): a defect in the check, not a verdict on your result")
    elif checks:
        _side_why = [f"{c.subject}: {c.reason}" for c in checks if c.status == _CC.NOT_CHECKABLE]
        none_why = ("the catalogue read the dumps and could not judge the field" + (": " + _whole_or_cut("; ".join(
            dict.fromkeys(_side_why)), 500) if _side_why else ""))
    else:
        none_why = "no side's field_level<k>.csv dumps with their cells_level<k>.json were read"
    of: dict = {}                                            # why checks did not run -> the check it is said of

    def _why(open_, words: str) -> str:                      # each reason once, a check said before that has it named
        return _whole_or_cut(_said_once((c.subject, c.reason if of.setdefault(c.reason, words) == words else
                                         f"the reason of {of[c.reason]}") for c in open_), 700)
    for name, words in (("weak_form", "the equation check"), ("boundary", "the boundary check")):
        mine = [c for c in checks if c.name == name]
        if not mine:
            out.append((words, none_why))
        else:
            open_ = [c for c in mine if c.status == _CC.NOT_CHECKABLE]
            if open_:
                out.append((words, _why(open_, words)))
    # THE HAND-IN CHECK, where the result hands in files of point values and it could not run on one of them
    open_ = [c for c in checks if c.name == "hand_in" and c.status == _CC.NOT_CHECKABLE]
    if open_:
        out.append(("the hand-in check", _why(open_, "the hand-in check")))
    return out


def _TIME_SCHEMES() -> dict:
    """The declared time integrators the formal order table holds (vv_standards.TIME_SCHEME_ORDER, the one table)."""
    from tools.vv_standards import TIME_SCHEME_ORDER
    return TIME_SCHEME_ORDER


# THE CHECKS THAT READ A SIDE'S DUMP, by the opening of their findings' sequences: the catalogue's convergence, boundary
# and weak-form checks of the side's field, and the equation and momentum checks (one list for the sentences that say
# which checks read the dump: _dump_and_hand_in_disagree, _failed_through_suspect_dumps)
_DUMP_CHECK_SEQS = ("convergence check side", "boundary check side", "weak_form check side", "equation check side",
                    "momentum check side")


def _failed_through_suspect_dumps(findings: list, passed: dict) -> str:
    """'' or THE FAILED-CHECK RULE'S WORDS WHERE EVERY CHECK THAT FAILS READS A DUMP THAT IS THE FIRST SUSPECT (development
    round 22): the sides whose dump is the first suspect (dump_first_findings), and every finding of a failed check
    (_check_failed) one of such a side's checks of its dump (_DUMP_CHECK_SEQS) or its hand-in check, which measures the
    files of point values against that dump. Then the rule names the failing checks, says that they read the dump and
    not the files to be delivered, that those files pass the check that reads them alone (their convergence check,
    `passed` of convergence_findings, as dump_first_findings says it), and the mend of a row (DUMP_ROW_VALUES), so that
    the checks can judge the field; the files stay no result until a check has judged it, and nothing tells the agent
    to hand them in. Where any other check fails, '': the rule as decided, "report the result as not obtained" where no
    mend is known. Measured: DL2 122B s4 (entry 135) and SK2 397B s5 (entries 169, 185) were told the decided words
    where only the checks that read a wrong dump failed beside right hand-ins; both gave up."""
    suspects = sorted({str(f.get("sequence", ""))[len("dump first side "):] for f in findings
                       if str(f.get("sequence", "")).startswith("dump first side ") and not f.get("informational")})
    if not suspects:
        return ""
    names: set = set()
    for f in findings:
        if not _check_failed(f):
            continue
        seq = str(f.get("sequence", ""))
        side = seq.split(" side ", 1)[1].split(",")[0].strip() if " side " in seq else ""
        if side not in suspects:
            return ""
        if seq.startswith(_DUMP_CHECK_SEQS):
            names.add(seq.split(" side ", 1)[0])
        elif not seq.startswith("hand_in check side "):
            return ""
    its = [n for n in (q[:-len(" side")] for q in _DUMP_CHECK_SEQS) if n in names]
    said = "; ".join(f"{v['subject']} at observed order {v['order']:.2f}" if v.get("order") is not None else
                     str(v["subject"]) for v in (passed or {}).values()
                     if v.get("home") is not None and Path(v["home"]).name in suspects)
    return ("every check that fails here reads your dump, the first suspect (field_level<k>.csv of side"
            + ("s " if len(suspects) > 1 else " ") + ", ".join(suspects) + "): "
            + "".join(f"its {n}" + (" and " if i < len(its) - 1 else ", and ") for i, n in enumerate(its))
            + "the hand-in check, which measures your files of point values against it; those files pass the check "
              "that reads them alone, their convergence check (" + said + "). Mend the dump so that the checks can "
              "judge the field: " + DUMP_ROW_VALUES + " Until a check has judged the field, do not hand these files in "
              "as a result.")


def _dump_and_hand_in_disagree(findings: list, vectors: dict, conv: list, checks=None) -> str:
    """'' or the lead's sentences on the dump and the files of point values, each said from what the catalogue's
    hand-in check of a family measured (E2, development round 2; B5, development round 3, 18 Nov 2026: a
    disagreement is said only where it is measured):
      THE DUMP AND THE HAND-IN DISAGREE where the hand-in check found a family's files departing from the field the
      dump holds (it FAILS, or no weights are declared and a value departs beyond its own floor), with what the other
      checks found at each end (the checks that read the dump fail while the files' own convergence check passes, or
      the files' convergence check fails while no check of the dump does): one of the two is not the field;
      THE DUMP AND THE HAND-IN AGREE where the hand-in check of a family passed and a check of the same side fails (a
      check that reads its dump, or the convergence check of that family's files): the files equal the dump within
      its floor, so the failing check judges the field both hold. Whether that is the field the solve computed is not
      measured (F-B5, development round 4, 20 Nov 2026): a step that wrote both from the solve's values is the same in
      both: in one run one index shift wrote both, the solve right and the files and the dump wrong, while the
      sentence sent the search to the solve and its data.
    Where the hand-in check did not measure the two (it could not run for another reason, it fails because a file's
    points lie in no cell of its side, or the family has none), nothing is said of them. `checks`: the catalogue's
    checks (catalogue_findings' result); without them only a failing hand-in check, read from `findings`, is said.
    Measured until then: the disagreement was asserted wherever
    a check of the dump failed beside a passing convergence check of the files, a state a wrong solve makes by itself
    (it converges at its own order), and in every replayed case of development round 3 where it fired so (DU2 s2,
    FC2 s4, SK1 s5, FE2 s1, s2, FB2 s1) the hand-in check passed in the same audit: the sentence pointed away from the
    solve."""
    def _txt(f):
        return " ".join(str(f.get("finding", "")).split())

    def _side_of_seq(seq: str) -> str:
        return seq.split(" side ", 1)[1].split(",")[0].strip() if " side " in seq else ""
    dump_seqs = [(str(f.get("sequence", "")).split(" side")[0], _side_of_seq(str(f.get("sequence", ""))))
                 for f in findings
                 if not f.get("informational") and (
                     str(f.get("sequence", "")).startswith(_DUMP_CHECK_SEQS)
                     and (" CHECK FAILS ON " in _txt(f) or "DOES NOT SATISFY THE" in _txt(f)))]
    dump_failed = sorted({name for name, _s in dump_seqs})
    dump_failed_of: dict = {}
    for name, s in dump_seqs:
        dump_failed_of.setdefault(s, set()).add(name)
    fams = [key for key in vectors if not ("interface" in key[0] or "iface" in key[0]) and isinstance(vectors[key], dict)]
    seqs = {f"convergence {k}{'_' + s_ if s_ else ''} {fl}": (k, s_) for k, s_, fl in fams}
    judged = {str(f.get("sequence", "")) for f in conv}
    # A FAMILY PASSES WHERE EVERY FIELD OF IT DOES (development round 22, C1 397B s5 entry 334: "the convergence check of
    # your delivered files (solution_level<k>_A.csv, ...) passes" beside the same reply's failing "convergence
    # solution_A u", side A's T passing)
    _some_judged = {f"{k}_level<k>{'_' + s_ if s_ else ''}.csv" for sq, (k, s_) in seqs.items() if sq in judged}
    passed = sorted({f"{k}_level<k>{'_' + s_ if s_ else ''}.csv" for sq, (k, s_) in seqs.items() if sq not in judged}
                    - _some_judged)
    conv_failed = sorted({f"{seqs[sq][0]}_level<k>{'_' + seqs[sq][1] if seqs[sq][1] else ''}.csv" for f in conv
                          for sq in [str(f.get("sequence", ""))] if sq in seqs and not f.get("informational")
                          and " CHECK FAILS ON " in _txt(f)})
    # THE HAND-IN CHECK'S OWN VERDICT per (side, family): the worst over the family's fields
    rank = {"FAIL": 3, "BEYOND": 2, "OPEN": 1, "PASS": 0}
    verdict: dict = {}

    def _put(side_name, fam, v):
        if fam and rank[v] > rank.get(verdict.get((side_name, fam)), -1):
            verdict[(side_name, fam)] = v
    if checks is not None:
        for c in checks:
            if getattr(c, "name", None) != "hand_in":
                continue
            subj = str(getattr(c, "subject", ""))
            m = re.search(r", ([^,]*_level<k>[^,]*\.csv)", subj)
            st, why = str(getattr(c, "status", "")), str(getattr(c, "reason", ""))
            # a file whose points lie in no cell of its side (catalogue_inputs._in_no_cell) FAILS with no value
            # compared: it measured no departure from the dump, and nothing is said of the two
            outside = bool((getattr(c, "numbers", None) or {}).get("outside"))
            _put(subj[5:].split(",")[0].strip() if subj.startswith("side ") else "", m.group(1) if m else "",
                 "FAIL" if st == "FAIL" and not outside else "PASS" if st == "PASS" else
                 "BEYOND" if "departs beyond its own floor" in why else "OPEN")
    else:
        for f in findings:
            sq = str(f.get("sequence", ""))
            if (not f.get("informational") and sq.startswith("hand_in check") and " CHECK FAILS ON " in _txt(f)
                    and "in no cell of the level's dump, beyond the location floor of every cell" not in _txt(f)):
                m = re.search(r", ([^,]*_level<k>[^,]*\.csv)", sq)
                _put(_side_of_seq(sq), m.group(1) if m else "", "FAIL")
    disagree = sorted({fam for (_s, fam), v in verdict.items() if v in ("FAIL", "BEYOND")})
    agree = sorted({fam for (s, fam), v in verdict.items() if v == "PASS" and fam not in disagree
                    and (dump_failed_of.get(s) or fam in conv_failed)})
    out = []
    if disagree:
        detail = []
        if dump_failed and passed:
            detail.append(f"the checks that read your dump fail ({', '.join(dump_failed)}) while the convergence check "
                          f"of your delivered files ({', '.join(passed)}) passes")
        mirror = [fam for fam in disagree if fam in conv_failed]
        if mirror and not dump_failed:
            detail.append(f"the convergence check of your delivered files ({', '.join(mirror)}) fails while no check "
                          f"of your dump does")
        out.append("THE DUMP AND THE HAND-IN DISAGREE: the hand-in check finds your files of point values ("
                   + ", ".join(disagree) + ") departing from the field your dump holds" + "".join("; " + d for d in detail)
                   + ". The checks of the field read the dump, field_level<k>.csv at its nodes through cells_level<k>.json; "
                   "the hand-in is your files of point values at the task's points. One of the two is not the field your "
                   "solve computed: before you change the solve or give up the result, find which -- write both from the "
                   "same solution, the dump's rows at the mesh's own nodes in the reference (undeformed) coordinates with "
                   "its cells in VTK order, each value of a file read from the field at its point.")
    if agree:
        failing = sorted({n for (s, fam), v in verdict.items() if fam in agree for n in dump_failed_of.get(s, ())})
        failing += [f"the convergence check of your {fam}" for fam in agree if fam in conv_failed]
        out.append("THE DUMP AND THE HAND-IN AGREE: the hand-in check finds your files of point values ("
                   + ", ".join(agree) + ") equal to the field your dump holds, within its floor, so the failing check"
                   + ("s" if len(failing) > 1 else "") + " (" + ", ".join(failing) + ") judge" + ("" if len(failing) > 1
                                                                                                  else "s")
                   + " the field both hold. Whether that is the field your solve computed is not measured here: a step "
                   "that wrote both from the solve's values (their order, their nodes, their points) is the same in "
                   "both.")
    return "\n".join(out)


def _missing_inputs(work: Path, vectors: dict, vertex: dict | None = None) -> list:
    """The inputs the checks of a result need and do not find, each with the file or key that mends it: the dumps
    (field_level<k>.csv at the mesh nodes, at least three levels) and their cells (cells_level<k>.json), what the
    side's config.json leaves undetermined (core.catalogue_inputs.undetermined_why: the problem file's keys, the
    declarations, a contradicted one), for a side whose problem states t_end the step dumps of every level
    (field_level<k>_step<n>.csv on the level's nodes), config.json "dt_over_h" and a "time_scheme" the table holds (A3),
    the weights of each family of per-level files of point values ("<kind>_weights"), and each handed-in file whose
    own header is not its dump's (catalogue_inputs.headers_why)."""
    from core import catalogue_inputs as _CI
    from core import consistency as _CC
    out = []
    parts = _side_dirs(work)
    dirs = [d for d in parts if any(d.glob("field_level*.csv"))]
    if not parts and any(work.glob("field_level*.csv")):
        dirs = [work]
    if not dirs:
        out.append("field_level<k>.csv of every level: your field at the mesh nodes (columns x, y[, z] and the "
                   "field's, under the names your per-level files use), with cells_level<k>.json beside it "
                   "({\"degree\": k, \"cells\": node index lists into the dump's rows, VTK order})")
    else:
        try:
            sides = _CI.read_sides(work, dirs)
        except Exception:                                    # noqa: BLE001
            sides = []
        for s in sides:
            tag = f"{s.name}/" if s.dir.resolve() != Path(work).resolve() else ""
            levels = sorted(s.dumps)
            if len(levels) < _CC.MIN_LEVELS:
                _unread = _said_once((f"{tag}field_level{k}.csv", why) for k, why in sorted(s.unread.items()))
                out.append(f"{tag}field_level<k>.csv of {_CC.MIN_LEVELS} levels or more (it holds "
                           f"{len(levels)})" + (f"; on disk and not read: {_unread}" if _unread else ""))
            nocells = sorted(k for k in levels if k not in s.cells)
            if nocells:
                out.append(f"{tag}cells_level<k>.json for level(s) {', '.join(map(str, nocells))}: "
                           f"{_whole_or_cut(s.cells_why.get(nocells[0], 'no cells declared'), 300)}")
            same = _CI.same_points_why(s, levels)
            if same:
                out.append(f"{tag}field_level<k>.csv at each level's own mesh nodes: {same}")
            cur = _CI.current_coordinates_why(s, levels)
            if cur:
                out.append(f"{tag}field_level<k>.csv at the reference coordinates: {cur}")
            unc = _CI.unconverged_why(s, levels)
            if unc:
                out.append(f"{tag}the files of every level from a coupling that converged: {unc}")
            # A DUMP AT THE VERTICES OF A FIELD OF THE DECLARED DEGREE (files_beyond_their_dump): the dump is what mends
            # it, said before the declaration it contradicts
            _vx = (vertex or {}).get(str(Path(s.dir).resolve()))
            if _vx:
                out.append(f"{tag}field_level<k>.csv and cells_level<k>.json at the nodes of the declared element: {_vx}")
            und = _CI.undetermined_why(s, levels)
            if und:
                # WHICH STATEMENT THE FILES ON DISK SOLVE, measured where config.json and the problem differ
                # (catalogue_inputs.files_statement_why): said with the difference, as information
                try:
                    _fs = _CI.files_statement_why(s, levels, work) if s.problem_why else ""
                except Exception:                            # noqa: BLE001
                    _fs = ""
                out.append(f"{tag}config.json: {_whole_or_cut(und, 500)}" + (f"; {_fs}" if _fs else ""))
            # A HAND-IN FILE'S OWN HEADER (catalogue_inputs.headers_why, the hand-in check's own tests): a file whose
            # columns are not its dump's is mended in the file, and is said whatever else is undetermined
            try:
                for _fams, _itf in ((_CI.delivered_files(s, work, len(sides), "field", sides), False),
                                    (_CI.delivered_files(s, work, len(sides), "interface", sides), True)):
                    for _fam, _by in sorted(_fams.items()):
                        _h = _CI.headers_why(s, _by, interface=_itf, root=work)
                        if _h:
                            out.append(_h)
            except Exception:                                # noqa: BLE001
                pass
            if s.elem.get("degree") is None and s.elem.get("why") and s.elem["why"] not in (und or ""):
                out.append(f"{tag}config.json: {s.elem['why']}")
            # A TRANSIENT SIDE (its problem states t_end): what its checks need, listed where it lacks it (A3,
            # development round 2, 17 Nov 2026: these stood only under WHY EACH DID NOT RUN, and 'missing' was empty)
            if _CI._transient(s):
                nostep = [k for k in levels if not _CI._level_steps(s, k)]
                if nostep:
                    out.append(f"{tag}field_level<k>_step<n>.csv for every time step n = 0..N of level(s) "
                               f"{', '.join(map(str, nostep))}, each your field at that step on the level's own mesh "
                               f"nodes (the rows of field_level<k>.csv, whose cells_level<k>.json it shares): the "
                               f"equation check judges a transient field's weak form at the declared time levels")
                if s.cfg.get("dt_over_h") in (None, "", 0, False):
                    out.append(f"{tag}config.json \"dt_over_h\": your time step over the mesh size, the step "
                               f"refined with the mesh: the convergence check of a transient field judges it at "
                               f"min(space, time) order, which holds only with the time step proportional to h")
                _ts = str(s.cfg.get("time_scheme") or "").strip().lower().replace(" ", "_")
                if _ts not in _TIME_SCHEMES():
                    out.append(f"{tag}config.json \"time_scheme\": "
                               + ("not declared" if not _ts else f"{s.cfg.get('time_scheme')!r} has no order in the "
                                                                 f"table")
                               + f"; one of {', '.join(sorted(set(_TIME_SCHEMES())))}")
    for (kind, side, fld), v in sorted(vectors.items()):
        if "interface" in kind or "iface" in kind or not isinstance(v, dict):
            continue
        _fam, _own, _mend = _family_no_side_owns(v.get("files"), work, parts)
        if _own:
            # A FAMILY NO SIDE OWNS (the one ownership rule, _home_of): what mends it is its name, said with the
            # family and its tag as its files write them (the families are grouped by their tags in capitals). It was
            # listed as lacking declared weights; under its side's tag the same files are judged with the weights that
            # side declares
            item = (f"{_fam}: {_own}, so no side's field is compared with it: a file of point values is named by its "
                    f"side, {_mend}")
            if item not in out:
                out.append(item)
            continue
        # (the family's side by the one ownership rule, _family_home, as the convergence finding reads it)
        w, why = file_points_weights(v["points"], v.get("files", ()), kind,
                                     _family_home(v.get("files"), work) or _scope_of(work, side),
                                     v.get("key_decimals"))
        if w is None and why:
            item = (f"config.json \"{kind}_weights\": the name of a CSV file beside it, header x, y(, z), w, one row "
                    f"per point, the weight of each point of your {kind}_level<k> files" if "carry no declared weights"
                    in why else f"config.json \"{kind}_weights\": {why}")
            if item not in out:
                out.append(item)
    return list(dict.fromkeys(out))


def _not_checked_text(unjudged: list, missing: list) -> str:
    """The NOT CHECKED finding: the checks that did not run, the inputs that mend them first."""
    names = ", ".join(c for c, _w in unjudged)
    return (f"NOT CHECKED: {names} did not run on these files, so nothing here says whether your result is right or "
            f"wrong. " + (("WHAT IS MISSING, each with what mends it: " + "; ".join(
                f"({i}) {m}" for i, m in enumerate(missing, 1)) + ". ") if missing else "")
            + "WHY EACH DID NOT RUN: " + _said_once(unjudged) + ".")


def _reason_once(findings: list, said: dict) -> list:
    """The findings, a reason that the catalogue's checks give (`said`: {the reason: the note that says it}) said by that
    note alone: another note that gives it word for word, whole or cut as the convergence check's is, names that note."""
    out = []
    for f in findings:
        text = str(f.get("finding", ""))
        for why, note in (said or {}).items():
            short = f"the reason is said under {note}"
            if f.get("informational") and not str(f.get("sequence", "")).startswith(note):
                for words in (why, _whole_or_cut(why, _BESIDE_CHARS)):
                    text = text.replace(words, short) if len(words) > len(short) else text
        out.append(f if text == f.get("finding") else dict(f, finding=text))
    return out


def audit(work_dir: str, claimed_order: float | None = None,
          summary_path: str | None = None, review_on_record: bool | None = None,
          review_note: str = "") -> dict:
    """The three questions, answered from the agent's own files.

    `summary_path` is the caller's hint for the agent's summary/answer file
    (a harness knows which file it just saw written); without it the file is
    discovered by name (result / summary / report / answer). `review_on_record`:
    whether the server's record holds an approving review of this result's setup
    (audit_results looks it up; None where the caller did not, and the label's
    reasons then say so), with `review_note` saying how it was resolved."""
    work = resolve_under_cell(work_dir)
    if summary_path:
        _SUMMARY_HINT[str(work)] = summary_path
    findings: list[dict] = []
    # A PROBLEM FILE THAT IS NOT THE ONE SUPPLIED ANY MORE, first: no check judges its side against its problem
    findings.extend(_guarded("supplied_problem_findings", supplied_problem_findings, work))
    findings.extend(_guarded("residual_findings", residual_findings, work))
    # A COUPLING HISTORY THAT REPEATS ANOTHER LEVEL'S, in part (a whole repeated history is residual_findings')
    findings.extend(_guarded("repeated_history_findings", repeated_history_findings, work))
    # A LEVEL WHOSE FILES A COUPLING WROTE WITHOUT CONVERGING, before any statistic across the levels
    findings.extend(_guarded("unconverged_level_findings", unconverged_level_findings, work))
    _cat_res: dict = {}                 # the catalogue's result, its checks and label (catalogue_findings)
    findings.extend(_guarded("catalogue_findings",
                             lambda w: catalogue_findings(w, result_out=_cat_res,
                                                          review_on_record=bool(review_on_record)), work))
    findings.extend(_guarded("diverged_exports_findings", diverged_exports_findings, work))
    findings.extend(_guarded("nonfinite_interface_findings", nonfinite_interface_findings, work))
    findings.extend(_guarded("nonfinite_deliverable_findings", nonfinite_deliverable_findings, work))
    # THE LADDER, READ FIRST: an open step of it names what a level's deliverables still are, in its own order, and the
    # completeness finding names an absent family of the hand-in where no ladder reads the result or it reads it done,
    # AND ONCE THE HAND-IN IS BEING MADE, WHATEVER THE LADDER'S STEP (_hand_in_made). Measured, development round 13 (4 Dec
    # 2026): a coupled run whose fields were right wrote its summary with every side's interface files in the sides'
    # folders and none in the hand-in; the ladder's step 4 said "interface files for no side(s)" and began with further
    # levels to run, the finding that names the missing files was withheld for that open step, and the run handed in
    # without them
    try:
        _ladder = coupled_ladder(work)
    except Exception:                                   # noqa: BLE001
        _ladder = None
    _whole = _ladder is None or int(_ladder.get("step") or 0) >= 6 or _hand_in_made(work)
    findings.extend(_guarded("completeness_findings", lambda w: completeness_findings(w, whole=_whole), work))
    findings.extend(_guarded("ndof_ladder_findings", ndof_ladder_findings, work))
    findings.extend(_guarded("interface_point_set_findings", interface_point_set_findings, work))
    findings.extend(_guarded("probe_sampling_findings", probe_sampling_findings, work))
    findings.extend(_guarded("point_span_findings", point_span_findings, work))
    findings.extend(_guarded("z_column_findings", z_column_findings, work))
    findings.extend(_guarded("unlaunched_participants_findings", unlaunched_participants_findings, work))
    findings.extend(_guarded("run_log_identity_findings", run_log_identity_findings, work))
    findings.extend(_guarded("summary_names_findings", summary_names_findings, work))
    findings.extend(_guarded("missing_fields_findings", missing_fields_findings, work))
    seqs = _sequences_from_workdir(work)
    _mag_src: dict = {}                 # the finest-level file each magnitude was read from
    _level_vectors: dict = {}
    csvs = _sequences_from_level_csvs(work, sources=_mag_src, vectors=_level_vectors)
    if "__ambiguous__" in csvs:
        # KEEP WHAT IS ALREADY KNOWN. This rebuilt the findings list from
        # scratch, so a residual history that had already been read and found
        # broken was dropped the moment two files collided on one per-level
        # slot. The two are independent — the residual check needs no per-level
        # field files at all, and the ambiguity is about which field file to
        # read — so reporting only the ambiguity told the agent to tidy its
        # filenames while saying nothing about a coupling that never converged.
        # THE INTERFACE FINDING SURVIVES AN AMBIGUOUS FIELD SET, for the
        # same reason the residual one does: it reads interface files, not
        # the per-level field slot that collided. So do the identity /
        # sampling / continuity checks — each reads its own files, none of
        # them the collided per-level field slot.
        # GUARDED HERE AS IN THE NORMAL BRANCH: called directly, one check that raised on a malformed
        # interface or log file ended audit() before the ambiguity finding and every later check.
        findings.extend(_guarded("unparsed_level_files_findings", unparsed_level_files_findings, work))
        findings.extend(_guarded("solver_stopped_findings", solver_stopped_findings, work))
        findings.extend(_guarded("febio_deck_findings", febio_deck_findings, work))
        findings.extend(_guarded("febio_node_log_findings", febio_node_log_findings, work))
        findings.extend(_guarded("interface_continuity_findings", interface_continuity_findings, work))
        findings.extend(_guarded("interface_column_copy_findings", interface_column_copy_findings, work))
        findings.extend(_guarded("identical_solution_levels_findings", identical_solution_levels_findings, work))
        findings.extend(_guarded("wrong_level_run_log_findings", wrong_level_run_log_findings, work))
        findings.extend(_guarded("solution_rows_grow_findings", solution_rows_grow_findings, work))
        findings.extend(_guarded("data_compatibility_findings", data_compatibility_findings, work))
        findings.extend(_guarded("unread_config_key_findings", unread_config_key_findings, work))
        findings.extend(_guarded("equation_findings", equation_findings, work))
        findings = findings + [
            {"sequence": "level files", "values": [],
             "finding": (
                 "AMBIGUOUS INPUT: more than one file matches "
                 "the per-level pattern at the top level (" +
                 ", ".join(csvs["__ambiguous__"][:4]) +
                 "). I will not guess which is your answer — "
                 "name your per-level files uniquely, or "
                 "remove the stale ones, and re-run this "
                 "check.")}]
        return {"sequences_found": 0, "clean": False,
                "what_to_fix_next": what_to_fix_next(findings),
                "findings": findings,
                "note": ("the per-level field check did not run: input was "
                         "ambiguous. Any other finding above DID run and "
                         "stands.")}
    seqs.update(csvs)
    # near-zero field: the loads may never have been applied at all
    _uniform_seen: set = set()
    for label, seq in list(seqs.items()):
        # "< 1e-8" must INCLUDE exact zero — the three 4C runs that wired
        # VAL: [0.0], FUNCT: [0] delivered fields of literal 0.0 everywhere,
        # and "0 < x" excluded precisely them.
        # ONE VALUE EVERYWHERE IS NOT A FIELD. Measured on a run whose 4C
        # side delivered a temperature of 8.5e13 at every probe point of every
        # level (a scalar-transport deck with no Dirichlet condition the field
        # could read): the audit led with a run-log format defect and never
        # mentioned the column, because nothing here asked whether a field
        # VARIES. The near-zero check below is this check's mirror image.
        if label.startswith("spread_") and seq and seq[0] <= _RF0:
            _tag, _, _f = label[len("spread_"):].rpartition("_")
            _mag = (seqs.get(f"magnitude_{_tag}_{_f}") or [0.0])[0]
            _key = (_f, f"{_mag:.6e}")
            if _key in _uniform_seen:
                continue                 # the same column read through another file family
            _uniform_seen.add(_key)
            _uf = _uniform_finding(work, label, seq, _mag_src, _f, _tag, _mag)
            if _uf:
                findings.append(_uf)
            continue
        # ZERO EVERYWHERE IS THE CATALOGUE'S DEFINITION (core.consistency.solve): every value exactly 0.0. A
        # field that is merely small is a small field (measured: the old 1e-8 rule fired on a correct run).
        if label.startswith("magnitude_") and seq and seq[0] == 0.0:
            _nz = _near_zero_finding(work, label, seq, _mag_src)
            if _nz:
                findings.append(_nz)
    _conv_passed: dict = {}
    _conv = convergence_findings(work, _level_vectors, claimed_order, passed=_conv_passed)
    findings.extend(_conv)
    # THE FILES OF POINT VALUES AGAINST THE DEGREE OF THEIR SIDE'S DUMP (files_beyond_their_dump)
    try:
        _vertex, _beyond = files_beyond_their_dump(work, _conv_passed, _level_vectors)
    except Exception:                                   # noqa: BLE001
        _vertex, _beyond = {}, {}
    # THE RESOLVED PATH, LIKE EVERY OTHER CHECK. Measured: two cells called this
    # with work_dir='.' and were told "YOUR SUMMARY FILE IS MISSING OR EMPTY"
    # with RESULT.txt on disk; one burned four of its last calls on it.
    findings.extend(contract_findings(work))
    findings.extend(_guarded("zero_channel_findings", zero_channel_findings, work))
    findings.extend(_guarded("unparsed_level_files_findings", unparsed_level_files_findings, work))
    findings.extend(_guarded("solver_stopped_findings", solver_stopped_findings, work))
    findings.extend(_guarded("febio_deck_findings", febio_deck_findings, work))
    findings.extend(_guarded("febio_node_log_findings", febio_node_log_findings, work))
    findings.extend(_guarded("fourc_field_findings", fourc_field_findings, work))
    findings.extend(_guarded("interface_continuity_findings", interface_continuity_findings, work))
    findings.extend(_guarded("interface_column_copy_findings", interface_column_copy_findings, work))
    findings.extend(_guarded("identical_solution_levels_findings", identical_solution_levels_findings, work))
    findings.extend(_guarded("wrong_level_run_log_findings", wrong_level_run_log_findings, work))
    findings.extend(_guarded("solution_rows_grow_findings", solution_rows_grow_findings, work))
    # NOT VOLUNTARY: see equation_findings. The one check that separates a field
    # converging to the right function from one converging to a wrong one was
    # called in 1 of 1118 recorded coupled runs, so it is computed here from the
    # agent's own files and reported whether or not it was asked for.
    findings.extend(_guarded("data_compatibility_findings", data_compatibility_findings, work))
    findings.extend(_guarded("unread_config_key_findings", unread_config_key_findings, work))
    findings.extend(_guarded("equation_findings", equation_findings, work))
    findings = _reach_said(findings, _beyond, work)
    # THE DUMP FIRST (dump_first_findings): files that converge by themselves beside a dump that is not the field
    try:
        findings = dump_first_findings(work, findings, _conv_passed, _cat_res)
    except Exception:                                   # noqa: BLE001
        pass
    findings = _reason_once(findings, _cat_res.get("open"))
    # NOT CHECKED (see _unjudged): a result whose convergence, equation, boundary or hand-in check did not run is not
    # clean, and the inputs that are missing lead (never "found nothing")
    try:
        _unj = _unjudged(_level_vectors, _conv, _cat_res, work)
        _miss = _missing_inputs(work, _level_vectors, vertex=_vertex) if _unj else []
    except Exception as _exc:                           # noqa: BLE001
        _unj, _miss = [("the checks of this result", f"they could not be read ({type(_exc).__name__})")], []
    if _unj:
        # it ranks after every defect a check that ran found (a defect leads, as before), and leads where none did: in
        # place of "found nothing"
        findings.append({"sequence": "not checked", "priority": 85, "values": [],
                         "finding": _not_checked_text(_unj, _miss)})
    clean = not [f for f in findings if not f.get("informational")]
    # WHAT DID NOT RUN, SAID BESIDE "clean". A clean audit whose equation check
    # never ran was reported as "no findings -- self-consistent", the same words
    # a fully checked one gets.
    not_run = [f"{f['sequence']}: {f['finding']}" for f in findings
               if f.get("informational") and ("NOT CHECKED" in str(f.get("finding"))
                                               or "COULD NOT RUN" in str(f.get("finding")))]
    # THE LADDER (read above, before the completeness finding): the next unmet step of a coupled run, from the files.
    # It leads a clean reply and closes a dirty one, so the agent always knows
    # the one thing to do next.
    # NO SUMMARY OVER A DEFECT OF THE RESULT. Measured: a hand-in audit led with a
    # located finding on a side's field and closed with the ladder's "write the
    # summary"; the run wrote the summary. A defect of the delivered files holds that step too, and a failed check of
    # the result (_holds_summary): no reply says "write the summary" beside "A FAILED CHECK IS NOT A RESULT".
    _held = sorted((f for f in findings if _holds_summary(f)),
                   key=lambda f: (f["priority"] if isinstance(f.get("priority"), (int, float)) else 99,
                                  str(f.get("finding", ""))))
    # AND NO DELIVERABLE, RUN LOG OR NEXT LEVEL EITHER. Measured on recorded runs: the hand-in audit
    # named a field that does not satisfy its equation, fluxes that do not cancel, or a level with
    # no coupling history, and its ladder step asked for the deliverables or the run logs of that
    # level; the runs wrote them over the defect and handed in. A defect of the result itself leads
    # the reply, by name and side, whatever the ladder's step.
    _res = sorted((f for f in findings if _result_defect(f)), key=lambda f: (_rank(f), str(f.get("sequence", ""))))
    # COUPLED OR NOT IS DECLARED (declared_sides): a result whose declarations state no coupling is not told about
    # "the coupling of both sides", nor to couple its levels again (the third review's T2, 12 Nov 2026)
    try:
        _decl = declared_sides(work)
    except Exception:                                   # noqa: BLE001
        _decl = {"n": 0, "coupled": False}
    _cpl = bool(_decl.get("coupled"))
    _words = authoring(_decl.get("sides") or [], _cpl)          # whose a step and a fix are (the authoring rule)
    _ready = ""
    if _res:
        _head, _who = _defect_head(_res[0]), _defect_side(_res[0])
        _ready = f"NOT READY: {_head}" + (f", side {_who}." if _who else
                                           ", the coupling of both sides." if _cpl else ".")
        if _ladder:
            _ladder = dict(_ladder, held=True,
                           text=_not_yet_step(work, int(_ladder.get("step") or 0), _res[0], _head, _who, _words))
    elif _held and _ladder and _ladder.get("step") == 6:
        # the held finding by name (a failed check need not lead the reply, so the step names it; no audit number)
        _h, _hw = _defect_head(_held[0]), _defect_side(_held[0])
        _ladder = dict(_ladder, held=True, text=_words["held"](_h, _hw))
    # NO STEP READS AS COMPLETE OVER AN ABSENT MEMBER OF THE HAND-IN (one rule for any number of sides): the ladder that
    # reads the result done (step 6) is held by it, and where no ladder reads the result -- a one-code result its own
    # scripts solved: no participant, no exports -- its members are the next step. Measured: a one-code result with no
    # solution_level<k>_A.csv on disk read clean, "next_step": null, "step_open": false
    _gone_by = [(str(f.get("sequence")), list(f["absent"])) for f in findings if f.get("absent")]
    _gone = [a for _s, got in _gone_by for a in got]
    _absent_step = ""
    if _gone:
        _named_gone = ", ".join(_gone[:8]) + (f" (+{len(_gone) - 8} more)" if len(_gone) > 8 else "")
        _write = (f"THE HAND-IN IS NOT COMPLETE ON DISK: absent are {_named_gone}. What each is, and what is on disk in "
                  f"its place, is said by the finding(s) {', '.join(s for s, _g in _gone_by)}. CHECK: "
                  f"audit_results(work_dir) names no absent member.")
        if _ladder and int(_ladder.get("step") or 0) >= 6 and not _ladder.get("held"):
            _ladder = dict(_ladder, held=True, text="LADDER STEP 6 OF 6 -- NOT YET: " + _write)
        elif not _ladder:
            # over a defect of the result no deliverable is asked for: the defect is the next step, and stays open
            _absent_step = _ready or _write
    _order = ([dict(f, priority=_rank(f) - 100) for f in _res]
              + [f for f in findings if not any(f is r for r in _res)])
    # THE CATALOGUE'S LABEL, ONCE THE HAND-IN IS COMPLETE (development round 1, 15 Nov 2026: one judging route for one
    # side and for several). Where every check that judges a result ran on these files (no NOT CHECKED), the audit
    # reports the label the catalogue gives them -- core.catalogue_inputs.result and core.consistency.label, the same
    # checks and the same rule couple_levels applies -- with the review as the server's record holds it
    # (`review_on_record`, which audit_results looks up). Until then the audit labelled nothing, and no single-code run
    # of the round reached a label (none called couple_levels).
    _label: dict = {}
    _label_line = ""
    if not _unj and _cat_res.get("checks") is not None and len(_cat_res.get("levels") or []) >= 3:
        _why = [str(w) for w in (_cat_res.get("why_not") or [])]
        if review_on_record is None:
            _why = [w for w in _why if not w.startswith("no approving review")] + [
                "no review was looked up: this audit read the files only, and audit_results looks the review up in "
                "the server's record"]
        _ok = bool(_cat_res.get("verified")) and review_on_record is not None
        _lab = ("VERIFIED" + (f" {_cat_res['label_note']}" if _cat_res.get("label_note") else "")) if _ok else \
            "NOT VERIFIED"
        _label = {"label": _lab, "label_why": _why[:6],
                  **({"review": review_note} if review_note else {})}
        _label_line = (f"THE CATALOGUE'S CHECKS RAN ON EVERY LEVEL OF THESE FILES: {_lab}"
                       + (f" -- {'; '.join(_why[:3])}" if _why else "") + ". Verified means: every applicable check "
                       "passed on at least three levels, with a critic review on record; it bounds no error.")
    # BEFORE ANY LEVEL IS COUPLED, THE SIDE THAT IS NOT READY LEADS, NOT THE HAND-IN. Measured: replayed on
    # the files of 57 recorded runs that stopped before their first coupled level, 17 audits led with "YOUR
    # SUMMARY FILE IS MISSING OR EMPTY", their verdict too, and a parent that reads only the lead takes it as
    # "write the summary" and stops; 12 more led with a finding ranked below it (no coupling history yet, a
    # near-zero standalone dump) while a participant was missing or a side had not exported. The summary and
    # the level count are not due until a level is coupled: they leave the lead and the verdict, and the
    # ladder's step -- the participant still missing, or the side that has not exported with the stop its
    # files show -- takes their rank, ahead of every finding ranked below them. A finding ranked above still
    # leads (26 of the 57, unchanged).
    _not_due: list = []
    _ladder_leads = False
    # the ladder is done at step 6, unless a finding holds the step (the two branches above mark it `held`)
    _step_open = bool(_ladder) and (int(_ladder.get("step") or 0) < 6 or bool(_ladder.get("held")))
    if _ladder and _no_level_coupled(work, _decl):
        _not_due = [f for f in findings
                    if f.get("sequence") in _NOT_DUE_BEFORE_COUPLING and not f.get("informational")]
        for f in _not_due:
            f["due"] = ("not yet: no level is coupled; it is checked at hand-in" if _cpl else
                        "not yet: no level has run; it is checked at hand-in")
        _order = [f for f in _order if not any(f is n for n in _not_due)]
        _top = min((_rank(f) for f in _order if not f.get("informational")), default=None)
        _ladder_leads = _top is None or _top >= _PRE_COUPLING_LADDER_RANK
    if _ladder_leads:
        _rest = sorted((f for f in _order if not f.get("informational")),
                       key=lambda f: (_rank(f), str(f.get("sequence", ""))))
        _lead = "WHAT TO FIX NEXT: " + _ladder["text"] + (
            ("\n\nTHEN, in priority order: " + "; ".join(str(f.get("sequence", "")) for f in _rest[:8])
             + (f" (+{len(_rest) - 8} more)" if len(_rest) > 8 else "")
             + ". Full corrective text for each is in the findings list.") if _rest else "")
    else:
        # AN OPEN STEP LEADS, AND THE LABEL FOLLOWS IT (a probe of three coupled types, 21 Nov 2026): the label judges
        # the files that are on disk, and the ladder says which files are not there yet. Measured: one reply opened
        # "THE CATALOGUE'S CHECKS RAN ON EVERY LEVEL OF THESE FILES: VERIFIED" and went on "LADDER STEP 4 OF 6 --
        # LEVEL 1'S DELIVERABLES ARE NOT WRITTEN (... interface files for no side(s))"; the run wrote its summary on
        # the first sentence, and it and a second run of the type handed in without their interface files. The label
        # leads where the ladder is done (step 6, not held); before that the step leads and the label says what it is of
        if _label_line and _step_open:
            _clean = (_ladder["text"] + "\n" + _label_line + " The label judges the files its checks read; the step "
                      "above is still open, and the result is complete only when it is done.")
        else:
            _clean = ((_label_line + (" " + _ladder["text"] if _ladder else "")) if _label_line else
                      (_ladder["text"] if _ladder else None))
        _lead = what_to_fix_next(_order, clean_msg=_clean)
    if _ladder and _ladder["text"] not in _lead:
        _lead += "\n" + _ladder["text"]
    # A FAILED CHECK IS NOT A RESULT (development round 1, 15 Nov 2026): measured, four runs handed in over a check
    # that failed (the convergence of the delivered files, the momentum equation), calling it "pre-asymptotic" or
    # noting that "results may not be accurate"
    if any(_check_failed(f) for f in findings):
        # AND THE CHECKS THAT PASS DO NOT OUTWEIGH IT (B2, development round 2, 17 Nov 2026): each check is necessary
        # and none sufficient; measured, two runs handed in over a failed convergence check, citing a passing equation
        # check as proof that the solution was correct
        # AND HOW A RESULT THAT WAS NOT OBTAINED IS HANDED IN (development round 11, 3 Dec 2026): the sentence said "hand
        # in no result, and say which check failed and what it measured". Measured, nine runs had read it at their
        # hand-in: five handed the files in and said in the summary's prose that they were not verified, four wrote a
        # give-up in a form of their own. A summary is the hand-in, so the second half was followed and the first was
        # not. What an unobtained result looks like is the task's to say; openPASO names that it is the task's form.
        # AND WHERE EVERY CHECK THAT FAILS READS A DUMP THAT IS THE FIRST SUSPECT (development round 22), the rule says
        # which checks those are, what the files to be delivered passed, and the known mend, in place of "report the
        # result as not obtained" (_failed_through_suspect_dumps); the files stay no result until a check has judged them
        try:
            _through = _failed_through_suspect_dumps(findings, _conv_passed)
        except Exception:                               # noqa: BLE001
            _through = ""
        _lead += ("\nA FAILED CHECK IS NOT A RESULT: " + (_through or (
                  "find its cause and fix it; when you cannot find it, do not hand "
                  "these files in as a result, with or without a remark: report the result as not obtained, in the form "
                  "your task gives for that, and say which check failed and what it measured.")) + " "
                  "The checks that pass do not outweigh it: each check is necessary and none is sufficient, so a passing "
                  "check is no evidence against a failing one.")
    # THE DUMP AND THE HAND-IN DISAGREE (E2, development round 2, 17 Nov 2026): where the checks of the dump fail and the
    # delivered files' own convergence check passes, or the hand-in check finds the files departing from the dump, the
    # two disagree and one of them is not the field; the lead names both ends and what each was read from. Measured
    # until then: two right results were given up over checks that judged a wrong dump (a dump of other nodes, a dump at
    # a code's current coordinates), and one right file was handed in past checks that judged its wrong dump. SAID FROM
    # THE HAND-IN CHECK'S OWN VERDICT (B5, development round 3, 18 Nov 2026): the disagreement where it measured one,
    # the agreement where it passed beside a failing check of the same side, nothing where it did not measure.
    try:
        _both = _dump_and_hand_in_disagree(findings, _level_vectors, _conv, _cat_res.get("checks"))
    except Exception:                                   # noqa: BLE001
        _both = ""
    if _both:
        _lead += "\n" + _both
    if _ready:
        _lead = _ready + "\n" + _lead
    # THE AUDIT REPORTS THE ONE LABEL, NEVER ITS OWN. A result is labeled by one rule (core.consistency.label) over the
    # catalogue's checks (couple_levels); the audit reports that label on the files at hand once every check that
    # judges a result ran on them (_label above), and otherwise says what the files carry. Measured: a ladder read
    # VERIFIED, its handed-in interface files carried a trace in their flux column, and this audit named it: the files
    # handed in must carry the fields the label is about (the catalogue's hand-in check now judges each file of point
    # values against its side's own field).
    _verdict = {}
    _real = sorted((f for f in _order if not f.get("informational")),
                   key=lambda f: (_rank(f), str(f.get("sequence", ""))))
    if _ladder_leads:
        _verdict = {"verification": (
            "NOT YET -- " + _ladder["text"].split("\n")[0]
            + (" No level is coupled yet." if _cpl else " No level has run yet."))}
    elif _real and _real[0].get("sequence") == "not checked":
        _verdict = {"verification": "NOT CHECKED -- " + ", ".join(c for c, _w in _unj)
                                    + " did not run on these files; the inputs they need are under 'missing'."}
    elif not _real and _label_line and _step_open:
        # the same words as before a level is coupled: an open step of the ladder is the verdict, whatever the label
        # of the files on disk
        _verdict = {"verification": "NOT YET -- " + _ladder["text"].split("\n")[0]}
    elif _real:
        # the first finding's first sentences, or its first words said to be cut; it stands whole in the findings list
        _full = str(_real[0].get("finding", ""))
        _cut = _full.find(". ", 120)
        _t = _full[:_cut + 1] if 0 < _cut < 400 else _whole_or_cut(_full, 400)
        if 0 < _cut < 400 and len(_t) < len(_full.rstrip()):
            _t += " [its first sentences; whole in the findings list]"
        _verdict = {"verification": (
            f"FINDINGS ON THE FILES AS HANDED IN: {len(_real)} finding(s) on these files; the first, "
            f"{_real[0].get('sequence', '')}: {_t} A label a coupling or mesh study gave is about its computed "
            f"fields, and the files read now carry this.")}
    return {
        **({"status": _ready} if _ready else {}),
        **_verdict,
        "sequences_found": len(seqs),
        "next_step": (_ladder or {}).get("text") or _absent_step or None,
        # THE LADDER'S MARK: a step of the ladder is still open (a step below 6, or one a finding holds), whatever the
        # verdict's first words (the give-up notice reads it, workspace_advisor._checks_verdict)
        "step_open": _step_open or bool(_absent_step),
        # THE SINGLE NEXT FIX, FIRST. A weak agent reads the top of the reply,
        # so the highest-priority finding leads with its full corrective text;
        # a clean funnel leads with the next ladder step.
        "what_to_fix_next": _lead,
        "findings": findings,
        "clean": clean,
        "not_run": not_run,
        **({"not_checked": [f"{c}: {w}" for c, w in _unj], "missing": _miss} if _unj else {}),
        **_label,
        "note": ("This audit uses ONLY your own files — no reference "
                 "solution. 'clean' means every check that judges a result ran on your files and none found a "
                 "defect, not that the answer is correct; NOT CHECKED means a check did not run, and says why."),
    }


# ── the proof that is owed NOW, not at hand-in ─────────────────────────────
#
# MEASURED, and it is the largest recoverable loss in the record. Of 516
# graded coupled cells, 112 were malformed and 92 of those carry PROVEN
# execution evidence: the runs happened. 34 of them reached three coupled
# levels with both codes proven, the coupling proven and the interface
# satisfied, and scored nothing. The single commonest reason is one line --
# no captured run log carrying `NDOF = <n>` for some (level, side).
#
# The check for that already exists and already runs. It runs when the
# submission is written, and by then the median cell has TWO tool calls left;
# one in five has none. It names work costing five to fifteen actions. The
# same observation was made once before from file mtimes -- five of six runs
# wrote their summary at 93-99% of their file-activity span -- and two checks
# were moved early in response. These two were not, and they are the two that
# decide the malformed bucket.
#
# So this selects the subset that is ALREADY OWED for the levels the agent has
# actually coupled, to be delivered as each level finishes. What it must not
# do is ask for work that is not due yet: `contract_findings` at level 1
# reports ONLY 1 LEVEL(S) DELIVERED, which is true at hand-in and pure noise
# to an agent who is on level 1 of three (measured on two development runs).
# A gate that names an absent defect costs an action for nothing.

_DUE_PER_LEVEL = ("run-log contract", "coupling evidence", "discretisation size")


def deliverable_proof_due(work: Path, levels_done) -> list[dict]:
    """Findings already owed for the levels that have actually been coupled.

    Self-consistency only: every one of these reads the agent's own files and
    compares them against each other. Nothing here knows what any task asked
    for.
    """
    try:
        lv = {int(k) for k in (levels_done or [])}
    except (TypeError, ValueError):
        return []
    if not lv:
        return []
    out: list[dict] = []
    try:
        out += [f for f in contract_findings(work, only_levels=lv)
                if f.get("sequence") in _DUE_PER_LEVEL]
    except Exception:                                    # noqa: BLE001
        pass
    try:
        out += completeness_findings(work, only_levels=lv, skip_participant_dirs=True)
    except Exception:                                    # noqa: BLE001
        pass
    # A FILE THAT HOLDS NaN IS OWED AS MUCH AS A MISSING ONE: a reader of the result cannot read it.
    try:
        out += nonfinite_deliverable_findings(work, levels=lv)
    except Exception:                                    # noqa: BLE001
        pass
    # run_log_identity_findings IS DELIBERATELY NOT HERE, and it was in the
    # first draft. Measured against the recorded runs it spoke on more than a
    # quarter of the correct ones -- runs whose logs are 76 to 242 bytes of the
    # agent's own words and which an independent check accepted anyway. A
    # mid-run surface that interrupts that much work that goes on to be right is not
    # precise enough to be worth an action. It stays in the hand-in audit,
    # where it costs less and where it belongs.
    return out


# ── what your own files already say about the ANSWER, per level ────────────
#
# The deliverable proof above asks whether the run can be shown to have
# happened. This asks whether what it produced is worth handing in, and it is
# the family that decides a correct run against a completed but unphysical one.
#
# MEASURED on a live run. It coupled three levels with both codes
# proven, wrote every deliverable, and came out completed but unphysical at order
# 0.16. Its own files said so three times over -- the field peaks below 1e-8,
# the levels sit within 5% of each other so refinement changes nothing, and
# the reported interface residual of 3.50e-15 is contradicted by its own two
# interface files, which differ by 127% of their own scale. Every one of those
# findings existed. NEAR-ZERO FIELD and FLOOR appear ZERO times in its
# trajectory, because they live only inside audit(), and audit() ran when the
# submission was written -- with two tool calls left.
#
# Same bodies, asked per level while the ladder is still running, and scoped
# to levels that have actually been coupled.

_MAG = "magnitude_"


def field_quality_due(work: Path, levels_done, converged: bool | None = None,
                      coupling_tol: float | None = None) -> list[dict]:
    """Answer-quality findings already visible in the agent's own files.

    Self-consistency only: a field measured against itself across levels, and
    the two sides' interface files measured against each other. `converged`, where
    the caller knows it, is whether the last coupling converged: the files a stalled
    coupling leaves are not read as a held trace (see _imported_trace_not_held).
    """
    try:
        lv = {int(k) for k in (levels_done or [])}
    except (TypeError, ValueError):
        return []
    if not lv:
        return []
    out: list[dict] = []
    try:
        seqs = dict(_sequences_from_workdir(work))
        csvs = _sequences_from_level_csvs(work)
        if "__ambiguous__" not in csvs:
            seqs.update(csvs)
    except Exception:                                    # noqa: BLE001
        seqs = {}
    for label, seq in seqs.items():
        # SOLUTION FIELDS ONLY. An interface TRACE may legitimately be zero --
        # a Dirichlet seam held at zero, a flux that genuinely vanishes -- and
        # two cells that went on to grade CORRECT carry exactly that (an
        # interface u of 0 and an interface q of 1.9e-16). A solution field
        # that peaks below 1e-8 is a solve that produced nothing, and that is
        # never right.
        if not label.startswith(_MAG + "solution") or not seq:
            continue
        if seq[0] == 0.0:
            out.append({"sequence": label, "values": seq, "finding": (
                "NEAR-ZERO FIELD: this field is exactly 0 at every point. This measures "
                "the field, not why it is small: a load that never entered the "
                "assembled system, boundary values that are all zero, and a "
                "truly small answer all give it. Check the assembled load "
                "vector and the boundary values now: a level that solves "
                "nothing costs the whole ladder built on top of it.")})
    # CONVERGENCE IS THE CATALOGUE'S CHECK, here as in the hand-in audit (convergence_findings): from three
    # levels on, a field that does not converge monotonically at its element's order is named; with fewer
    # there is no rate to judge. (The 5 % FLOOR and the 1.5x "going backwards" rules were two more definitions.)
    try:
        _vec: dict = {}
        _sequences_from_level_csvs(work, vectors=_vec)
        out += [f for f in convergence_findings(work, _vec) if not f.get("informational")]
    except Exception:                                    # noqa: BLE001
        pass
    # THE REPORTED-RESIDUAL-VS-FILES CHECK IS DELIBERATELY NOT HERE. It fires
    # on a run that went on to be correct (one case: the two interface
    # files disagree at level 3 and the result was right anyway), so it is not
    # precise enough to interrupt a run with. It stays in the hand-in audit.
    try:
        out += [f for f in (interface_continuity_findings(work) or [])
                if any(f" level {k}" in str(f.get("sequence", "")) for k in lv)]
    except Exception:                                    # noqa: BLE001
        pass
    try:
        out += nonfinite_field_findings(work, levels=lv)
    except Exception:                                    # noqa: BLE001
        pass
    try:
        out += nonfinite_interface_findings(work, levels=lv)
    except Exception:                                    # noqa: BLE001
        pass
    # THE COMPUTED FIELDS ARE JUDGED BY THE CATALOGUE, here as in the hand-in audit (catalogue_findings): the
    # transmission conditions on the two own fields and each side's reported interface data (the interface
    # check), and the boundary data (the boundary check). The own-field flux balance, the exports-against-the-field
    # and the free-interface-end rules were three more definitions of those properties.
    try:
        out += [f for f in catalogue_findings(work) if not f.get("informational")]
    except Exception:                                    # noqa: BLE001
        pass
    out += _interface_transmitted_nothing(work, lv)
    out += _imported_trace_not_held(work, converged=converged, coupling_tol=coupling_tol)
    out += _side_exported_nothing(work)
    return out


def _side_exported_nothing(work: Path) -> list[dict]:
    """One side's exports carry no field and no flux: all values exactly zero.

    THE UPSTREAM SUPPLY OF THE DEAD EXCHANGE. `_interface_transmitted_nothing`
    catches the pair once BOTH sides are silent and the per-level interface
    files exist; by then the iteration has already converged on nothing and the
    ladder is built on it. This reads one side's own exports.json, which exists
    the moment a participant runs once -- before any coupling, before any
    deliverable -- and says so while the run is still one side long.

    THE SERVED SELF-CHECK CANNOT SEE THIS. Its zero guard
    (coupling_knowledge.py, EXPORT SELF-CHECK) fires only for a Neumann side
    whose recovered flux is ~0 against a NONZERO imported flux. A side handed
    zeros -- the first coupling iteration, or a partner that is itself silent --
    skips that branch entirely and exports nothing without a word. Measured in
    single-side trials with the contract in hand and nothing to orchestrate:
    2 of 7 successful-looking exports were identically zero.

    Measured over the recorded runs: every run it flags had stopped short of a
    gradeable number, and it fires on none that produced one, correct or not.
    It fires on nothing that ever produced a gradeable number.

    Judged only where the side exported something at all: an absent or empty
    exports.json is a different defect with its own finding, and a side that
    exports values but no fluxes (or the reverse) is judged on what it wrote.
    """
    out: list[dict] = []
    try:
        import numpy as _np
    except Exception:                                    # noqa: BLE001
        return out
    for ep in sorted(work.rglob("exports.json")):
        try:
            e = json.loads(ep.read_text() or "{}")
        except (OSError, ValueError):
            continue
        if not isinstance(e, dict):
            continue
        v = _np.asarray(e.get("values") or [], float).ravel()
        q = _np.asarray(e.get("normal_fluxes") or [], float).ravel()
        if v.size == 0 and q.size == 0:
            continue                      # exported nothing at all: not this
        vmax = float(abs(v).max()) if v.size else 0.0
        qmax = float(abs(q).max()) if q.size else 0.0
        if vmax != 0.0 or qmax != 0.0:
            continue
        side = ep.parent.name or str(ep.parent)
        out.append({"sequence": f"side exported nothing {side}",
                    "values": [vmax, qmax], "finding": (
            f"{side} EXPORTED A FIELD AND A FLUX THAT ARE IDENTICALLY ZERO "
            f"({ep}). Every value and every flux is exactly 0.0, so this side "
            f"handed its partner nothing. On a driven problem that is the "
            f"answer a solve returns when the load never entered the assembled "
            f"system -- not a small number, the no-load answer. The export "
            f"self-check in the served contract cannot see it: its zero guard "
            f"only fires against a NONZERO imported flux, and a side handed "
            f"zeros skips that branch. Two sides in this state agree perfectly, "
            f"so the iteration converges at once and every number the run "
            f"reports about its own files reads as success. Check that "
            f"your source term and your boundary data actually reach the "
            f"assembled system before coupling on this.")})
        break                              # one side is the message
    return out


def _script_role(q: Path) -> str | None:
    """The role one participant script states: its SIDE line, else a contract's first
    lines "(NEUMANN side)" / "(DIRICHLET side)". None when it states neither."""
    try:
        txt = q.read_text(errors="ignore")
    except OSError:
        return None
    m = re.findall(r"^SIDE\s*=\s*[\"'](dirichlet|neumann)[\"']", txt, re.M)
    if m:
        return m[-1]
    # A CONTRACT THAT IS ONE ROLE BY CONSTRUCTION says so in its first line
    # and carries no SIDE: the served Kratos Neumann contract was read as
    # role-unknown and told it imposes a trace (measured; one run spent six
    # minutes replacing a working side).
    hm = re.search(r"\((NEUMANN|DIRICHLET) side\)", txt[:400], re.I)
    return hm.group(1).lower() if hm else None


def _stated_role(side_dir: Path, at: float | None = None) -> str | None:
    """'dirichlet' / 'neumann' where a side states its role: its config.json
    ("side" or "role", which the served contracts let override the constant),
    else its participant's SIDE line. None when it states neither.

    AS OF A FILE TIME, where `at` is given: only a config.json and a script written by
    then speak -- the script is the newest participant*.py not newer than `at`, a copy
    moved aside as .replaced- included. Measured: a side whose script was rewritten
    (SIDE = "dirichlet") after the exports it was judged on -- which its earlier
    "neumann" script, still on disk as a .replaced- copy, had written -- was told it
    exported a different trace from the one it imposes. Where every script on disk is
    newer than `at` and no config.json of that time states a role, "rewritten" comes
    back: the version that wrote those files is not on disk."""
    import json as _json

    def _cfg_role():
        try:
            cfg = _json.loads((side_dir / "config.json").read_text() or "{}")
        except Exception:                                # noqa: BLE001
            return None
        for key in ("side", "role"):
            v = str(cfg.get(key) or "").strip().lower() if isinstance(cfg, dict) else ""
            if v in ("dirichlet", "neumann"):
                return v
        return None
    scripts = sorted(side_dir.glob("participant*.py"))   # backups included: the role as of the exports
    if at is None:
        role = _cfg_role()
        if role:
            return role
        for q in scripts:
            if ".replaced-" in q.name:
                continue
            role = _script_role(q)
            if role:
                return role
        return None
    try:
        cfg_then = (side_dir / "config.json").is_file() and (side_dir / "config.json").stat().st_mtime <= at
        then = [q for q in scripts if q.stat().st_mtime <= at]
    except OSError:
        return None
    role = _cfg_role() if cfg_then else None
    if role:
        return role
    if then:
        return _script_role(max(then, key=lambda q: q.stat().st_mtime))
    return "rewritten" if scripts or _cfg_role() else None


def _field_gap_at(sd: Path, coords, values, scale: float, detail: bool = False):
    """The largest gap between a side's newest field dump and `values` at `coords`,
    relative to `scale`, over the points the dump holds (its nodes at the coordinate identity); None when it holds
    none of them. (Until 7 Nov 2026 None unless it held max(3, half) of them, numbers of the audit's own: a held trace
    equals its import at every node that holds it, one node as many.)

    A TIME HISTORY IS COMPARED AT THE DUMP'S OWN TIME. `values` with more columns per point
    than the dump has value columns cannot be components of the dumped field: it is one
    column per time step (the transient contracts' (n_points, n_steps) exchange), and the
    dump is one instant of it. Measured: the first column against an end-of-window dump
    read a 99.7 % gap where the last column matched to 1e-12. Every column is compared
    and the best-matching one decides; with `detail` the result is (gap, {"columns": m,
    "last": the last column's gap}) -- m is 1 where the columns are not a time axis."""
    try:
        import numpy as _np
        dumps = sorted(sd.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime)
        if not dumps:
            return None
        h, r = _read_named_csv(dumps[-1])
        if not ("x" in h and "y" in h) or len(h) < 3 or len(r) < 3:
            return None
        F = _np.asarray(r, float)
        vcols = [i for i, c in enumerate(h) if c not in ("x", "y", "z")]
        vcol = vcols[0]
        C = _np.asarray(coords, float)
        if C.ndim != 2 or C.shape[1] < 2:
            return None
        # EVERY COORDINATE THE TWO SHARE: x and y, and z where the dump carries it and the points have a third
        # column (a 3-D side's point is not its column of points along z)
        axes = ["x", "y"] + (["z"] if "z" in h and C.shape[1] >= 3 else [])
        xy = F[:, [h.index(a) for a in axes]]
        V = _np.asarray(values, float).reshape(len(C), -1)
        cols = list(range(V.shape[1])) if V.shape[1] > len(vcols) else [0]
        from core.catalogue_inputs import _digits as _dg
        tol = _ctol(_dg(Path(dumps[-1])), float(_np.ptp(xy, axis=0).max()) or 1.0, xy)   # the dump's identity
        hits = [(i, _np.where(_np.abs(xy - c).max(axis=1) <= tol)[0]) for i, c in enumerate(C[:, :len(axes)])]
        hits = [(i, hit) for i, hit in hits if hit.size]
        if not hits:
            return None
        per_col = [max(float(_np.abs(F[hit, vcol] - V[i, j]).min()) for i, hit in hits) / scale
                   for j in cols]
        best = min(per_col)
        return (best, {"columns": len(cols), "last": per_col[-1]}) if detail else best
    except Exception:                                    # noqa: BLE001
        return None


def _imported_trace_not_held(work: Path, converged: bool | None = None,
                              coupling_tol: float | None = None) -> list[dict]:
    """A side's exported interface values differ from the ones it imported.

    THE SAME DEFECT AS THE NGSOLVE-SPECIFIC WRITE GATE, SEEN FROM THE DATA AND
    THEREFORE TRUE OF EVERY BACKEND. On a Dirichlet-Neumann pair the side that
    imports a trace imposes it, so its own exported trace must come back
    unchanged. Where it does not, the solve overwrote what was handed to it and
    the two subdomains are answering different problems -- while the iteration
    still converges, because each side is self-consistent.

    FOUND BY ASKING WHAT SEPARATES A CORRECT RUN FROM A PHYSICALLY WRONG ONE.
    Same problem, same two codes, same recovery method, the same 44 interface
    points in the same order, three coupled levels each. The correct run's side B
    exports exactly what it imported (0.00%); the wrong run's differs by 127%. Five other
    hypotheses were ruled out first -- point correspondence, corner handling,
    the constrained dof set, the values array indexing, and whether
    skfem's solve(*condense(...)) restores constrained values (it does).

    Measured over the recorded runs: **no judgeable side of a correct run is
    flagged**, against many sides in failing ones.

    Judgeable only where a side imports and exports the same kind of values,
    which is what makes it the trace-holding side; anything else returns
    nothing rather than a guess.

    THE ROWS ARE PAIRED BY WHERE THEY ARE, AND ONLY FILES THAT BELONG TOGETHER ARE
    COMPARED. Sorted along one axis, a bent interface listed in two different row
    orders paired different points: two sides that exported their imports to
    round-off led two levels with "100 %" and "73 %" (measured). And an export
    older than the imports beside it was not made from them: a stalled level
    leaves the driver's next imports next to the last export. So the rows are
    paired by position (quality_checks.pair_interface_points), the export must
    have been written after the imports, and a caller that knows the last
    coupling did not converge (`converged=False`) gets nothing from this.
    """
    import json as _json
    out: list[dict] = []
    if converged is False:
        return out
    try:
        import numpy as _np
        _pair = _qc().pair_interface_points
    except Exception:                                    # noqa: BLE001
        return out
    for sd in sorted(work.glob("side_*")):
        try:
            ip, ep = sd / "imports.json", sd / "exports.json"
            if not (ip.is_file() and ep.is_file()):
                continue
            if ep.stat().st_mtime < ip.stat().st_mtime:
                continue                                 # this export was not made from these imports
            # A NEUMANN SIDE IMPOSES NO TRACE. On a vector pair it imports and
            # exports values of the same shape, and this check told one it
            # "EXPORTS A DIFFERENT TRACE FROM THE ONE IT IMPORTED" while the defect
            # sat in its partner (measured). The role is read where the side
            # states it; an unstated role keeps the check, worded conditionally.
            role = _stated_role(sd, at=ep.stat().st_mtime)
            if role == "rewritten":
                # THE PARTNER OF THAT TIME SAYS IT: in a Dirichlet-Neumann pair the side
                # whose partner was the Neumann side is the Dirichlet side.
                _mates = [o for o in sorted(work.glob("side_*")) if o != sd and (o / "exports.json").is_file()]
                if len(_mates) == 1:
                    _pr = _stated_role(_mates[0], at=(_mates[0] / "exports.json").stat().st_mtime)
                    role = {"neumann": "dirichlet", "dirichlet": "neumann"}.get(_pr, role)
            if role == "neumann":
                continue
            if role == "rewritten":
                out.append({"sequence": f"imported trace {sd.name}", "values": [], "informational": True,
                            "finding": (
                    f"THE IMPORTED-TRACE CHECK DID NOT RUN (NOT CHECKED) on {sd.name}: every "
                    f"participant script in it was written after its exports.json, and neither a "
                    f"config.json of that time nor its partner's files of that time state a role, so "
                    f"which role wrote those exports is not on disk. "
                    f"Nothing is judged; the next coupling run writes exports this check can read.")})
                continue
            imp = _json.loads(ip.read_text() or "{}")
            exp = _json.loads(ep.read_text() or "{}")
            src = next(iter(imp.values()), {}) if imp else {}
            iv = _np.array(src.get("values") or [], float)
            ev = _np.array(exp.get("values") or [], float)
            ic = _np.array(src.get("coordinates") or [], float)
            ec = _np.array(exp.get("coordinates") or [], float)
            if iv.size == 0 or ev.size == 0 or ic.ndim != 2 or ec.ndim != 2:
                continue
            if iv.size % len(ic) or ev.size % len(ec) or iv.size // len(ic) != ev.size // len(ec):
                continue                                 # not the trace-holding side
            iv, ev = iv.reshape(len(ic), -1), ev.reshape(len(ec), -1)
            scale = float(abs(iv).max())
            # BOTH TRACES ZERO IN FLOATING POINT, relative to the side's own field (the largest value of its newest
            # field dump: the relative zero floor of the quantity the trace is the trace of); without a dump only an
            # exact zero is zero. "Transmitted nothing" owns that case.
            _own_scale = 0.0
            try:
                _fd = sorted(sd.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime)
                if _fd:
                    _hf, _rf = _read_named_csv(_fd[-1])
                    _vc = [i for i, c in enumerate(_hf) if c not in ("x", "y", "z")]
                    if _vc and _rf:
                        _own_scale = float(_np.abs(_np.asarray(_rf, float)[:, _vc]).max())
            except (OSError, StopIteration, ValueError):
                _own_scale = 0.0
            if scale == 0.0 or max(scale, float(abs(ev).max())) <= _RF0 * _own_scale:
                continue                    # both at round-off: "transmitted nothing" owns it
            pr = _pair(ic, ec)
            if pr is None or len(pr["ia"]) < 2 or (pr["only_a"] and pr["only_b"]):
                continue                                 # not the same points: no pointwise reading
            # THE TWO TRACES OF A CONVERGED EXCHANGE AGREE TO THE COUPLING TOLERANCE IN THE STOP TEST'S NORM (the
            # gap of the imposed and the returned trace is the stop test's numerator, core.consistency.
            # iteration_allowance); a difference above it is a trace not held. The tolerance the run states: the
            # couple call's own tol (the declared one, which it read), else config.json "coupling_tol" by the one
            # reader; none stated, or sides that state different values: not judged.
            _tol_c, _tol_cwhy = (coupling_tol, "") if coupling_tol is not None else _coupling_tol_of(work)
            if _tol_c is None:
                out.append({"sequence": f"imported trace {sd.name}", "values": [], "informational": True,
                            "finding": (f"THE IMPORTED-TRACE CHECK DID NOT RUN (NOT CHECKED) on {sd.name}: "
                                        + (f"{_tol_cwhy}" if _tol_cwhy else
                                           "no config.json states the coupling tolerance (\"coupling_tol\")")
                                        + ", and the imposed and the returned trace are judged against it (the gap "
                                        "of the two is the stop test's numerator).")})
                continue
            from tools.interface_stats import norm as _nrm
            # THE NORM: the exact L2 norm on the cells the export declares, over those whose every node it imported
            # (an exported node the imports do not hold has no imported value)
            try:
                from core.coupling_driver import declared_export_cells
                from core.field_transfer import InterfaceData as _ID
                from tools.interface_stats import mass_matrix as _mm
                _cl, _dg0, _dm = declared_export_cells(_ID(
                    coordinates=ec, values=ev, field_name=str(exp.get("field_name") or ""), cells=exp.get("cells"),
                    degree=exp.get("degree"), cell_dim=exp.get("cell_dim")))
                if _dg0 == 0:
                    raise ValueError("its export holds one value per cell (degree 0), not values at the points it "
                                     "imported")
                _held = _np.zeros(len(ec), bool)
                _held[pr["ib"]] = True
                _cov = [c for c in _cl if all(_held[int(i)] for i in c)]
                if not _cov:
                    raise ValueError("none of those cells has every node among the points it imported")
                _Me = _mm(ec, _cov, _dg0, dim=_dm)
            except ValueError as _exc:
                out.append({"sequence": f"imported trace {sd.name}", "values": [], "informational": True,
                            "finding": (f"THE IMPORTED-TRACE CHECK DID NOT RUN (NOT CHECKED) on {sd.name}: the "
                                        f"norm of its exported trace is the exact L2 norm on the cells its export "
                                        f"declares, and {_exc}.")})
                continue
            ivx = _np.array(ev, dtype=float, copy=True)          # the imported trace at the exported nodes it holds
            ivx[pr["ib"]] = iv[pr["ia"]]
            _den = max(_nrm(ivx, mass=_Me), _nrm(ev, mass=_Me))
            if not _den > _RF0 * _own_scale * math.sqrt(float(_Me.sum())):
                # UNDEFINED, NOT ZERO: the two traces are zero in floating point on the cells read (relative to the
                # side's own field over their measure), so their relative difference has no denominator
                out.append({"sequence": f"imported trace {sd.name}", "values": [], "informational": True,
                            "finding": (f"THE IMPORTED-TRACE CHECK DID NOT RUN (NOT CHECKED) on {sd.name}: the "
                                        f"imposed and the returned trace are zero in floating point on the cells it "
                                        f"was read on, so their relative difference is undefined.")})
                continue
            rel = float(_nrm(ivx - ev, mass=_Me) / _den)
            if rel <= float(_tol_c):
                # AN EXPORT THAT EQUALS THE IMPORTS IS NOT YET A HELD TRACE. Measured: a
                # side told this finding copied its imports into its exports, the finding
                # went quiet, and its field still held the outer value along the whole
                # interface. Where the side's newest field dump holds the interface points,
                # the field is read there too.
                _got = _field_gap_at(sd, ic, iv, scale, detail=True)
                _gap, _info = _got if _got is not None else (None, {})
                from core.catalogue_inputs import _digits as _dg
                from tools.interface_stats import coord_rel as _cr
                _dumps = sorted(sd.glob("field_level*.csv"), key=lambda q: q.stat().st_mtime)
                # above what the dump's printed digits can carry (relative to the imported scale)
                if _gap is not None and _dumps and _gap > _cr(_dg(_dumps[-1])):
                    _what = (
                        f"its exports match its imports, a time history of {_info['columns']} columns "
                        f"per point, and its newest field dump holds none of its {_info['columns']} "
                        f"columns at the same interface points: the last column (the end of the "
                        f"window) differs by {_info['last']:.0%} of the imported scale, the closest "
                        f"by {_gap:.0%}. Either that dump is not this side's solved field at a step "
                        f"of this window, or the trace never reaches the field. "
                        if _info.get("columns", 1) > 1 else
                        f"its exports match its imports, while its newest field dump differs from "
                        f"the imported trace by {_gap:.0%} of the imported scale at the same "
                        f"interface points. ")
                    out.append({"sequence": f"imported trace {sd.name}", "values": [_gap],
                                "finding": (
                        f"{sd.name} EXPORTS THE TRACE IT IMPORTED, BUT ITS FIELD DOES NOT HOLD IT: "
                        + _what +
                        f"An export copied from the imports passes the exchange "
                        f"and leaves the field unchanged. The trace has to reach the interface "
                        f"nodes' own degrees of freedom, stay held there through the solve, and "
                        f"be read back from the solved field.")})
                continue
            out.append({"sequence": f"imported trace {sd.name}", "values": [rel],
                        "finding": (
                f"{sd.name} EXPORTS A DIFFERENT TRACE FROM THE ONE IT IMPORTED: "
                f"the two differ by {rel:.0%} of the imported scale at the same "
                f"interface points. "
                + ("This side is given the partner's trace and imposes it, so its field "
                   "must hold that trace at the interface, and what it exports back, "
                   "read from that field, must be that trace unchanged"
                   if role == "dirichlet" else
                   "If this side is the one that imposes the partner's trace (the "
                   "Dirichlet side; none is stated in its config.json or its "
                   "participant's SIDE), its field must hold that trace at the "
                   "interface, and what it exports back, read from that field, must "
                   "be that trace unchanged")
                + f". Copying the imports into the export silences this "
                f"finding and changes nothing in the field. The iteration converges anyway -- each side "
                f"solves the problem it holds -- and the two subdomains end up answering "
                f"different problems. The trace has to reach the interface "
                f"nodes' own degrees of freedom, stay held there through the "
                f"solve, and be read back from them: a trace written into other "
                f"dofs and held there makes this finding go quiet while the "
                f"interface itself stays free (measured). Measured: no run whose fields solve the stated problem exported a trace that differs from the one it was given.")})
        except Exception:                                # noqa: BLE001
            continue
    return out


def _interface_transmitted_nothing(work: Path, lv) -> list[dict]:
    """The same exchanged column identically zero on BOTH sides.

    NEITHER SIDE'S OWN SELF-CHECK CAN SEE THIS. Each participant guards
    "my recovered flux is ~0 against a NONZERO imported one" -- so when the
    exchange is zero in both directions, both guards are satisfied and both
    stay silent. The iteration then converges immediately, because a pair that
    exchanges nothing cannot disagree, and each side returns the answer it
    would have returned uncoupled.

    MEASURED on a live run: it coupled three levels with both codes
    proven and its two sides agreeing on displacement to the digit, while the
    traction columns read 9.5e-18 and 0.0. It came out completed but unphysical.
    Across the record the rule hits fourteen runs and none of them is correct. A seam
    legitimately at zero does not trip it: the test needs the SAME column dead
    on BOTH sides while the interface carries a nonzero scale elsewhere.
    """
    out: list[dict] = []
    try:
        import csv as _csv
        for fa in sorted(work.rglob("interface_level*_A.csv")):
            k = _level_of(fa)
            if k is None or k not in lv:
                continue
            fb = Path(str(fa).replace("_A.csv", "_B.csv"))
            if not fb.is_file():
                continue
            def _read(q):
                with q.open() as fh:
                    rd = _csv.reader(fh)
                    hdr = next(rd, None)
                    rows = []
                    for r in rd:
                        try:
                            rows.append([float(x) for x in r])
                        except ValueError:
                            pass
                return hdr, rows
            ha, A = _read(fa)
            hb, B = _read(fb)
            if not A or not B or len(A[0]) != len(B[0]):
                continue
            ncol = len(A[0])
            # THE DATA COLUMNS ONLY: every column but the coordinates (x, y, z by header; without a header the first
            # column, as before), so a coordinate is never read as an exchanged quantity nor as its scale
            _coord = {i for i, n in enumerate(ha or []) if str(n).strip().lower() in ("x", "y", "z")} or {0}
            data = [c for c in range(ncol) if c not in _coord]
            scale = max([abs(r[c]) for r in A for c in data]
                        + [abs(r[c]) for r in B for c in data] + [0.0])
            if scale <= 0.0:
                continue
            for c in data:
                za = max(abs(r[c]) for r in A)
                zb = max(abs(r[c]) for r in B)
                if za <= _RF0 * scale and zb <= _RF0 * scale:
                    name = (ha[c] if ha and c < len(ha) else f"column {c}")
                    out.append({"sequence": f"interface transmitted nothing level {k}",
                                "values": [za, zb], "finding": (
                        f"YOUR TWO SIDES EXCHANGED NOTHING at level {k}: the "
                        f"`{name}` column is identically zero in BOTH "
                        f"{fa.name} and {fb.name} ({za:.2e} and {zb:.2e}) while "
                        f"the interface carries values of order {scale:.2e} "
                        f"elsewhere. Neither participant's export self-check can "
                        f"see this -- each only fires when its OWN recovery is ~0 "
                        f"against a NONZERO partner, and here both are zero, so "
                        f"both stay quiet. The iteration then converges at once, "
                        f"because two sides exchanging nothing cannot disagree, "
                        f"and each returns the answer it would have returned with "
                        f"no partner at all. Find where that quantity is recovered "
                        f"and why it comes out zero before running another level.")})
                    break
    except Exception:                                    # noqa: BLE001
        return out
    return out
