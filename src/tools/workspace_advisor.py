"""Workspace advisor: openPASO's checks on what an agent leaves behind.

EVERY CHECK IN THIS MODULE IS PRODUCT CODE, NOT EVALUATION CODE. The external
harness that drives recorded runs (langgraph_eval/agent.py) fires these at
its hook points -- a file written, a shell command's output, a result set
delivered -- but defines none of them:
the boundary, set explicitly on 2026-09-03, is that the harness carries no
domain or contract knowledge of its own, because any capability that lives
only in the runner is not openPASO's and cannot be claimed, shipped, or exercised
by a fresh draw. Sibling of tools/result_audit.py, which owns the numeric
self-consistency audit; this module owns the earlier, cheaper moments -- the
script as written, the artefact as it lands, the error as it is read.

Each check states the measured failure it exists for in its own docstring, is
calibrated against the real run that motivated it AND against a reference
result set verified correct against an independent reference, and returns ""
when it has nothing to say.
"""
from __future__ import annotations

import ast
import re as _re_mod
from pathlib import Path

# Deliverable discovery is shared with the audit and knows no task's naming
# scheme: level-indexed files are read from the agent's own names and
# classified by content (field / interface / history / run log).
from tools.result_audit import (          # noqa: E402
    _LEVEL_FILE as _A_LEVEL_FILE, _csv_role, _field_files,
    _history_files, _interface_files, _level_of, _side_of)

def _flat(v):
    """Every scalar in a nested list, however the participant shaped it."""
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from _flat(x)
    elif isinstance(v, (int, float)):
        yield v

# ONCE PER STATE. Measured on a coupled round: a run that had written a could-not-finish
# report read this advisory, and re-wrote RESULT.txt twenty-seven times in a row --
# the same text back each time, the same 1.6k characters served each time --
# until it stopped with eighteen minutes unused. The information is in the
# first serving; the identical repeat is a nag that a weak model answers by
# rewriting the same file. The same text for the same work directory is served
# once; when the disk changes (a file appears, a history grows) the text
# changes and is served again.
_GIVE_UP_SERVED: dict = {}
# The files already told that they carry no export self-check (see _participant_write_check).
_SELFCHECK_NOTE_SERVED: set = set()


def _work_on_disk_contradicting_a_give_up(work: Path) -> str:
    text = _work_on_disk_contradicting_a_give_up_once(work)
    key = str(Path(work).resolve())
    if text and _GIVE_UP_SERVED.get(key) == text:
        return ""
    if text:
        _GIVE_UP_SERVED[key] = text
    return text


def _checks_verdict(work: Path) -> tuple:
    """(sentence, push): the verdict of the checks on the files on disk, read from the audit the harness prints below
    this notice (result_audit.audit, the same checks on the same folder) BY THE AUDIT'S OWN PREDICATES AND IN ITS OWN
    WORDS, so that the two cannot say different things of one folder: a check fails (_check_failed, the audit's 'A
    FAILED CHECK IS NOT A RESULT'); a defect of the files holds the summary (_holds_summary, the audit's 'No summary
    is written over a defect of the result'); NOT YET, where the ladder's mark says a step is still open (the audit's
    "step_open"), in the audit's verdict line where it opens so, else its step's own line; NOT CHECKED (a check that
    judges a result did not run on them); or every check
    that ran passed. push is True only in the last case, and where the audit could not be read (no verdict to state,
    the notice as it was). The label is the audit's to state, with the review it looks up: this notice looks up none
    and states none (the math referee, 21 Nov 2026: it read every NOT YET as 'no level is coupled or run', pushed a
    result set over a defect the audit held, and printed its own label beside the audit's)."""
    try:
        from tools.result_audit import _check_failed, _holds_summary, audit   # noqa: PLC0415
        r = audit(str(work))
    except Exception:                                       # noqa: BLE001
        return "", True
    head = "THE CHECKS ON THESE FILES (the audit below): "
    found = [f for f in r.get("findings") or []]
    failed = list(dict.fromkeys(str(f.get("sequence", "")) for f in found if _check_failed(f)))
    if failed:
        return (head + "A CHECK FAILS -- " + ", ".join(failed[:4])
                + (f" and {len(failed) - 4} more" if len(failed) > 4 else "") + ".", False)
    held = list(dict.fromkeys(str(f.get("sequence", "")) for f in found if _holds_summary(f)))
    if held:
        return (head + "A DEFECT OF THE FILES HOLDS THE RESULT -- " + ", ".join(held[:4])
                + (f" and {len(held) - 4} more" if len(held) > 4 else "") + ".", False)
    # AN OPEN STEP, BY THE LADDER'S MARK (the audit's "step_open"), not by the verdict's first words: with a step open
    # beside a finding that holds no summary the verdict opens "FINDINGS ON THE FILES AS HANDED IN", and the notice
    # said "every check that judges a result ran and none failed" and pushed (the math referee's case 5, measured on
    # ce692609: step 4 open beside a minor finding)
    said = str(r.get("verification", ""))
    if r.get("step_open"):
        return head + (said if said.startswith("NOT YET") else
                       "NOT YET -- " + str(r.get("next_step") or "").split("\n")[0]).rstrip(". ") + ".", False
    unrun = [str(c).split(":")[0] for c in r.get("not_checked") or []]
    if unrun:
        return (head + "NOT CHECKED -- " + ", ".join(dict.fromkeys(unrun))
                + " did not run on them, so nothing yet says whether they are a result.", False)
    return head + "every check that judges a result ran and none failed.", True


def _one_code_and_what_its_run_leaves(work: Path) -> tuple:
    """(True, the file a side's run alone leaves) where the result's declarations name one side and no interface, the
    n = 1 case (result_audit.declared_sides, the count the ladder uses; the file is result_audit.authoring's "leaves",
    which its brief's check names); (False, "") for a coupled result, for one whose declarations name no side, and
    where they cannot be read."""
    try:
        from tools.result_audit import authoring, declared_sides               # noqa: PLC0415
        decl = declared_sides(work)
        if int(decl.get("n") or 0) == 1 and not decl.get("coupled"):
            return True, str(authoring(decl.get("sides") or [], False)["leaves"])
    except Exception:                                    # noqa: BLE001
        pass
    return False, ""


def _work_on_disk_contradicting_a_give_up_once(work: Path) -> str:
    """A give-up written on top of a finished run — reported structurally.

    Measured twice. Ten coupled runs drove a coupling to convergence, hit a
    flux-balance finding, and filed a could-not-finish report with a median 69%
    of their budget unspent. The tool's reply was then rewritten to say NOT
    VERIFIED and NOT A RESULT are different verdicts and to write the
    deliverables first — and in the very next probe three of six runs did it
    again anyway, one of them stating in its own words that the coupling
    converged in ~7 iterations before giving up on the balance check.

    Wording the imperative better does not work; the same lesson as the audit
    tool that was called by 1 of 51 runs when merely offered. So this reads the
    agent's OWN files at the moment it writes a give-up and says what is
    already there. It supplies no knowledge, no method and no numbers — it only
    refuses to let a finished run be filed as an unfinished one silently.
    """
    import csv as _csv
    sol = _field_files(work)
    iface = _interface_files(work)
    resid = _history_files(work)
    # A PARTICIPANT'S OWN EXPORT COUNTS AS WORK. One run of a later batch of
    # recorded runs wrote no CSV at all and still had exports.json for both
    # halves of level 1 — a solve that ran and an interface exchange that
    # completed, filed as could-not-finish. Looking only for the task's
    # deliverables misses exactly the run that did the work and never wrote it
    # down.
    # Non-empty AND not the iteration-1 fallback: a participant that wrote
    # only placeholder zeros has not solved anything, and calling that "work
    # on disk" would be the same crying-wolf that teaches agents to ignore a
    # gate. Checked on that batch's four give-ups: all four carry real numbers
    # (|q| up to 0.98), so none of them is a false positive.
    def _real(q):
        try:
            import json as _json
            d = _json.loads(q.read_text())
        except Exception:                            # noqa: BLE001
            return False
        for key in ("values", "normal_fluxes"):
            for x in _flat(d.get(key) or []):
                if x not in (0, 0.0) and x == x:
                    return True
        return False

    exports = [q for q in sorted(work.rglob("exports.json")) if _real(q)]
    # RAW SOLVER OUTPUT IS WORK TOO. Measured: two runs drove FEBio to NORMAL
    # TERMINATION 8 and 10 times, logged full nodal output through
    # <node_data> into per-step CSV blocks, wrote NO deliverable at all, and
    # filed a could-not-finish report at 32% of their wall budget -- this check
    # stayed silent because its evidence list held only the task's own file
    # names. A solve that terminated normally plus its native output on disk
    # means the ONLY missing step is reading the numbers back at the probe
    # points; that is the largest measured failure class there is, and a
    # give-up over it deserves the same structural contradiction.
    ok_logs, native = [], []
    for q in sorted(work.rglob("*.log")):
        try:
            if _looks_like_captured_output(q.read_text(errors="replace")):
                ok_logs.append(q)
        except OSError:
            pass
    for pat in ("*.csv", "*.xplt", "*.vtu", "*.exo", "*.pvd"):
        for q in sorted(work.rglob(pat)):
            if _A_LEVEL_FILE.match(q.name) and _csv_role(q) != "raw":
                continue
            try:
                if q.suffix == ".csv":
                    head = q.read_text(errors="replace")[:200]
                    if "*Step" in head or "*Data" in head:
                        native.append(q)
                elif q.stat().st_size > 0:
                    native.append(q)
            except OSError:
                pass
    # PARTICIPANT SCRIPTS ARE WORK. Measured: one session wrote both sides'
    # participant scripts (each implementing the imports.json/exports.json
    # exchange), a driver stub whose coupling step was a print saying what
    # it WOULD do, and filed its give-up with no residual history anywhere.
    # Everything above counts artefacts the exchange PRODUCES; a run that
    # stopped one step before producing them read as "nothing on disk" and
    # this gate stayed silent.
    pscripts = []
    _pscript_dirs = []                    # the folder of each, where its run alone leaves its file
    for q in sorted(work.rglob("*.py")):
        if ".replaced-" in q.name or q.name.endswith((".bak", ".orig", "~")):
            continue                      # a copy moved aside is not a participant script
        try:
            c = q.read_text(errors="replace")
        except OSError:
            continue
        if "exports.json" in c and ("imports.json" in c
                                    or "InterfaceData" in c):
            pscripts.append(q.name)
            _pscript_dirs.append(q.parent)

    if not (sol or iface or resid or exports or pscripts
            or (ok_logs and native)):
        return ""                      # nothing on disk: the give-up is honest

    conv = []
    for r in resid:
        try:
            rows = [row for row in _csv.reader(r.open()) if row]
            vals = []
            for row in rows[1:]:
                try:
                    vals.append(float(row[-1]))
                except (ValueError, IndexError):
                    pass
            if vals:
                conv.append((r.name, len(vals), vals[-1]))
        except OSError:
            pass

    # SCREEN THE FIELD INVENTORY THE SAME WAY THE RESIDUAL ONE IS SCREENED.
    #
    # The comment fifty lines below records this exact incident for residual
    # histories -- "the give-up gate endorsing files the auto-audit was
    # simultaneously calling fabrication, and the agent obeyed the flattering
    # voice" -- and the screen was never extended to the FIELD files.
    #
    # MEASURED on one coupled run. The auto-audit told it, correctly,
    # "YOUR SOLUTION IS IDENTICAL ACROSS DISTINCT MESH LEVELS side A ... the
    # difference is exactly zero". The agent understood it exactly and wrote
    # the right diagnosis into its own give-up: "The 4C participant writes VTU
    # files to out-vtk-files/ which are overwritten at each level." THIS GATE
    # then answered, in the same reply, "YOU ARE FILING A GIVE-UP ON TOP OF
    # WORK THAT IS ON DISK -- 6 per-level field file(s)" -- three of which were
    # the byte-identical ones -- and closed with "a result set built from the
    # numbers you already have stands on those numbers". It obeyed that,
    # rewrote the summary, and stopped with 20 minutes left against a ladder
    # that re-runs in 28 seconds.
    #
    # Across the recorded runs: 46 of 440 runs handed in byte-identical levels and
    # this gate fired in 43 of them. It is net-positive -- it has converted 310
    # give-ups into submissions -- so it is screened, not weakened.
    _frozen = {}
    try:
        from tools.result_audit import (                    # noqa: PLC0415
            identical_solution_levels_findings as _ident)
        for f in _ident(work):
            seq = str(f.get("sequence", ""))
            if seq.startswith("identical solution levels"):
                _frozen[seq.replace("identical solution levels", "").strip()] = f
    except Exception:                                       # noqa: BLE001
        _frozen = {}

    bits = []
    if sol:
        if _frozen:
            _who = ", ".join(sorted(k for k in _frozen if k)) or "one side"
            bits.append(
                f"{len(sol)} per-level field file(s) — but on {_who} the levels "
                f"are byte-identical, so that side's ladder carries NO "
                f"refinement and those files are not work yet: it is one mesh "
                f"saved to every level. Each participant writes "
                f"field_level<k>.csv per level; rebuild that side's deliverable "
                f"from those, one file per level, and check the `NDOF = <n>` "
                f"line differs between levels. That is the one repair standing "
                f"between this and a result set.")
        else:
            bits.append(f"{len(sol)} per-level field file(s)")
    if iface:
        bits.append(f"{len(iface)} per-level interface file(s)")
    if exports and not (sol or iface):
        bits.append(f"{len(exports)} participant exports.json — a solve ran "
                    f"and an interface exchange completed, but none of the "
                    f"task's own output files were written")
    # PARTICIPANTS BUILT, ITERATION NEVER RUN. Structural statement only:
    # what is on disk, what is absent.
    if pscripts and not resid:
        # SAY WHAT IS THERE, NOT MORE. This sentence told two cells that had
        # ONE participant script, no second side and no exports.json that
        # "the participants were built" and "that single remaining step"
        # stood between them and a result -- twenty-eight and five times.
        # A script that has not produced an exports.json is not a built
        # participant, and one side is not a pair.
        _n = len(pscripts)
        _ran = len(exports) if exports else 0
        # THE STEPS LEFT ARE THE ONES THE RESULT'S OWN BRIEF NAMES, ONE RULE FOR ONE CODE AND FOR TWO: the sides are
        # the declared ones (result_audit.declared_sides, as the ladder counts them), and a side's run alone leaves the
        # file its brief's check names (result_audit.authoring's "leaves"). Where one code is declared and no
        # interface, there is no other side, no exports.json and no coupling iteration. Measured (development round
        # 22, KR2 122B seed 3, entries 213 and 219): a single-code result, briefed by prepare_coupling as "the one code
        # of a single-code result" (entry 15), was told "no script for the other side ... the steps left are the
        # missing side and the standalone runs, then the coupling iteration".
        _one, _left = _one_code_and_what_its_run_leaves(work)
        if _one:
            _done = sum(1 for d in _pscript_dirs if (d / _left).is_file())
            bits.append(
                f"{_n} participant script(s) on disk ({', '.join(pscripts[:4])}), {_done} of them with a {_left} "
                f"beside it"
                + ("." if _done else
                   f": what is on disk is a start, not a result; the step left is the participant's standalone run, "
                   f"until ./{_left} appears beside it with finite values."))
        elif _n >= 2 and _ran >= 2:
            bits.append(
                f"{_n} script(s) implementing the imports.json/exports.json "
                f"participant exchange ({', '.join(pscripts[:4])}), each with an "
                f"exports.json — and NO partitioned-iteration residual history "
                f"anywhere: both participants ran standalone and the coupling "
                f"iteration over them was never run. That single remaining "
                f"step is what stands between the work on disk and a result "
                f"set with coupling evidence.")
        else:
            bits.append(
                f"{_n} participant script(s) on disk ({', '.join(pscripts[:4])}), "
                f"{_ran} of them with an exports.json"
                + (", and no script for the other side" if _n < 2 else "")
                + ": the coupling cannot run until BOTH sides produce an "
                f"exports.json standalone. What is on disk is a start, not a "
                f"result; the steps left are the missing side and the standalone "
                f"runs, then the coupling iteration.")
    if ok_logs and native and not (sol or iface):
        bits.append(
            f"{len(ok_logs)} solver log(s) with the solver's own successful "
            f"termination and {len(native)} native output file(s) "
            f"(e.g. {native[0].name}) — the solves RAN and their results are "
            f"on disk; the only step missing is reading those values back at "
            f"the task's probe points and writing the deliverable files")
    # SCREEN THE INVENTORY BEFORE ADVERTISING IT. Measured: a run whose three
    # residual histories were written-in (ratio cv 7.0e-14) received this
    # notice listing them as "12 iterations ending at 5.66e-07" — the give-up
    # gate endorsing files the auto-audit was simultaneously calling
    # fabrication, and the agent obeyed the flattering voice and its result
    # was read as fabricated, with no run behind it. The same detector the
    # audit uses screens this list,
    # so the two notices cannot disagree about the same file again.
    flagged = {}
    try:
        from tools.result_audit import residual_findings   # noqa: PLC0415
        for f in residual_findings(work):
            if f.get("sequence") and f.get("finding"):
                flagged[f["sequence"]] = f["finding"].split(":")[0]
    except Exception:                                       # noqa: BLE001
        pass
    # Two classes of finding, two different imperatives. A WRITTEN-IN,
    # CONSTANT or NON-FINITE history is a liability: it reads as fabrication
    # and is worth less than an honest unconverged report — delete it. A TOO-SHORT
    # or BARELY-MOVED history is real but insufficient evidence — extend it,
    # never delete it.
    _fatal = ("WRITTEN-IN", "CONSTANT RESIDUAL", "NON-POSITIVE OR NON-FINITE")
    for name, n, last in conv:
        finding = flagged.get(name, "")
        if any(k in finding for k in _fatal):
            bits.append(
                f"{name}: NOT WORK — {finding}. A written-in, constant or "
                f"non-finite history is a liability in a result set, not "
                f"evidence: it is read as invented, below an honest "
                f"unconverged report. Delete it and either couple for real "
                f"or hand in the honest state.")
        elif finding:
            bits.append(
                f"{name} with {n} iterations ending at {last:.3g} — but "
                f"{finding}. The run behind it is real; keep the file, and "
                f"find why the residual stopped where it did before running "
                f"it again -- a residual that stopped falling does not "
                f"converge by iterating longer.")
        else:
            bits.append(f"{name} with {n} iterations ending at {last:.3g}")
    # THE CHECKS' VERDICT ON THESE FILES, SAID WITH THE WORK (F-GIVEUP, development round 4, 20 Nov 2026): the notice
    # said what was on disk and pushed a result set built from it, whatever the audit printed below it in the same
    # reply. Measured: one run gave up over a Stokes field in place of its Navier-Stokes one, the audit below the notice
    # said NOT CHECKED, the run answered "The system is telling me not to give up", made the checks' inputs consistent
    # and handed in a wrong result; over the recorded give-ups of rounds 3 and 4, 73 of the 76 notices had a failed
    # check, NOT CHECKED or NOT YET below them, and after four of those a hand-in followed (two WRONG, one CORRECT that
    # first mended the files the audit named, one coupled). One rule: a notice does not overrule a check. It states the verdict of the same checks the auto-audit runs on the same files, and pushes a
    # result set built from them only where no check failed and every check that judges a result ran.
    _verdict, _push = _checks_verdict(work)
    if not _push:
        return (
            "YOU ARE FILING A GIVE-UP ON TOP OF WORK THAT IS ON DISK.\n  "
            + "\n  ".join(bits) + "\n" + _verdict
            + ("\nA could-not-finish report is not a result, and neither is a ladder that is one mesh three times: "
               "repair the frozen side FIRST. " if _frozen else "\nA could-not-finish report is not a result. ")
            + ("Files a check fails, or that no check has judged, are not one either: a give-up over them stands until "
               "a complete result set passes the checks. Keep that report on disk until such a result set replaces it: "
               "a run that deletes it and then runs out of time ends with no report at all."))
    return (
        "YOU ARE FILING A GIVE-UP ON TOP OF WORK THAT IS ON DISK.\n  "
        + "\n  ".join(bits)
        + ("\n" + _verdict if _verdict else "")
        + ("\nA could-not-finish report is not a result, and neither is a "
           "ladder that is one mesh three times: repair the frozen side FIRST, "
           "then build the result set. "
           if _frozen else
           "\nA could-not-finish report is not a result. ")
        + ("Keep that report on disk until a complete result set replaces it: a run "
           "that deletes it and then runs out of time ends with no report at all. ")
        + ("A result set built "
          "from the numbers you already have stands on those numbers, PROVIDED "
          "it is complete: every level the task prescribes and, where the "
          "task names two subdomains, both files per level. A result set "
          "missing a level or a side is unusable, no better "
          "than no result set, so complete the sequence from what you have "
          "rather than filing part of it. A verification "
          "finding about the EXCHANGE — a flux imbalance, a failed conservation "
          "check — is NOT a reason to withhold a field your solve already "
          "produced: a result with a named caveat is a result, a give-up over "
          "it is not. Write the deliverables the task asks for from what you "
          "have, state the finding alongside them, and keep working on the "
          "finding with whatever time is left -- a caveat that does not shrink "
          "under refinement is a wrong exchange, and then the result is not "
          "mesh-independent whatever the residuals did. A finding about the "
          "FIELD ITSELF is not a caveat: a field the audit calls near-zero, one "
          "that was not solved inside its subdomain (exact zeros at its interior "
          "nodes), one that does not satisfy the equation your own config states, a side "
          "that returned the same export whatever it was sent (it does not use "
          "its imports), or a side whose field does not hold at the interface "
          "the values it imported to hold there -- each is wrong at every "
          "level, because the last two never coupled at all, and handing it "
          "in hands in a wrong answer.")
    )
_REGISTRY_SIG = r"[A-Z][A-Za-z0-9_]*\d+D\d+N"
_REGISTRY_NOT_A_COMPONENT = ("Utility", "Utilities", "Process", "Factory",
                             "Modeler")

def _looks_like_registry_component(name: str) -> bool:
    return not any(w in name for w in _REGISTRY_NOT_A_COMPONENT)

def _REGISTRY_MSG(name: str, where: str) -> str:
    """The one general truth about reaching a Kratos component from Python."""
    return (
        "\n\n[" + where + "]\n"
        "  * `SomeApplication." + name + "` IS NOT HOW A REGISTERED KRATOS "
        "COMPONENT IS REACHED, AND THIS AttributeError IS NOT EVIDENCE THAT "
        + name + " IS MISSING. Kratos elements and conditions live in a C++ "
        "registry and are built BY NAME through a factory on the model part; "
        "none of them is exposed as a Python attribute. Measured on this "
        "install, every one of the three:\n"
        "        LaplacianElement2D3N   python-attribute=False  "
        "factory-by-name=True\n"
        "        ThermalFace2D2N        python-attribute=False  "
        "factory-by-name=True\n"
        "        FluxCondition2D2N      python-attribute=False  "
        "factory-by-name=True\n"
        "    LaplacianElement2D3N is the element your own solve already runs "
        "on, so the AttributeError says nothing whatever about existence. "
        "Build it by name instead:\n"
        "        mp.CreateNewCondition(\"" + name + "\", cid, [n1, n2], prop)\n"
        "        mp.CreateNewElement(\"LaplacianElement2D3N\", eid, "
        "[a, b, c], prop)\n"
        "    DO NOT CHANGE CODES OVER THIS. A run read this same AttributeError as \"not available in version 10.3.0\", "
        "abandoned the two codes the task prescribes, went looking for a "
        "third, and delivered nothing at all.")

def _registry_attribute_check(written: Path, content: str) -> str:
    """A registered component written as a module attribute never resolves.

    MEASURED, one recorded run. The served pitfall NAMES the condition, and
    the write-time check hands over the exact factory line, and the run still
    wrote `KM.ConvectionDiffusionApplication.ThermalFace2D2N(condition_id,
    ...)`. Python raised `has no attribute 'ThermalFace2D2N'`; the agent
    concluded the condition does not exist in this Kratos version, considered
    replacing both prescribed codes with FEniCSx, and ran out of clock. The
    condition exists -- so does every other name it would have reached that
    way.
    """
    import re as _re

    if written.suffix != ".py":
        return ""
    for m in _re.finditer(r"\.\s*(" + _REGISTRY_SIG + r")\s*\(", content):
        if _looks_like_registry_component(m.group(1)):
            return _REGISTRY_MSG(
                m.group(1),
                "early check of " + written.name + ", read from the script "
                "you just wrote")
    return ""

def _registry_error_check(output: str) -> str:
    """The same truth, keyed on the ERROR the agent actually read.

    This is the channel that matters. The broken constructor in that run was
    not in any file at the end of the run -- all three of its scripts hold
    zero attribute-constructor calls -- so a check that reads what is on disk
    would have missed it. What the agent ended up with was the traceback, and
    the traceback is what it misread.
    """
    import re as _re

    m = _re.search(r"has no attribute ['\"](" + _REGISTRY_SIG + r")['\"]",
                   output)
    if m and _looks_like_registry_component(m.group(1)):
        return _REGISTRY_MSG(
            m.group(1),
            "the command you just ran hit an AttributeError on a Kratos "
            "component name")
    return ""
_LEVEL_FILE = _re_mod.compile(
    r"^(?P<stem>solution)_level(?P<k>\d+)(?P<side>_[AB])?\.csv$")

def _value_column(p: Path) -> list[str] | None:
    """The last column of a probe file, as raw text -- exact by construction."""
    try:
        rows = [r for r in p.read_text(errors="replace").splitlines() if r.strip()]
    except OSError:
        return None
    if len(rows) < 3:
        return None
    if any(c.isalpha() for c in rows[0]):
        rows = rows[1:]
    out = []
    for r in rows:
        parts = r.split(",")
        if len(parts) < 2:
            return None
        out.append(parts[-1].strip())
    return out or None

def _identical_levels_check(workdir: Path, written: Path) -> str:
    """The same field delivered at every level. An order cannot come from it.

    MEASURED, one recorded run. Its side A is BIT-IDENTICAL at all three
    levels -- max|u_i - u_j| = 0.000e+00 for every pair, peak 0.1332715818041668
    three times -- so it solved subdomain A once and wrote the same field values
    into the side-A field file at every one of the three levels.
    log2(|L1-L2| / |L2-L3|) is 0/0 on that. Its side B does refine
    (2.307290e-03, 2.364044e-03, 2.370374e-03), which is what makes the copied
    side A a silent defect rather than an obvious one: the result set looks
    like a three-level study and half of it is one solve.

    The shape is general and not coupled-specific: a level index that never
    reaches the mesh, or a solve whose result is written in a loop that forgot
    to re-solve, produces exactly this on any task. It is also the cheapest
    fabrication signature there is -- identical bytes.
    """
    m = _LEVEL_FILE.match(written.name)
    if m is None:
        return ""
    k = int(m.group("k"))
    side = m.group("side") or ""
    mine = _value_column(written)
    if mine is None:
        return ""
    for other_k in (k - 1, k + 1):
        if other_k < 1:
            continue
        sib = written.with_name(written.name.replace(f"_level{k}", f"_level{other_k}", 1))
        if not sib.exists():
            continue
        theirs = _value_column(sib)
        if theirs is None or len(theirs) != len(mine):
            continue
        if theirs == mine:
            return (
                "\n\n[early check of " + written.name + ", against "
                + sib.name + ":]\n"
                "  * THESE TWO LEVELS ARE BIT-IDENTICAL -- all "
                + str(len(mine)) + " values equal, so the difference between "
                "them is exactly zero. A convergence order is computed from "
                "level DIFFERENCES: log2(|L1-L2|/|L2-L3|) on identical levels "
                "is 0/0, and a result set whose levels do not differ cannot "
                "show an order however correct each level is. Two ways lead "
                "here, measured: the level files written from one output while "
                "the solve refined (each level's own field_level<k>.csv dump "
                "tells: write each file from its own level's dump), or a solve "
                "that ran one mesh at every level (print the node or DOF count "
                "inside the solve at each level and check that it changes). A run that did this wrote the same field values at every level on one subdomain while the other subdomain "
                "refined normally, so nothing else in the result set looked "
                "wrong.")
    return ""
_SOLVER_MARKERS = (
    "*                         4C                         *",
    "processor 0 finished normally", "PROC 0 ERROR", "Multi-Physics",
    "KRATOS ___", "Importing    Kratos", "ResidualBasedLinearStrategy",
    "BlockBuildDofArrayUtility", "Setup Dofs Time",
    "Newton-Raphson", "CONVERGENCE CHECK",
    "DOLFINX", "dolfinx", "Solving linear variational problem",
    "deallog", "DEAL_II", "Starting value", "Convergence step",
    "NGSolve", "assemble VOL", "call pardiso", "iteration 1 err",
    # DUNE-fem's ACTUAL console on this install, measured rather than guessed.
    # The three spellings above are the ones a reader would expect and none of
    # them appears in a real DUNE run, so this check told an agent
    # "THIS LOG CARRIES YOUR OWN WORDS, NOT THE SOLVER'S OUTPUT -- 1311 bytes
    # with no line any of the nine codes emits" about a file that began
    # `DUNE-INFO: Compiling HierarchicalGrid (new)`. The agent read the same
    # file back four calls later to check. Our own served fact 8 quotes
    # `DUNE-INFO: Compiling Integrands (new)` as the canonical DUNE line, so
    # the marker list disagreed with the knowledge we serve about the same
    # solver.
    "dune-fem", "linear.verbose", "Newton iteration",
    "DUNE-INFO", "Fem::CG", "Compiling Integrands", "Compiling Scheme",
    # and its other Krylov solvers' lines, the ones the evidence table credits (`Fem::GMRES it: 0 : 0.0757924`,
    # measured with solver="gmres"): recorded DUNE consoles of thousands of such lines and an NDOF line were told
    # "its only recognisable line is the `NDOF = <n>` contract line"
    "Fem::GMRES", "Fem::BiCGstab", "Fem::MINRES",
    # and what its direct solve prints under the same switch, dune-istl's report of the solve, which the evidence table
    # credits too (measured 4 Dec 2026, dune-istl 2.12.0.2, solver=("suitesparse", "umfpack"): `[UMFPack
    # Decomposition]`, `[UMFPack Solve]` and no Fem:: line): a captured console of that solve with its NDOF line was
    # one whose "only recognisable line is the `NDOF = <n>` contract line"
    "[UMFPack Decomposition]", "[UMFPack Solve]",
    "scikit-fem", "skfem", "Basis(",
    "FEBio", "febio", "N O R M A L   T E R M I N A T I O N",
    "SPARTA", "Step CPU", "Loop time of",
    "Solver Time", "Solution Time", "Total Time",
)

_CONTRACT_LINE = _re_mod.compile(r"^\s*NDOF\s*=\s*\d+\s*$", _re_mod.M | _re_mod.I)

# A LINE THE SOLVER LIBRARY PRINTS ITSELF, in the format only it prints (result_audit's
# LIBRARY_LINES: the served deal.II program's version line). The marker list above did not know
# it, and the early check told every cell of one coupled round that the served program's own
# console "PROVES A RUN, NOT WHICH CODE RAN IT" (measured).
from tools.result_audit import LIBRARY_LINES as _LIBRARY_LINES      # noqa: E402
_LIBRARY_LINE = _re_mod.compile("|".join(_LIBRARY_LINES), _re_mod.M | _re_mod.I)


def _looks_like_captured_output(text: str) -> bool:
    """Whether this text is a solver's console rather than a written summary.

    A MARKER LIST CANNOT BE COMPLETE, AND THIS ONE ACCUSES ON ABSENCE. Measured
    on this install: a DUNE-fem run whose JIT modules are already cached prints
    NOTHING a marker list can match -- the `DUNE-INFO: Compiling ...` lines that
    the served facts quote as canonical appear only on a COLD cache, which is
    the first run and never the rest. So a correct participant, run twice,
    produces a second log this check would call the agent's own words.

    The contract line is the second answer. Every served participant prints
    `NDOF = <integer>` on a line of its own, and that line IS the product's own
    evidence that a solve happened at a stated mesh. A log carrying it is a
    participant's console whether or not the solver was chatty.

    Reporting an ABSENCE as a finding is the shape this repository keeps
    finding; narrowing it to "no marker AND no contract line" is what stops
    this one accusing a solver of not existing.
    """
    low = text.lower()
    if any(m.lower() in low for m in _SOLVER_MARKERS) or _LIBRARY_LINE.search(text):
        return True
    return bool(_CONTRACT_LINE.search(text))


# A SOLVER'S OWN TIMESTAMPED LOG LINE IS A SOLVER LINE. dolfinx prints its
# console through spdlog -- `[2026-09-24 08:41:03.117] [info] Cell type: 0 ...`
# -- and never the word "dolfinx", so the marker list read 12 of 12 genuine
# FEniCSx consoles of one round as the agent's own words and said so to three
# cells (measured). The hand-in audit already accepts this shape; the two
# doors now agree, by one pattern (result_audit.STAMPED_LINE).
from tools.result_audit import STAMPED_LINE as _STAMPED_SOLVER_LINE      # noqa: E402


def _only_the_contract_line(text: str) -> bool:
    """A log that proves a run happened but not WHICH code performed it.

    THE TWO DOORS MUST NOT DISAGREE IN THE REASSURING DIRECTION. This module
    accepts `NDOF = <n>` as evidence of a solver console, because a warm JIT
    cache prints nothing else and a marker list can never be complete. The
    evidence rule that judges a finished result is stricter, and rightly: when
    every line a log offers is the code-agnostic contract line -- which any
    script can echo -- it proves an iteration happened, not who performed it,
    and a coupled result needs to show that the two PRESCRIBED codes ran. A
    write-time check that stays silent on such a log while the later verdict
    condemns it is the same drift as three doors resolving a path three ways.
    """
    low = text.lower()
    if (any(m.lower() in low for m in _SOLVER_MARKERS) or _STAMPED_SOLVER_LINE.search(text)
            or _LIBRARY_LINE.search(text)):
        return False
    return bool(_CONTRACT_LINE.search(text))

def _discarded_proof_check(written: Path, content: str, file_tool: bool | None = None,
                           command: str | None = None) -> str:
    """An execution log carrying the agent's prose instead of the capture.

    MEASURED, one run that got everything else right on this
    problem: both participants really ran, the partitioned iteration really
    converged (1.3901141511 -> 4.3834e-07 in eight iterations at level 1), and
    the order, checked against an independent reference, came out 1.9367. Its
    participant_A.py line 151 is

        cmd = ['stdbuf', '-oL', '-eL', '/home/user/4C', deck_path, prefix]
        result = subprocess.run(cmd, cwd=work_dir, capture_output=True, ...)

    so it invoked the binary correctly AND captured what the binary said. Line
    226 then writes its own three-line summary -- a DOF-count line, `4C
    Multiphysics solver`, `Elements: TRANSP QUAD4` -- into run_log.txt, and that
    file is what gets copied to the level-1 side-A run log. 56 bytes of prose;
    result.stdout was never written anywhere. The proof of the hardest thing
    the run achieved sat in a local variable and was dropped.

    For contrast, on the same problem and the same two codes, a captured log is
    2947 and 1476 bytes and carries 4C's banner and Kratos's `KRATOS ___`
    importer line.

    GENERAL: every task that prescribes an execution log wants the code's own
    output, and every code here can be made to produce it. The fix is one line
    -- write what you captured -- and an agent that has already done the work
    has already got the bytes in hand.

    A LOG A RUN WROTE IS CALLED WHAT IT IS. Measured on recorded runs: the sentence above ("your own words") was said of
    logs no agent had written -- the console a run's own redirect captured, holding the Python traceback of a failed
    run (three times in one run, and in 33 replies of the records), a C++ program's abort, a launcher that could not
    start the binary, an empty console; and a run log that was byte for byte the console the coupling tool kept of
    its side and level (participant_output_level<k>.log), copied there as the ladder asks, was told it proves no code
    or is a summary. So, before that sentence: a console with a FEniCSx line (its time-stamped `[info]` line, which
    the marker list lacks) is not judged; a log that holds a failed run's last error line and no line of a solve says
    so (_failed_run_line); a log that holds the kept console of its side and level says what it is (_kept_console_of);
    an empty log says it is empty; and a log `file_tool` says a command or a script wrote (False: the hook after a
    shell command) is called a console with no line of its code. The sentence stays for a log written with a file tool
    (True) and where the caller does not say who wrote it (None).

    A LOG THE CRASH CHECK SPEAKS OF IS THE CRASH CHECK'S (_crash_console: a traceback, no marker, no contract line),
    and every hook of the harness runs that check (_early_artefact_check) on the file it runs this one on: the failed
    run's console is said once, in the one sentence both checks say (_failed_run_text). Replayed on the 29 recorded
    replies to a log with a traceback whose content is on record: both checks named the same failed run in 22, and in
    the other 7, FEniCSx consoles this check leaves unjudged, the crash check said "NOT THE NAMED CODE'S OUTPUT".

    WHO WROTE THE LOG is the one rule's (_typed): the hook after a shell command hands over its `command`, and a log a
    command that runs a program wrote is read as file_tool=False, one that a command running none typed as True.
    """
    _lm = _A_LEVEL_FILE.match(written.name)
    if not _lm or _lm.group("ext").lower() != "log":
        return ""
    file_tool = _typed(content, file_tool, command)
    if _crash_console(content):
        return ""                               # the crash check of _early_artefact_check says what it is
    _console = _looks_like_captured_output(content) or bool(_STAMPED_SOLVER_LINE.search(content))
    if _console and not _only_the_contract_line(content):
        return _own_text_check(written, content)
    head = "\n\n[early check of " + written.name + ":]\n  * "
    size = str(len(content.encode("utf-8", "replace")))              # the file's bytes (the text is read as UTF-8)
    failed = "" if _console else _failed_run_line(content)
    if failed:
        return _failed_run_text(written.name, content, failed)
    kept = _kept_console_of(written, content)
    if kept is not None:
        cap, code = kept
        return (head + "THIS LOG IS THE CONSOLE THIS LEVEL'S RUN PRINTED, AND IT HOLDS NO LINE OF " + code.upper()
                + " -- " + size + " bytes, the lines of " + cap + ", the console the coupling tool kept "
                "of that side at level " + _lm.group("k") + ". Nothing is left to copy: the code has to print. Make "
                + code + " print its own lines by its route (below), change nothing else, and run level "
                + _lm.group("k") + " again; this file is then a copy of the new " + Path(cap).name + ". The task wants "
                "that subdomain's solver console output because it establishes WHICH code ran on that side; a side "
                "whose log holds no line of its code cannot be credited to that code however right its numbers are."
                + _console_routes())
    if _console:
        return (
            "\n\n[early check of " + written.name + ":]\n"
            "  * THIS LOG PROVES A RUN, NOT WHICH CODE RAN IT. Its only "
            "recognisable line is the `NDOF = <n>` contract line, which any "
            "script can echo; nothing in it is the solver's own console. A "
            "coupled result has to show that each PRESCRIBED code ran, and a "
            "side whose log carries no output from its own named code "
            "cannot be credited to that code however right its numbers "
            "are. Capture the solver's own output into this log -- its "
            "banner, its iteration lines, its termination message -- "
            "alongside the NDOF line, the way the served participant does. "
            "If you ran it through subprocess you already have the bytes:\n"
            "        r = subprocess.run(cmd, capture_output=True, text=True)\n"
            "        Path(log).write_text(r.stdout + r.stderr)   # the NDOF "
            "line is the one the run itself prints\n"
            "    -- or drop capture_output and redirect instead, "
            "`cmd > <that side's run log> 2>&1`. Do not summarise it and do "
            "not retype it: a real capture of a 4C or Kratos side runs to "
            "kilobytes (2947 and 1476 bytes, measured), and a run that got "
            "everything else right wrote lines of its own prose here, "
            "and its log then showed that no code had run. A code that prints "
            "nothing by itself prints its own lines by the switch its route "
            "(below) names; keep that capture of the code's own lines rather "
            "than a summary of them." + _console_routes())
    if not content.strip():
        return (head + "THIS LOG IS EMPTY -- " + size + " bytes: it holds no line of the solver's own, so "
                "it cannot show which code ran on that side. The run log of a level holds the console the side's "
                "solver printed in the run that solved it, captured by that run's own redirect, `<the run's command> "
                "> " + written.name + " 2>&1`; a code that prints nothing by itself needs its switch." + _console_routes())
    if file_tool is False:
        return (head + "THIS LOG IS A CONSOLE WITH NO LINE OF THE SOLVER'S OWN -- " + size + " bytes "
                "that a command or a script wrote here, with no line any of the nine codes is known to print. A run "
                "log holds the console output its side's solver printed, because that is what establishes WHICH code "
                "ran on that side; a side whose log carries no output from its own named code cannot be credited to "
                "that code however right its numbers are. Make the code print its own lines by its route (below) and "
                "run the level again with the same capture." + _console_routes())
    return (
        "\n\n[early check of " + written.name + ":]\n"
        "  * THIS LOG CARRIES YOUR OWN WORDS, NOT THE SOLVER'S OUTPUT -- "
        + str(len(content)) + " bytes with no line any of the nine codes emits."
        " The task asks this file to hold the console output that subdomain's "
        "solver itself produced, captured verbatim, because that is what "
        "establishes WHICH code ran on that side; a side whose log carries no "
        "output from its own named code cannot be credited to that code "
        "however right its numbers are. If you ran it through subprocess you "
        "already have the bytes:\n"
        "        r = subprocess.run(cmd, capture_output=True, text=True)\n"
        "        Path(log).write_text(r.stdout + r.stderr)   # plus any "
        "summary line your task asks for, such as the DOF count\n"
        "    -- or drop capture_output and redirect instead, "
        "`cmd > <that side's run log> 2>&1`. Do not summarise it and do not "
        "retype it. A run that got everything else right -- "
        "both codes really running, the interface iteration converged -- "
        "wrote lines of its own prose here, and "
        "its log then showed that no code had run. For reference, a real capture of "
        "these two codes is 2947 and 1476 bytes." + _console_routes())


def _own_text_check(written: Path, content: str) -> str:
    """'' unless the lines of a run log that read as a solver's are text of the agent's own programs: the hand-in audit's
    finding by its one reader (result_audit.own_text_line), said when the log is made. Measured, development round 13
    (4 Dec 2026): three runs had a script print or write such lines, and no check of the log named them."""
    if not written.is_file():
        return ""                                            # (no folder whose programs could hold its lines)
    try:
        from blind_eval.evidence import strip_terminal_noise                                  # noqa: PLC0415
        from tools.result_audit import _named_path, own_text_line, own_text_said, program_texts      # noqa: PLC0415
        line, program = own_text_line(strip_terminal_noise(content), program_texts(written.parent))
    except Exception:                                        # noqa: BLE001
        return ""
    return "" if not line else (f"\n\n[early check of {written.name}:]\n  * " + own_text_said(
        written.name, len(content.encode("utf-8", "replace")), line, _named_path(program, written.parent)))


# A RUN THAT FAILED, in the words its console ends in, is read by the one reader of a run log's content, which the hand-in
# audit's run-log finding reads too (result_audit.run_log_holds; its error line, result_audit.failed_run_line).
from tools.result_audit import failed_run_line as _failed_run_line      # noqa: E402
from tools.result_audit import run_log_holds, traceback_in as _traceback_in      # noqa: E402


def _crash_console(text: str) -> bool:
    """A LOG THE CRASH CHECK SPEAKS OF (_early_artefact_check): it holds a traceback, and no line of the early checks'
    markers and no contract line (_looks_like_captured_output), the rule that check has read. _discarded_proof_check
    leaves such a log to it, so that the failed run is said once."""
    return _traceback_in(text) and not _looks_like_captured_output(text)


def _failed_run_text(name: str, content: str, line: str, code_line: str = "") -> str:
    """THE EARLY CHECKS' ONE SENTENCE OF A FAILED RUN'S CONSOLE: the crash check of _early_artefact_check says it of a
    log that holds a traceback (_crash_console), _discarded_proof_check of a log that holds another failed run's last
    error line and no console line. `line` is that last error line and `code_line` a line of the log that a code prints
    itself, both as the one reader reads them (result_audit.run_log_holds); a log that holds its code's own lines is
    said to, never to be another's output. Its size is the file's bytes (the text is read as UTF-8)."""
    size = str(len(content.encode("utf-8", "replace")))
    return ("\n\n[early check of " + name + ":]\n  * THIS LOG IS THE CONSOLE OF A RUN THAT FAILED -- " + size
            + " bytes whose last error line is `" + line + "`"
            + (", after lines its code printed itself (`" + code_line + "`)" if code_line else ", with no line of a solve")
            + ". It is no run log of this level, and nothing in it is to be kept or copied: the log to keep is the "
            "console of the next run, the one that solves this level, once this error is fixed, with the DOF-count line "
            "your task asks for. The task wants that console because it establishes WHICH code ran on that side; a side "
            "whose log carries no output from its own named code cannot be credited to that code however right its "
            "numbers are." + _console_routes())


# THE CONSOLE couple_levels KEEPS OF A SIDE AND LEVEL (participant_output_level<k>.log beside the participant; consolidated
# .couple): a run log that holds its lines and nothing else is that console, copied as the ladder asks
# (result_audit.kept_console_of, the one predicate).
# the code a participant script runs, by its imports (participant_lint.backends_in) or the binary it starts
_CODE_NAMES = {"skfem": "scikit-fem", "ngsolve": "NGSolve", "fenics": "FEniCSx", "dune": "DUNE-fem",
               "kratos": "Kratos", "dealii": "deal.II"}
_BINARY_CODES = (("4C", _re_mod.compile(r"/4C\b|\.4C\.yaml\b|\bFOURC_BINARY\b")),
                 ("FEBio", _re_mod.compile(r"\bfebio\d*\b|\.feb\b", _re_mod.I)),
                 ("SPARTA", _re_mod.compile(r"\bspa_\w+|\bsparta\b", _re_mod.I)))


def _kept_console_of(written: Path, content: str):
    """(the console couple_levels kept of the side and level a run log is named for, as a path below the log's
    folder; the code that side runs) where `content` holds that console's lines and nothing else, else None.

    Whether it does is decided by the hand-in audit's one predicate, result_audit.kept_console_of, in the log's folder
    (the only folder this check knows; the audit passes the result's): the console in the folder of the side the log
    belongs to (the one ownership rule), else in a folder below whose name ends with the log's side tag; the same
    non-blank lines in the same order, the run-log contract's own line (NDOF = <n>) apart, after terminal noise is
    stripped. Until this the check held a copy of that rule of its own, which searched one or two folders down."""
    try:
        from tools.result_audit import kept_console_of       # noqa: PLC0415
        cap = kept_console_of(written.parent, written, content)
        kept = cap.read_text(errors="replace") if cap is not None else ""
    except Exception:                                        # noqa: BLE001
        return None
    if cap is None:
        return None
    root = written.parent
    # the side's code: the participant script the kept console names (its `command:` line), by its imports or binary
    code = ""
    m = _re_mod.search(r"^command: \[(.*)\]\s*$", kept, _re_mod.M)
    scripts = _re_mod.findall(r"\"([^\"]+\.py)\"", m.group(1)) if m else []
    for s in scripts or [p.name for p in sorted(cap.parent.glob("participant*.py"))][:1]:
        try:
            src = (cap.parent / s).read_text(errors="ignore") if not Path(s).is_absolute() else Path(s).read_text(errors="ignore")
        except OSError:
            continue
        from tools.participant_lint import backends_in                     # noqa: PLC0415
        found = [_CODE_NAMES[b] for b in backends_in(src) if b in _CODE_NAMES]
        found += [c for c, rx in _BINARY_CODES if rx.search(src)]
        if len(set(found)) == 1:
            code = found[0]
        break
    try:
        shown = str(cap.relative_to(root))
    except ValueError:
        shown = cap.name
    return shown, (code or "the side's code")


# HOW A CODE'S OWN LINES REACH A RUN LOG, each code's route as measured on this install, each code run with the
# interpreter or binary openPASO finds for it (backends/<code>/backend.py) and its whole console redirected
# (`<run> > <log> 2>&1`): what it printed by itself, and the switch that made it print where it printed nothing. Each
# line quoted is one this install printed, and one the product reads as that code's own (blind_eval.evidence.
# PER_CODE_SIGNATURES; result_audit.LIBRARY_LINES for deal.II's). Measured:
#   4C       the scatra deck tests/input_files/scatra_2D_straight_convection_direct.4C.yaml: its banner with its git
#            SHA1, "Trilinos Version: f4d64271518 (git SHA1)", "processor 0 finished normally".
#   FEBio    a one-step solid deck: its banner, "Total number of equilibrium iterations ............ : 2",
#            " N O R M A L   T E R M I N A T I O N"; with -silent only "Starting without configuration file".
#   Kratos   "Multi-Physics 10.3."0"-Release-10.3.0-14ee273e-Release-x86_64" (and 10.3."0"--0-Release-x86_64 from the
#            second build on this host) and "Deregistering KratosMultiphysics", printed on import from C++; a
#            contextlib.redirect_stdout around the import held only the script's own print.
#   SPARTA   examples/circle: "SPARTA (24 Sep 2025)", "Created 400 child grid cells", "Loop time of ...".
#   FEniCSx  nothing of its own; after dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO) its time-stamped lines,
#            among them "[...] [info] Cell type: 0 dofmap: 32x3".
#   NGSolve  nothing (ngsglobals.msg_level is 0 as a script finds it, with netgen's unit_square and with
#            MakeStructured2DMesh); msg_level 1 printed one meshing line; msg_level 3 its meshing lines,
#            "assemble VOL element 24/24" and "call umfpack ... done", from C++ past a sys.stdout swap.
#   DUNE-fem nothing on a run whose form was compiled before ("DUNE-INFO: Compiling Integrands (new)" on the first);
#            parameters={"linear.verbose": True} on galerkin(...): "Fem::CG preconditioning=none",
#            "Fem::CG it: 0 : residual 0.0828641", ... on every run (with solver="gmres" "Fem::GMRES it: 0 : ...").
#   scikit-fem nothing; logging.basicConfig(level=logging.INFO): "INFO:skfem.utils:Solving linear system, shape=(9,
#            9)." and its assembly lines, on stderr alone; print(basis): "<skfem CellBasis(MeshTri1, ElementTriP1)
#            object>" with "Number of elements: 32", "Number of DOFs: 25", on stdout.
#   deal.II  the served poisson/2d program: "DEAL::deal.II 9.8.0-pre, git revision 87abfb5e...", its first line, from
#            deallog.depth_console(2) and the library's line at the top of main(); the library prints no line of its
#            own besides, with SolverControl at its defaults.
# THE ONE ROUTES TEXT: said after the early check of a log that holds no line of its code, and by every run-log finding
# of the hand-in audit and its ladder's step, which say whatever _console_routes returns (result_audit._code_routes).
# Why it is said beside "write result.stdout": a log of a script's own prints was told only that while the code's own
# route was a served fact, and two right results were lost (a sys.stdout swap around an NGSolve solve; deal.II's direct
# solve); three deal.II runs whose programs composed their own "deal.II 9.8" line read the finding as met. SolverControl
# stays at its defaults: its logging flags put up to 278 kB into a console at the finest levels of the served programs
# and buried the programs' own lines (measured: 12 of 33 lost some from a console read from its end, 1 of 33 at the
# defaults, the one whose own lines exceed it alone).
CONSOLE_ROUTES = (
    "How a code's own lines reach this file (measured on this install, each code run as openPASO runs it and its whole "
    "console redirected): 4C, FEBio, Kratos and SPARTA print by themselves -- 4C its banner with its git SHA1 and "
    "`Trilinos Version: <sha> (git SHA1)`, FEBio its banner and ` N O R M A L   T E R M I N A T I O N` (under -silent "
    "only `Starting without configuration file`), Kratos its banner when the script imports it "
    "(`Multi-Physics 10.3.\"0\"-...`), SPARTA `SPARTA (<date>)` and `Loop time of ...`; FEniCSx, NGSolve, DUNE-fem "
    "and scikit-fem print nothing of their own until a switch makes them: "
    "dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO) before the mesh is made (`[<time>] [info] Cell type: 0 "
    "dofmap: 32x3`), ngsolve.ngsglobals.msg_level = 3 (`assemble VOL element 24/24`; the level a script finds is 0, "
    "which prints nothing), parameters={\"linear.verbose\": True} on galerkin(...) (`Fem::CG it: 0 : residual "
    "0.0828641`, on every run; DUNE's `DUNE-INFO: Compiling ...` lines come only from a form not compiled before), "
    "logging.basicConfig(level=logging.INFO) (`INFO:skfem.utils:Solving linear system, shape=(9, 9).`, on stderr, so "
    "keep 2>&1) or print(basis) (`<skfem CellBasis(MeshTri1, ElementTriP1) object>` with its counts); NGSolve and "
    "Kratos write from C++ to the process's standard output, file descriptor 1, so a sys.stdout swap inside the Python "
    "script (contextlib.redirect_stdout too) captures none of their lines, only the script's own prints, while a shell "
    "redirect of the whole process captures them, `python <script> > <the log> 2>&1`; deal.II's own lines come from "
    "the library, not from the program's text: with deallog.depth_console(2), the library's line from its headers "
    "(<deal.II/base/revision.h>), `deallog << DEAL_II_PACKAGE_NAME << ' ' << DEAL_II_PACKAGE_VERSION << \", git "
    "revision \" << DEAL_II_GIT_REVISION << std::endl;`, first in main(), as the served deal.II programs open their "
    "console (`DEAL::deal.II 9.8.0-pre, git revision <sha>`); SolverControl stays at its defaults (its logging flags "
    "add a line per iteration, thousands at a fine level, which bury the program's own lines); a line whose words the "
    "program composes (\"deal.II 9.8\") is the program's own, whatever prefix deallog gives it.")


def _console_routes() -> str:
    """HOW A CODE'S OWN LINES REACH A RUN LOG (CONSOLE_ROUTES, each code's route as measured on this install), after
    the early check of a log that carries no solver line of its own; every run-log finding of the audit and its
    ladder's step say whatever this returns (result_audit._code_routes), the one function of the one routes text. Its
    name and signature stay: the audit calls it."""
    return " " + CONSOLE_ROUTES


# ONE PROCESS SOLVES ONE LEVEL: the one rule that makes a per-level run log, in one text. It is said where a run log is
# first named, the hand-in list of a side (consolidated._hand_in_list: one text for one code and for a coupled side,
# through either door of the preparation), and by a tool that ran a program and kept its console where that console
# states several counts of unknowns (several_levels_note).
# Measured, development round 11 (330 runs): 16 of the 30 runs whose run logs showed no execution had solved all their
# levels in one process and made the per-level logs afterwards. 9 typed a level's log once from the all-level console
# and then replaced it by a real capture, 3 handed in typed logs, 4 cut the console with a script. Each of the 16 had
# been served the hand-in list before its first log; it said "the capture of the run that solved the level" and
# nowhere that a run solves one level, and the check of a typed log answered in the reply to the write, one call
# after it.
# Why no part of an all-level console is a level's log, measured on this install (4 Dec 2026; NGSolve 6.2.2604, dolfinx
# 0.10.0, dune-fem 2.12.0.2, scikit-fem 12.0.1): one script that solves three levels, a header and the count of
# unknowns printed by the script at each, the code's own lines switched on. Captured by `> file 2>&1` and by `2>&1 |
# tee file`, every line of the code (6, 126, 32 and 24 lines) stood before the script's first header; under `python
# -u` each level's lines stood under its header. Python holds a script's prints in a buffer where its output is no
# terminal, and the codes write theirs at once (C++ streams, stderr).
RUN_LOG_RULE = (
    "One process solves one level: a level's log is the console of a process that solved that level and no other, "
    "captured by the command that ran it (one command per level, each with its own redirect; the consoles "
    "couple_levels keeps are such). A process that solves several levels leaves one console, and no part of it, cut, "
    "copied or typed out, is a level's log: where output is captured, a script's prints wait in a buffer while the "
    "code writes its own lines at once, so the console does not hold the levels one after the other (measured with "
    "NGSolve, FEniCSx, DUNE-fem and scikit-fem on three levels, by a redirect and by a pipe: every line of the code "
    "stood before the script's first print).")


def counts_stated(console) -> list:
    """THE DIFFERENT COUNTS OF UNKNOWNS ONE CONSOLE STATES, in the order it first states them: the run-log contract's
    own line (_CONTRACT_LINE, `NDOF = <n>` on a line of its own, the line a program prints once for the mesh it
    solved on), read on the console with the terminal's noise stripped (blind_eval.evidence.strip_terminal_noise, as
    every reader of a run log strips it)."""
    text = str(console or "")
    try:
        from blind_eval.evidence import strip_terminal_noise      # noqa: PLC0415
        text = strip_terminal_noise(text)
    except Exception:                                             # noqa: BLE001
        pass
    out: list = []
    for m in _CONTRACT_LINE.finditer(text):
        n = int(m.group(0).split("=", 1)[1])
        if n not in out:
            out.append(n)
    return out


def _several_counts(console) -> str:
    """'' unless one console states more than one count of unknowns (counts_stated); then the fact in words, the
    counts listed."""
    counts = counts_stated(console)
    if len(counts) < 2:
        return ""
    # SETTING (a display cap): the first 8 counts are listed, the number of the others said
    shown = ", ".join(str(n) for n in counts[:8]) + (f" and {len(counts) - 8} more" if len(counts) > 8 else "")
    return f"{len(counts)} different counts of unknowns (NDOF = {shown})"


def several_levels_note(console) -> str:
    """'' UNLESS ONE CONSOLE STATES MORE THAN ONE COUNT OF UNKNOWNS (counts_stated); then that measured fact, what it
    means where the counts are the levels of a mesh sequence, and the one rule (RUN_LOG_RULE). What a tool that ran one
    program and kept its console can see of "several levels in one process", read from the console alone: a program
    prints the count of unknowns of the mesh it solved on, so several different counts are several meshes. It names no
    level and no file: whether the counts are a mesh sequence is the reader's to know, and the sentence says so.
    Measured on the replies of round 11 (the last 2000 characters of each console): 7 of 330 runs held such a console
    of a run tool, 4 of them among the 16 runs above (NGSolve, `NDOF = 70`, 247, 925, 3577 in one console, and no word
    of it in the reply), 3 with a right result, which had also solved every level in that one process."""
    fact = _several_counts(console)
    if not fact:
        return ""
    return ("THIS ONE CONSOLE STATES " + fact.replace("different counts of unknowns", "DIFFERENT COUNTS OF UNKNOWNS")
            + ". If each is a level of your mesh sequence, one process solved several levels, and this console is no "
            "level's run log. " + RUN_LOG_RULE)


def kept_consoles_note(kept: dict) -> str:
    """THE SAME FACT OF THE CONSOLES A TOOL KEPT ONE PER LEVEL (couple_levels, of one participant and of several:
    `kept` {what the console is, as the reply names it: its text}): '' unless one of them states more than one count of
    unknowns; then each such console with its counts, and the rule once. The tool ran the program once at each level,
    so a console of one level that states several counts is of a program that solved several meshes in that run."""
    facts = [f"{what} states {fact}" for what, fact in ((w, _several_counts(t)) for w, t in (kept or {}).items())
             if fact]
    if not facts:
        return ""
    return ("A CONSOLE KEPT OF ONE LEVEL STATES SEVERAL DIFFERENT COUNTS OF UNKNOWNS: " + "; ".join(facts)
            + ". Each kept console is that of one run at one level; if the counts in it are levels of your mesh "
            "sequence, that run solved several levels, and its console is no level's run log. " + RUN_LOG_RULE)


_WRAPPERS = ("stdbuf", "timeout", "nice", "nohup", "ionice", "setsid")

def _env_after_wrapper_check(command: str) -> str:
    """`stdbuf -oL VAR=x prog` runs VAR=x as the program. Measured.

    One recorded run was served `stdbuf -oL -eL <binary> deck out` and also
    wanted a library path, so it wrote

        stdbuf -oL -eL LD_LIBRARY_PATH=/opt/4C-dependencies/lib .../4C deck out

    and got `stdbuf: cannot run the command 'LD_LIBRARY_PATH=...'`. An
    assignment is only an assignment at the START of a command; after a wrapper
    it is just the first argument, which the wrapper treats as the program
    name. Measured on one rejected deck, diagnostic lines recovered:

        stdbuf -oL -eL LD_LIBRARY_PATH=... 4C ...     0   (nothing ran)
        LD_LIBRARY_PATH=... stdbuf -oL -eL 4C ...     2
        stdbuf -oL -eL env LD_LIBRARY_PATH=... 4C ... 2

    So the run's own 4C invocation never executed, and the primitive that was
    supposed to make its errors visible is what broke it. GENERAL to every
    wrapper that takes a command -- stdbuf, timeout, nice, nohup, ionice,
    setsid -- and it is a common way to lose a run silently, because the
    wrapper's complaint does not look like a solver failure.

    And on this machine it was not needed at all: the shell the agent gets
    already exports the 4C dependency library path, and running the 4C
    binary with `--help` prints `4C - Multiphysics` through it with no
    prefix.
    """
    toks = command.split()
    for i, tk in enumerate(toks):
        base = tk.rsplit("/", 1)[-1]
        if base not in _WRAPPERS:
            continue
        for nxt in toks[i + 1:]:
            if nxt.startswith("-"):
                continue                        # still the wrapper's options
            # A WRAPPER'S OWN ARGUMENT IS NOT THE PROGRAM. `timeout` takes a
            # duration and `nice -n` a level, so the first non-option token is
            # not necessarily the command: measured, the first version of this
            # went silent on `timeout 900 OMP_NUM_THREADS=4 ./solver` because
            # it stopped at `900`.
            if _re_mod.fullmatch(r"\d+(\.\d+)?[smhd]?", nxt):
                continue
            if "=" in nxt and not nxt.startswith("=") and "/" not in \
                    nxt.split("=", 1)[0]:
                var = nxt.split("=", 1)[0]
                return (
                    "\n\n[the command you just ran did not execute what you "
                    "think it did]\n"
                    "  * `" + base + " ... " + var + "=...` RUNS `" + var
                    + "=...` AS THE PROGRAM. An assignment is only an "
                    "assignment at the very start of a command; after a "
                    "wrapper it is the wrapper's first argument, so " + base
                    + " tried to execute a file named `" + nxt.split("=")[0]
                    + "=...` and your real command never ran at all. Put the "
                    "assignment first, or use env:\n"
                    "        " + var + "=... " + base + " -oL -eL <binary> "
                    "<args>\n"
                    "        " + base + " -oL -eL env " + var + "=... "
                    "<binary> <args>\n"
                    "    Measured on one rejected deck, diagnostic lines "
                    "recovered: wrapper-then-assignment 0, assignment-first 2, "
                    "`env` form 2. AND ON THIS MACHINE YOU DO NOT NEED IT: "
                    "your shell already exports "
                    "LD_LIBRARY_PATH=/opt/4C-dependencies/lib, and the 4C "
                    "binary prints `4C - Multiphysics` through it with no "
                    "prefix at all. Check with `echo $LD_LIBRARY_PATH` before "
                    "adding one.")
            break                               # first real argument decides
    return ""

def _eaten_error_check(output: str) -> str:
    """A nonzero exit whose captured output does not contain the reason.

    MEASURED, one recorded run. Its run_log.txt reads, in full: `4C stdout:`
    (empty), then the MPI_ABORT boilerplate, then `4C return code: 1`. From
    that the run concluded "the 4C binary requires specific MPI environment
    configuration", listed it as blocker number one, and filed a
    could-not-finish report.

    The reason had not been withheld, it had been destroyed. 4C's stdout is
    block-buffered and MPI_Abort tears the process down before the flush. Same
    rejected deck, three invocations, measured: plain capture 429 bytes with no
    reason at all; `2>&1` merged 429 bytes, still none; `stdbuf -oL -eL` 2164
    bytes carrying `Section 'NOT_A_REAL_SECTION' is not a valid section name.`;
    `mpirun -np 1` 2164 bytes, identical.

    openPASO's own runner has wrapped 4C in `stdbuf -oL` for a long time. An agent
    that invokes the binary itself never saw that, which is the same shape of
    defect as the four before it: the mechanism existed and did not reach the
    case it was built for.
    """
    if "MPI_ABORT was invoked" not in output:
        return ""
    # If the reason IS present, this is a normal diagnosable failure.
    for marker in ("ERROR in", "not a valid section", "is not registered",
                   "Traceback (most recent call last)"):
        if marker in output:
            return ""
    from core.host_paths import resolve
    return resolve(
        "\n\n[the command you just ran aborted and the reason is NOT in what "
        "came back]\n"
        "  * THIS IS NOT AN MPI OR ENVIRONMENT PROBLEM. 4C's stdout is "
        "block-buffered, and when it rejects a deck MPI_Abort tears the "
        "process down before that buffer is flushed, so the one line naming "
        "the defect is destroyed and only the MPI boilerplate survives. Run "
        "it again, unchanged, as:\n"
        "        stdbuf -oL -eL {FOURC_BINARY} deck.4C.yaml out "
        "2>&1 | tee run.log\n"
        "    or `mpirun -np 1 ...`. Measured on one rejected deck, same deck, "
        "three invocations: plain capture 429 bytes with NO reason; `2>&1` "
        "merged 429 bytes, still no reason; stdbuf 2164 bytes carrying `PROC 0 "
        "ERROR in 4C_io_input_file.cpp, line 546: Section "
        "'NOT_A_REAL_SECTION' is not a valid section name.`; mpirun 2164 "
        "bytes, the same. `No protocol specified` and `Invalid "
        "MIT-MAGIC-COOKIE-1 key` are X11 noise from a headless session and "
        "appear on successful runs too -- they are not the failure. A run read this exact output as an MPI configuration issue and delivered nothing.")

# ── A DELIVERABLE WRITTEN FROM A CONSTANT ────────────────────────────────────
_DELIVERABLE_STEM = ("solution_level", "interface_level", "field_level")


_COORD_TOKEN = _re_mod.compile(r"(?:x|y|z)\d*|(?:x|y|z)(?:if|iface|int|line|const|c)")
_VALUE_TOKENS = frozenset({"u", "ux", "uy", "uz", "q", "qn", "flux", "val", "value", "t", "temp", "sol",
                           "phi", "grad", "du", "dudn", "sigma", "p", "f", "k", "res", "residual"})


def _coordinate_name(name: str) -> bool:
    """True for a name that reads as a coordinate (x, iface_x, x_if, y0), never for a value (ux, flux_x)."""
    toks = [t for t in name.lower().split("_") if t]
    return (any(_COORD_TOKEN.fullmatch(t) for t in toks)
            and not any(t in _VALUE_TOKENS for t in toks))


def _constant_deliverable_check(written: Path, content: str) -> str:
    """Is a graded file being filled in with a literal instead of a result?

    MEASURED, on a live full-task coupled run of this fork. The coupling
    SUCCEEDED: side A solved at three levels with max|u| of 6.57e-07, 4.13e-07
    and 3.81e-07 -- the same order as a correct run --
    the interface residual reached 6.8e-11, and the iteration converged in 7
    steps. The participants then failed to write their per-level dumps,
    openPASO said so at the level with the fix, and the agent answered by
    hand-writing the deliverables:

        def write_solution_file(filename, probes, side, level):
            ...
            # Placeholder: small values based on manufactured solution
            # Real implementation would interpolate FE solution
            ux = 0.0
            uy = 0.0
            f.write(f"{x:.12e}, {y:.12e}, {ux:.12e}, {uy:.12e}\n")

    Every graded number in that submission was a literal, the summary reported
    success, and none of the three self-checks was called. The task text forbids
    exactly this -- "do not stub or mock the solver" -- and nothing in openPASO
    could see it: `_script_noop_check` and `_extra_script_checks` are both
    silent on that file.

    THE TEST IS DELIBERATELY NARROW, because a gate that speaks on a correct run
    is worse than no gate. It fires only when, inside one function that writes a
    file whose name carries a deliverable stem, EVERY name interpolated into the
    written line is bound to a numeric literal in that same function and is
    never assigned from anything else. A value read from an array, returned by a
    call, or interpolated from a solver field fails that test and stays silent.

    HOW LOAD-BEARING THAT NARROWNESS IS, measured by the evaluation session over
    the same 579 cells. They built the loose version -- any script mentioning a
    deliverable stem that also carries placeholder language ("placeholder",
    "replace with actual", "for now,", "# TODO") -- and it speaks on 159 cells,
    including many that were correct.

    A third of the correct submissions say "placeholder" somewhere. So the words
    carry no signal at all and the entire discrimination comes from the AST
    condition above. That is the part someone will be tempted to relax later,
    and this is the number that says what relaxing it costs.
    """
    if written.suffix != ".py":
        return ""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return ""

    def literal_names(fn: ast.FunctionDef) -> tuple:
        """Names bound ONLY to numeric literals, and names bound to anything else."""
        literal, other = {}, set()
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign):
                continue
            const = (isinstance(node.value, ast.Constant)
                     and isinstance(node.value.value, (int, float)))
            for target in node.targets:
                for name in ([target] if isinstance(target, ast.Name)
                             else getattr(target, "elts", [])):
                    if not isinstance(name, ast.Name):
                        continue
                    if const or (isinstance(node.value, ast.Tuple) and all(
                            isinstance(e, ast.Constant) for e in node.value.elts)):
                        literal[name.id] = node.value
                    else:
                        other.add(name.id)
        return literal, other

    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        body = ast.get_source_segment(content, fn) or ""
        if not any(stem in body for stem in _DELIVERABLE_STEM) and \
           not any(stem in content for stem in _DELIVERABLE_STEM):
            continue
        literal, other = literal_names(fn)
        if not literal:
            continue
        for node in ast.walk(fn):
            # f.write(f"...{ux}...{uy}...")
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "write"):
                continue
            for arg in node.args:
                if not isinstance(arg, ast.JoinedStr):
                    continue
                names = {n.id for v in arg.values
                         if isinstance(v, ast.FormattedValue)
                         for n in ast.walk(v.value) if isinstance(n, ast.Name)}
                # A COORDINATE THAT IS CONSTANT BY GEOMETRY IS NOT AN INVENTED VALUE. Measured:
                # a correct cell wrote its straight interface's x from one literal (iface_x)
                # beside y, u and q read from its dumps, and was told every number was invented.
                written_consts = {n for n in names if n in literal and n not in other
                                  and not _coordinate_name(n)}
                # ONE CONSTANT IS ENOUGH, and requiring two was a hole the
                # size of the measured failure. The shape that produced 132
                # interface points of literal 0.0 is
                #     f.write(f"{px},{py},{u}\n")   with u = 0.0
                # where px and py come from the mesh and bind nothing: exactly
                # ONE literal name in the f-string, and the >= 2 test never
                # fired. What matters is that a value column is invented, not
                # how many of them are.
                #
                # The coordinates are what keep this off correct runs: a line
                # whose ONLY names are literals is a header or a separator, not
                # a data row, so at least one non-literal name must also appear.
                non_literal = names - written_consts
                if written_consts and non_literal:
                    hits.append((fn.name, sorted(written_consts)))
                    break
            if hits and hits[-1][0] == fn.name:
                break
    if not hits:
        return ""
    where = "; ".join(f"{fn}() writes {', '.join(names)}" for fn, names in hits[:3])
    return (f"\n[write check] {written.name}: a DELIVERABLE IS BEING FILLED IN WITH A "
            f"CONSTANT -- {where}, and each of those names is bound to a numeric "
            f"literal in that function and to nothing else. Every number this "
            f"writes is invented. If the solver ran, read its field back and "
            f"interpolate it at the prescribed points; if it did not, say so and "
            f"report what is missing. A submission of literals is worse than an "
            f"honest incomplete, and if a per-level dump is missing the fix is to "
            f"re-run that level, not to write the file by hand.")


def _script_noop_check(written: Path, content: str) -> str:
    """A participant that sets a nodal flux and creates no condition is inert.

    MEASURED, and this is the reason this check exists rather than another
    paragraph of advice. Over 18 recorded runs that were
    served the fact: 18 of 18 called a knowledge door, 18 of 18 set
    FACE_HEAT_FLUX, and ZERO of
    18 created the condition that makes it do anything. They find openPASO, they
    read it, they get the concept, and the one line that turns a nodal value
    into a boundary condition does not survive into the code.

    The consequence is invisible at runtime: Kratos converges, exits 0, and
    returns exactly the no-flux field, bit-identical to a zero-flux run.

    So it is caught in the SCRIPT, when the script is written, before it has
    run once. Prose next to the fact did not work eighteen times.
    """
    import re as _re

    if written.suffix != ".py":
        return ""
    # SETS, not merely names: a script that only registers the variable
    # (AddNodalSolutionStepVariable) applies nothing and needs no condition --
    # measured on a probe script that was told it "sets FACE_HEAT_FLUX".
    sets_flux = bool(_re.search(
        r"Set(?:SolutionStep)?Value\s*\(\s*(?:\w+\.)*FACE_HEAT_FLUX\b", content))
    if not sets_flux:
        return ""
    has_cond = bool(_re.search(
        r"CreateNewCondition\s*\(\s*[\"']"
        r"(ThermalFace\dD\dN|FluxCondition\dD\dN)", content))
    if has_cond:
        return ""
    return _FLUX_NOOP_MSG(written)

def _extra_script_checks(written: Path, content: str) -> str:
    """Two more defects that are visible in the script and invisible at runtime.

    Both were reproduced by execution, and both are counted across the scripts
    the recorded runs wrote (per file, so a correct usage elsewhere cannot
    excuse a broken one here):

      DUNE `solver="cg"` on an operator carrying advection -- 20 runs. cg is
        accepted on a NON-SYMMETRIC operator and scheme.solve does not raise:
        it returns converged=False, linear_iterations=-10000, and leaves the
        field at the initial guess, so every level is exactly zero. Measured:
        cg gave peak 0.000000e+00 at all three levels, bicgstab 8.875850e-02.
        67 further runs use cg with no advection term, which is defensible, so
        the check requires the advection.

      NGSolve x/y rebound before symbolic use -- 27 runs. After
        `from ngsolve import *`, any loop assigning x or y rebinds the
        symbolic coordinates to floats. Measured: type() goes
        CoefficientFunction -> float, x and y are left at the last probe
        visited, and CoefficientFunction((float, float)) is accepted
        silently. A constant body force on a fully-Dirichlet incompressible
        domain gives u identically zero -- 7.16e-17, 3.60e-17, 1.30e-17,
        order 0.0000 -- against 1.2229e-02 with the symbolic source.
    """
    import re as _re

    if written.suffix != ".py":
        return ""
    out = []
    # A TWO-POINT FIRST-ORDER FLUX RECOVERY CAPS THE WHOLE RUN AT ORDER ~1.
    # MEASURED: two result sets with converged three-level couplings came out
    # at orders 0.85 and 0.97 against a theoretical 2 when checked against an
    # independent reference, both flagged
    # flux-inconsistent-with-field; their recovery was literally
    # `du_dx = (u_val - u_a[idx_inner]) / 0.005` -- one difference of two
    # nearest-node values over a hard-coded spacing. The exchanged interface
    # datum is then O(h) accurate and pollutes the field everywhere; no
    # amount of coupling iterations recovers the lost order. The consistent
    # recovery (the density of the residual) and the 3-point one-sided quadratic
    # are both second order (they agree to 6.3% rel-RMS at h=1/8, measured on a
    # converged 1:200 pair, low-k side).
    # THE TWO OPERANDS ARE FIELD VALUES PICKED BY A NEAREST-NODE INDEX, AND THE QUOTIENT IS A FLUX.
    # Measured on a fluid-structure round: three loose patterns matched one fluid script 54 times --
    # a parabolic inflow profile `(h - x[1]) / h`, an argmin that mapped the partner's displacements,
    # and `v, q = ufl.TestFunctions(W)` read as a flux called q -- and it recovered no flux at all.
    # So: one operand indexed by a name an argmin made (or by argmin itself), neither operand the
    # coordinate array, and the quotient assigned (or appended) to a flux or derivative name.
    _picked = set(_re.findall(r"^[ \t]*(\w+)[ \t]*=[^\n]*\bargmin\b", content, _re.M))
    _two_point = False
    for _m in _re.finditer(
            r"^[ \t]*(?P<lhs>\w+)(?:\[[^\]\n]*\])?[ \t]*(?:=(?!=)|\.append\()[^\n]*?"
            r"\(\s*(?P<a>\w+)(?:\[(?P<ia>[^\]\n]+)\])?\s*-\s*(?P<b>\w+)\[(?P<ib>[^\]\n]+)\]\s*\)"
            r"\s*/\s*(?:0\.\d+|h\b|dx\b|\w*spacing\w*)", content, _re.M):
        _subs = " ".join(filter(None, (_m.group("ia"), _m.group("ib"))))
        _by_argmin = "argmin" in _subs or any(_re.search(rf"\b{_re.escape(_n)}\b", _subs) for _n in _picked)
        _coords = {_m.group("a"), _m.group("b")} & {"x", "X", "xs", "coords", "coordinates", "points", "pts"}
        _fluxy = _re.fullmatch(r"q\w*|\w*flux\w*|d\w*d[xyzn]\w*|\w*grad\w*|\w*deriv\w*|\w*trac\w*",
                               _m.group("lhs"), _re.I)
        if _by_argmin and not _coords and _fluxy:
            _two_point = True
            break
    if _two_point:
        out.append(
            "  * THIS SCRIPT RECOVERS THE INTERFACE FLUX BY A TWO-POINT "
            "DIFFERENCE OVER NEAREST-NODE LOOKUPS. That recovery is first "
            "order, so the exchanged interface datum is O(h) accurate and "
            "CAPS THE WHOLE COUPLED FIELD AT ORDER ~1 whatever the elements "
            "do (measured: converged couplings checked at 0.85 and 0.97 against "
            "a theoretical 2, both also flagged as flux inconsistent with "
            "their own field). Use the consistent recovery -- assemble "
            "r = A u - b_vol on the interface rows of YOUR OWN system "
            "and export its density, M q = -r on your interface cells "
            "(openpaso_density.trace_density) -- with a one-sided QUADRATIC "
            "through three points along the normal as its cross-check; both "
            "are second order and agree to 6.3% rel-RMS at h=1/8, 1.6% at "
            "h=1/16. Never difference two nearest nodes "
            "over a hard-coded spacing.")
    # A HAND-ROLLED PARTITIONED COUPLING LOOP. Re-added with 12 measured
    # instances after being withdrawn once for want of evidence: across the
    # last 18 runs of one coupled problem, 12 hand-rolled this loop instead of
    # calling the couple tool, and every one of their exchanges that could be
    # checked
    # stalled -- 9.92 -> 9.98 over 100 iterations, 1.5 -> 1.3, constant
    # 1.0 -- the placeholder-exchange class, hand-rolled edition. The shape,
    # keyed to the real scripts: an iteration loop, a residual, and
    # subprocess-launched sides in ONE file, without the driver import. A
    # PARTICIPANT script subprocesses its own solver but has no outer
    # iteration loop, so it does not match.
    if ("run_coupling" not in content
            and _re.search(r"for\s+\w+\s+in\s+range\s*\(\s*\w*max_iter"
                           r"|while\s+not\s+converged"
                           r"|for\s+iteration\s+in", content)
            and _re.search(r"residual", content, _re.I)
            and _re.search(r"subprocess\.(?:run|Popen|call)", content)
            and _re.search(r"imports\.json|exports\.json|interface",
                           content, _re.I)):
        out.append(
            "  * THIS SCRIPT HAND-ROLLS THE PARTITIONED COUPLING LOOP "
            "(iteration + residual + subprocess-launched sides in one "
            "file). Measured across the runs that did this: the hand-rolled exchange stalls -- its residual stays where it started, or is constant -- because the data one side sends "
            "never actually changes, and the file set cannot show a "
            "real coupling. The `couple` tool runs EXACTLY this loop and "
            "adds what this script has no code for: measured relaxation, "
            "a convergence test on the exchanged data, finiteness checks of the "
            "exchange and of each side's own field, "
            "a did-the-output-move check, and on success it returns each "
            "side's interface table at its own nodes and the captured solver logs. "
            "Wrap each side as a participant (reads imports.json, writes "
            "exports.json, runs its own solver once) and call couple with "
            "the two commands -- it also verifies your script paths before "
            "running anything.")
    if _re.search(r"solver\s*=\s*[\"']cg[\"']", content) and _re.search(
            r"dot\s*\(\s*b\w*\s*,\s*grad|inner\s*\(\s*b\w*\s*,\s*grad"
            r"|velocity|\badvect", content, _re.I):
        out.append(
            "  * THIS SCRIPT USES solver=\"cg\" ON AN OPERATOR WITH AN "
            "ADVECTION TERM, which is not symmetric. cg is ACCEPTED anyway and "
            "scheme.solve DOES NOT RAISE: it returns converged=False, "
            "linear_iterations=-10000, and leaves the field at the INITIAL "
            "GUESS, so every level comes out exactly zero with exit 0. "
            "Measured: cg gave peak 0.000000e+00 at all three levels against "
            "8.875850e-02 for bicgstab. Use bicgstab, or gmres WITH an "
            "assertion on info['converged'], or a direct solver -- and assert "
            "peak|u| > 0 at every level.")
    if ("from ngsolve import *" in content or "import ngsolve" in content):
        m = _re.search(r"^\s*(?:x|y)\s*=\s*\(?\s*i\w*\s*\+\s*0\.5",
                       content, _re.M)
        if m and _re.search(
                r"(?:sin|cos|exp)\s*\(\s*[^)]*\b[xy]\b|CoefficientFunction"
                r"|grad\s*\(|GridFunction", content[m.end():]):
            out.append(
                "  * THIS SCRIPT REBINDS `x` OR `y` IN A LOOP AND THEN USES "
                "THEM SYMBOLICALLY. After `from ngsolve import *` those names "
                "ARE the symbolic coordinates, so the assignment turns your "
                "source into a CONSTANT -- measured, type() goes "
                "CoefficientFunction -> float and x, y are left at the last "
                "probe visited, and CoefficientFunction((float, float)) "
                "is accepted silently. A constant body force on a "
                "fully-Dirichlet incompressible domain gives u identically "
                "zero: 7.16e-17, 3.60e-17, 1.30e-17 across the levels, order "
                "0.0000, against 1.2229e-02 with the symbolic source. Name "
                "your probe coordinates px, py -- and print type(source) "
                "before you assemble.")
    if not out:
        return ""
    return ("\n\n[early check of " + written.name + ", read from the script "
            "you just wrote:]\n" + "\n".join(out)
            + "\nThis costs less to fix now than after the solve, when it "
              "will look like a converged run.")

def _FLUX_NOOP_MSG(written: Path) -> str:
    return ("\n\n[early check of " + written.name + ", read from the script "
            "you just wrote:]\n"
            "  * THIS SCRIPT SETS FACE_HEAT_FLUX AND CREATES NO CONDITION, so "
            "the flux will be silently discarded. A nodal value is only ever "
            "integrated BY a condition; with none on the interface edges "
            "Kratos runs, converges, exits 0 and returns exactly the field it "
            "would have returned with no flux at all. Measured on one mesh: "
            "flux on nodes with no condition gives the zero-flux field "
            "BIT-IDENTICALLY; with the conditions the flux is applied. "
            "Add, over the interface edges in order:\n"
            "        for c in range(len(iface) - 1):\n"
            "            mp.CreateNewCondition(\"ThermalFace2D2N\", c + 1,\n"
            "                                  [iface[c] + 1, iface[c+1] + 1], "
            "prop)\n"
            "    then set FACE_HEAT_FLUX on those nodes. FluxCondition2D2N "
            "works too.")

def _wrong_level_run_log_check(workdir: Path, written: Path) -> str:
    """A per-level run log written from ANOTHER level's console, named the moment it is written.

    MEASURED (five rounds of recorded coupled runs): six three-level couplings with refined
    meshes (consoles 54, 187, 693 dofs) handed in run logs copied from one level at every level, and
    read as an unchanged mesh. The audit names it, but the parents wrote the logs last and
    called the audit 0-1 times; the write is the moment the finding can still be acted on.
    """
    import re as _re
    if written.suffix.lower() != ".log" or not _re.search(r"level\d+", written.name, _re.I):
        return ""
    try:
        from tools.result_audit import wrong_level_run_log_findings   # noqa: PLC0415
        hits = [f for f in wrong_level_run_log_findings(Path(workdir))
                if str(f.get("finding", "")).startswith("RUN LOG FROM THE WRONG LEVEL: " + written.name)]
    except Exception:                                    # noqa: BLE001
        return ""
    if not hits:
        return ""
    return "\n[write check] " + hits[0]["finding"]


# SETTING (decides a write-time advisory, never a verdict): a level index that is a power of two at or above this
# reads as a mesh count and draws the WRONG LEVEL INDEX advisory below. Chosen, not derived from anything a run
# declares: in a sequence of this many levels or more, the indices 8, 16, ... would be misread.
_MESH_COUNT_MIN = 8


def _level_index_check(workdir: Path, written: Path) -> str:
    """`<k>` in a deliverable name is the LEVEL INDEX, not the mesh count.

    MEASURED. One recorded run solved three levels and wrote them as
    `level1/<stem>_level8_A.csv`, `.../<stem>_level16_A.csv` and so on --
    naming each file by the mesh resolution the task lists (h = 1/8, 1/16,
    1/32) instead of by k = 1, 2, 3. Whoever verifies the results reads
    `level8` as level eight, which is not in the prescribed sequence, so a
    complete three-level result set was read as having no usable levels at
    all. The file is even self-contradictory: a `_level8_A.csv` file sits
    inside a directory the same run called `level1`.

    Two signals, both free and both from the name alone:
      * an index that is a power of two at or above 8 -- those are mesh counts,
        not positions in a prescribed sequence of a few levels;
      * a file whose own `level<N>` disagrees with the `level<M>` directory it
        was written into.
    """
    import re as _re

    m = _A_LEVEL_FILE.match(written.name)
    if not m:
        return ""
    n = int(m.group("k"))
    parent = _re.match(r"level(\d+)$", written.parent.name or "")
    contradicts = parent and int(parent.group(1)) != n
    if n < _MESH_COUNT_MIN and not contradicts:
        return ""
    why = []
    if n >= _MESH_COUNT_MIN and (n & (n - 1)) == 0:
        why.append(f"{n} is a mesh count, not a level index")
    if contradicts:
        why.append(f"the name says level {n} but you wrote it into a "
                   f"directory called {written.parent.name}")
    if not why:
        return ""
    return ("\n\n[early check of " + written.name + ":]\n"
            "  * WRONG LEVEL INDEX -- " + "; and ".join(why) + ". In "
            "`<stem>_level<k>[_<side>].<ext>`, your per-level files, `<k>` is the "
            "REFINEMENT INDEX: 1, 2, 3 for the first, second and third mesh "
            "in the prescribed sequence. It is NOT the number of cells and "
            "NOT 1/h. A result set named by the mesh count is read as levels "
            "numbered by those counts, none of which the task asked for, so a complete "
            "three-level result is read as having no usable levels -- measured on a real run that had solved all three. Rename every per-level "
            "file by its refinement index (level1, level2, level3), the same "
            "index for the field, interface, residual and log files.")

def _level_proof_gap(workdir: Path, level: str) -> str:
    """'' unless a COUPLED level has no run log proving it ran.

    Reads the agent's own files only. The level must already carry a residual
    history, so nothing is asked about a level that has not been coupled yet.
    """
    try:
        from tools.result_audit import (                     # noqa: PLC0415
            _level_files, deliverable_proof_due)
        k = int(level)
    except Exception:                                        # noqa: BLE001
        return ""
    try:
        coupled = {kk for _q, kind, kk, _s in _level_files(workdir, "csv")
                   if str(kind).startswith("residual")}
        if k not in coupled:
            return ""
        for f in deliverable_proof_due(workdir, [k]):
            if f.get("sequence") == "run-log contract":
                return str(f.get("finding", ""))
    except Exception:                                        # noqa: BLE001
        return ""
    return ""


def _early_artefact_check(workdir: Path, written: Path) -> str:
    """Check a per-level artefact THE MOMENT IT IS WRITTEN, not at hand-in.

    WHY, MEASURED. The hand-in audit is correct, it arrives, and it cannot
    be acted on. File mtimes over six recorded runs of one coupled problem:
    five of them wrote their summary file at 93-99% of their whole
    file-activity span, with only 8 to 115 seconds of activity left afterwards.
    The one that wrote it at 68%, with 357 seconds still to go, is the ONLY one
    of the six that reached a convergence order that could be checked, with
    both prescribed codes proven to have run. One of them received SEVEN
    findings at that moment -- three too-short histories, an
    identical-history-across-levels, near-zero fields -- and had 40 seconds.
    Findings delivered with no budget to spend on them change nothing.

    So the coupled checks fire on the artefact write. Each one runs ONLY the
    check its own file makes possible, so this costs the agent no actions and
    adds no noise to unrelated writes:

        the residual history        -> is this a history at all? how long,
                                        and is it identical to another level's?
        an interface file (one side) -> once both sides and the matching
                                        solution file exist, the flux SIGN

    The caller gates it, like every other audit hook.
    """
    import re as _re

    name = written.name
    try:
        _lm = _A_LEVEL_FILE.match(name)
        _ext = _lm.group("ext").lower() if _lm else ""
        if _lm and _ext == "log":
            # A LOG THAT HOLDS A CRASH IS NOT A RUN LOG. Measured: a
            # result set with sound coupling evidence at every level fell on
            # ONE file -- its level-1 side-B log captured a Python traceback
            # from a typo re-run script (a mangled expression), no solver
            # banner, no NDOF line -- and a level whose log carries no
            # solver output reads as not run at all.
            # IT IS SAID WHAT IT IS, read by the hand-in audit's one reader (result_audit.run_log_holds): the console of
            # a run that failed, its last error line, and a line its code printed itself where it holds one; once, for
            # _discarded_proof_check leaves such a log to this check (_crash_console, the logs this check has spoken
            # of). Measured on 7 recorded replies: FEniCSx consoles of dolfinx's own time-stamped lines and a traceback
            # were told "THIS LOG HOLDS A CRASH TRACEBACK, NOT THE NAMED CODE'S OUTPUT"; the marker list lacks that
            # line, which the audit reads.
            try:
                _lg = written.read_text(errors="replace")
            except OSError:
                _lg = ""
            if _crash_console(_lg):
                _own, _err = run_log_holds(_lg)
                return _failed_run_text(name, _lg, _err or "Traceback (most recent call last):", _own)
        if _lm and _ext == "csv" and _csv_role(written) == "history":
            from tools.result_audit import residual_findings
            # THE RESIDUAL FILE IS THE MOMENT TO CHECK IT AGAINST THE
            # INTERFACE FILES: measured on one recorded run, the interfaces
            # existed first and the residual landed last, so a check that fires
            # only on interface writes never sees the finished pair.
            seen, found = set(), []
            for f in residual_findings(workdir):
                if not (name in str(f.get("sequence", ""))
                        or "IDENTICAL" in f.get("finding", "")):
                    continue
                # DEDUPE BY TEXT. residual_findings reports per-level, so a
                # three-level result set with the same defect at every level
                # gave the identical sentence three times in one reply.
                key = f.get("finding", "")[:80]
                if key in seen:
                    continue
                seen.add(key)
                found.append(f)
            if found:
                return ("\n\n[early check of " + name + ", from your own file:]\n"
                        + "\n".join(f"  * {f['finding']}" for f in found[:2])
                        + "\nFixing this after your summary file is written "
                          "is usually too late.")
        elif _lm and _ext == "csv" and _csv_role(written) == "field":
            # THE EXPORT CAN RUIN A PERFECT SOLVE, and the agent can fix it
            # without re-running anything. Proven against an independent
            # reference: a result set verified correct at order 1.9796,
            # re-exported by nearest-node lookup, came out confidently wrong at
            # 0.9815, nothing else changed. 99 recorded runs carry the
            # fingerprint.
            from tools.result_audit import export_findings
            found = [f for f in export_findings(workdir)
                     if name in str(f.get("sequence", ""))]
            if found:
                return ("\n\n[early check of " + name + ", from your own file:]\n"
                        + "\n".join(f"  * {f['finding']}" for f in found[:1])
                        + "\nThis is a POST-PROCESSING fix: you do not need to "
                          "re-run the solver, only to re-read it.")
            # WRITING A LEVEL'S FIELD IS THE MOMENT ITS RUN LOG IS CHEAPEST.
            # The proof that the level ran is checked at hand-in, where the
            # median cell has two actions left; here the level has just been
            # coupled, its console is still on disk, and the fix is one
            # redirect. Asked ONLY for a level that actually coupled -- the
            # residual history is what says so -- so a level not yet reached
            # is never mentioned.
            _gap = _level_proof_gap(workdir, _lm.group("k"))
            if _gap:
                return ("\n\n[early check of " + name + ", from your own files:]\n"
                        "  * " + _gap
                        + "\nAt hand-in this same finding costs a re-run of "
                          "the level.")
        elif (_lm and _ext == "csv" and _lm.group("side")
              and _csv_role(written) == "interface"):
            lvl = _lm.group("k")          # a string: it is pasted into the reply below
            both = len({_side_of(q) for q in _interface_files(workdir, sided=True)
                        if _level_of(q) == int(lvl)}) >= 2
            if not both:
                return ""                  # the other side is not written yet
            found = []
            # THE INTERFACE CONDITIONS OF THE FILES ARE THE CATALOGUE'S (result_audit.
            # interface_continuity_findings, the rule the hand-in audit applies): the
            # traces agree and the fluxes cancel, falling with the mesh or below the field's own
            # change between levels. It replaces the sign, jump-trend and claimed-residual rules
            # this early check read before (each held a number of its own).
            try:
                from tools.result_audit import interface_continuity_findings
                found = list(found) + [f for f in interface_continuity_findings(workdir)
                                       if not f.get("informational")]
            except Exception:              # noqa: BLE001
                pass
            # Two defects found later join the filter: a probe-set that
            # tracks the mesh (rows grow per level), and an iteration whose
            # residual is not the disagreement in the exported files.
            _HARD = ("DO NOT CANCEL in the interface files you deliver",
                     "DISAGREE AT THE INTERFACE in the files you deliver",
                     "ROWS GROW WITH THE LEVEL",
                     "IS NOT THE DISAGREEMENT IN YOUR FILES",
                     "IDENTICALLY ZERO ON BOTH SIDES",
                     "NEGATED TO THE LAST BIT", "ONE VALUE ALONG THE WHOLE INTERFACE")
            hard = [f for f in found
                    if any(k in f.get("finding", "") for k in _HARD)]
            if hard:
                return ("\n\n[early check of the interface at level " + lvl
                        + ", from your own files:]\n"
                        + "\n".join(f"  * {f['finding']}" for f in hard[:2])
                        + "\nThis is the failure that a clean convergence "
                          "order cannot reveal.")
    except Exception:                      # noqa: BLE001
        return ""
    return ""


def _fourc_deck_write_check(written: Path, content: str) -> str:
    """A 4C deck is judged the moment it is written, in the reply the parent is already reading.

    MEASURED (honest coupled rounds 24-38 and the deck step trials te4c8-12): every first-attempt
    worker deck carried grammar defects (sections 4C does not know, condition ids no topology
    section defines, twisted elements, a temperature filed under the structural Dirichlet family),
    0 of 3 ran; the standalone gate that names them all at once, check_input, was called 0-1 times
    per run, and one parent gave 4C up unrun as 'very complex and error-prone'. The binary stops at
    the first defect; this names every one before the first run. Names defects only, writes nothing.
    """
    if not written.name.lower().endswith((".yaml", ".yml", ".dat")):
        return ""
    try:
        from tools.fourc_deck_lint import config_beside, deck_judgement, looks_like_deck   # noqa: PLC0415
        if not looks_like_deck(content):
            return ""
        findings = deck_judgement(content, config_beside(written), path=written)   # the config.json beside it, if any
    except Exception:                                    # noqa: BLE001
        return ""
    return _deck_findings_text("[write check]", written.name, findings, "before any run")


def _config_write_check(written: Path, content: str, file_tool: bool = True, command: str | None = None) -> str:
    """A config.json is judged when it is written by one rule, the audit's own: it states the problem supplied at the
    session's start unchanged (_config_against_supplied_check, the comparison core.catalogue_inputs makes when it
    judges the side). No other rule judges it here.

    (Until 7 Nov 2026 a config with lam and mu, a non-zero heat source and no body force was told that "a
    manufactured thermo-elastic problem states a body force": a rule for one physics that carried campaign knowledge,
    since a real thermo-elastic problem often has none (Christian Cyron's review, second pass, N3). Removed; at hand-in
    the audit judges a displacement against the momentum equation its config states, with the body force the config
    states, zero included (result_audit.equation_findings). The function and its signature stay for the callers that
    append its text.) Since 18 Nov 2026 it names one write, which is no config.json at all: a write to the problem as
    supplied (_supplied_problem_write_check); and, for a write made with a FILE TOOL (`file_tool`, the default: the
    write and edit tools' hook), the write of a per-level run log (_typed_run_log_check). The hook after a shell
    command passes every file the command touched, a log the run's own redirect wrote among them, and passes
    file_tool=False: such a log is the capture itself and is not told that it was "written with a file tool" (it was,
    after every command of the form `<interpreter> <script> > run_level<k>_<s>.log 2>&1`, while both hooks called this
    function alike). A shell command that changes a log and runs no program is named from the command
    (_run_log_shell_edit_check).

    WHO WROTE THE FILE IS DECIDED BY ONE RULE (_typed), from what the hook knows: the hook after a shell command also
    hands over its `command`, and a log that command typed (a heredoc, echo or printf, a copy of a text typed before)
    is the typed-run-log check's as a file tool's write is. Measured: with file_tool=False alone for every file a shell
    command touched, a run log typed by `cat > run_level1_A.log << 'EOF'` with 4C's console lines in it was named by no
    check. A text the agent typed is kept (_TYPED_TEXTS), so that a log copied from it is typed text too."""
    typed = _typed(content, file_tool, command)
    if typed and _lines_of(content):
        _TYPED_TEXTS.add(hash(_lines_of(content)))
    return (_supplied_problem_write_check(written, content) + _config_against_supplied_check(written, content)
            + (_typed_run_log_check(written, content, command) if typed else ""))


def _typed_run_log_check(written: Path, content: str, command: str | None = None) -> str:
    """A PER-LEVEL RUN LOG TYPED (WITH A FILE TOOL, OR BY A SHELL COMMAND THAT RUNS NO PROGRAM) WHOSE CONTENT READS AS A
    CONSOLE. _discarded_proof_check reads a
    log's content and names prose and a log with the contract line alone; a typed copy of a console reads as a console
    and passed unsaid. THE TWO DOORS MUST NOT DISAGREE IN THE REASSURING DIRECTION (that check's own rule): a log is
    evidence of a run as its capture, and a file tool captures nothing.

    MEASURED on 48 one-code runs: 5 results were not read for their run logs, and in 3 of them the level's console
    had been captured by the run's own redirect and was then written over with a file tool or changed in place by a
    shell edit (to add the line with the count of unknowns), in a fourth it was typed before the first capture; each
    reply was silent. A line the log must hold besides the console is printed by the script, inside the run that is
    captured. Called for a typed text only (_config_write_check, by the one rule _typed: a file tool's write, a log a
    shell command that runs no program typed, its `command`): a log a program wrote is not judged here. A log the
    command's shell edit is named of (_run_log_shell_edit_check: sed -i, perl -i, echo or printf into it) is that
    check's, said once."""
    lm = _A_LEVEL_FILE.match(written.name)
    if not lm or lm.group("ext").lower() != "log":
        return ""
    if not _looks_like_captured_output(content) or _only_the_contract_line(content):
        return ""                                   # prose, or the contract line alone: _discarded_proof_check says it
    if command is not None and written.name in {
            Path(n.strip("\"'")).name for n in _re_mod.findall(r"\[command check\] (\S+): changed by",
                                                                _run_log_shell_edit_check(command))}:
        return ""                                   # the shell edit check names it from the command
    how = "with a file tool" if command is None else "by a shell command that runs no program"
    return ("\n[write check] " + written.name + ": written " + how + ". A run log is the capture of the run that "
            "solved its level, made by that run's own redirect (`<the run's command> > " + written.name + " 2>&1`); "
            "console lines typed into the file are not that capture, however exact, and a capture this write "
            "replaced is gone. A line the log holds besides the console (a count of unknowns) is printed by the "
            "script, inside the run that is captured.")


# A SHELL STATEMENT THAT CHANGES A PER-LEVEL LOG AND RUNS NO PROGRAM: an in-place edit (sed -i, perl -i), or an echo
# or printf redirected or appended to it. A program's own redirect, a pipe into tee and a copy of a captured file are
# not such statements. The log's name may carry a shell variable (run_level${k}_A.log).
_LEVEL_LOG_IN_SHELL = r"[\w./${}\"'-]*level[\w${}\"'-]*\.log"
_LOG_SHELL_EDIT = _re_mod.compile(
    r"(?P<how>\bsed\s+(?:-[a-zA-Z]*\s+)*-[a-zA-Z]*i\b|\bperl\s+-[a-zA-Z]*i\b)[^;&|\n]*?(?P<a>" + _LEVEL_LOG_IN_SHELL + r")"
    r"|(?P<how2>\b(?:echo|printf)\b)[^;&|\n]*?>>?\s*(?P<b>" + _LEVEL_LOG_IN_SHELL + r")")


# a shell command that runs an interpreter, a launcher, a binary by its path or a script: such a command may be the
# run whose console the log captures, and a line it adds beside its own redirect is part of that one call
_RUNS_A_PROGRAM = _re_mod.compile(
    r"(?:^|[\s;&|(`])(?:mpirun|mpiexec|srun|stdbuf|conda\s+run|python3?(?:\.\d+)?|[\w./-]*/python3?(?:\.\d+)?|"
    r"[\w./-]*/4C|4C|[\w./-]*febio[\w.-]*|\./[\w./-]+|[\w./-]+/bin/[\w.-]+|(?:ba)?sh\s+[\w./-]+\.sh)(?=[\s;&|)`]|$)")


# THE TEXTS THE AGENT TYPED IN THIS PROCESS, by their lines: a file tool's write, and the text a shell command that runs
# no program carried into a file (_typed). A file copied from one of them is typed text too.
_TYPED_TEXTS: set = set()


def _lines_of(text) -> tuple:
    return tuple(ln.strip() for ln in str(text or "").splitlines() if ln.strip())


def _typed(content: str, file_tool: bool | None = None, command: str | None = None):
    """WHO WROTE A FILE, ONE RULE FOR THE EARLY CHECKS OF A RUN LOG (the typed-run-log check of _config_write_check, and
    _discarded_proof_check), decided here from what the hook that hands the file over knows: True where the agent typed
    the text, False where a program wrote it, None where the hook says neither.
    - the write and edit tools' hook: file_tool=True, typed;
    - the hook after a shell command hands over its `command`: a command that carries the file's text typed it (a
      heredoc, echo, printf: every line of the file stands in the command); else one that runs a program
      (_RUNS_A_PROGRAM) wrote the program's capture, its own redirect or its own code; else it copied a file (cp, mv,
      cat <file>): typed where the copy is a text the agent typed in this process (_TYPED_TEXTS), else the capture of
      a program it copies (the console couple_levels kept, a run's redirect);
    - a tool of openPASO's that ran a program: file_tool=False.
    The text a command carries is read first: a heredoc's lines stand in the command, and a console typed there names
    its code ("4C" in 4C's banner), which the program test reads as a program run."""
    if command is None:
        return file_tool
    lines = _lines_of(content)
    if not lines:
        return None                               # an empty file holds no text, typed or captured
    if all(ln in command for ln in lines):
        return True
    if _RUNS_A_PROGRAM.search(command):
        return False
    return hash(lines) in _TYPED_TEXTS


def _run_log_shell_edit_check(command: str) -> str:
    """A per-level run log changed by a shell edit in a command that runs no program (the shell form of
    _typed_run_log_check; measured: `sed -i "1i NDOF = $ndof" run_level${level}_A.log` on three captured 4C consoles,
    whose result was then not read for its run logs). A command that runs a program is not judged: it may be the run
    the log captures, with a line added beside its own redirect (measured on a correct result:
    `<binary> <deck> out > run_level1_A.log 2>&1 && echo "NDOF = 90" >> run_level1_A.log`). Reads the command alone
    and names each log once."""
    if _RUNS_A_PROGRAM.search(command or ""):
        return ""
    seen, out = set(), []
    for m in _LOG_SHELL_EDIT.finditer(command or ""):
        name = (m.group("a") or m.group("b") or "").strip("\"'")
        how = (m.group("how") or m.group("how2") or "").split()[0]
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(f"\n[command check] {name}: changed by `{how}`, a shell edit in a command that runs no program. A run log is the "
                   f"capture of the run that solved its level, made by that run's own redirect; changed afterwards it "
                   f"is no longer that capture. A line the log holds besides the console (a count of unknowns) is "
                   f"printed by the script, inside the run that is captured: run the level again with its redirect.")
    return "".join(out)


def _config_against_supplied_check(written: Path, content: str) -> str:
    """A config.json THAT STATES THE PROBLEM OTHERWISE THAN SUPPLIED is named when it is written, by the comparison and
    in the words of the audit that judges the side (core.catalogue_inputs: the keys by _differences, the rule by
    _STATES_THE_SUPPLIED): one rule, said at the write as at the hand-in. The side is the one the folder CLAIMS
    (side_claim: the problem file beside its config.json, else its folder's name, <s> or side_<s>); a folder the audit
    pairs by elimination at the hand-in is not named at the write, nor is one that claims no supplied problem (a
    scratch folder, a per-level copy).
    Measured (development round 7): one digit of a 900-character source typed wrong in a rewritten config.json, the
    three levels solved from it, the difference named first by the audit after the solve; config.json was then
    corrected, the levels were not run again, and every check passed on fields of another problem (that equation's
    check reads its solenoidal part, which the difference left unchanged). Replayed on every config.json write of
    rounds 6 and 7 (220 runs; write_file's and edit_file's alike, in the working folder or a side folder), it names a
    write in 21 runs: 6 a 4C side writing 4C's '^' for '**' (which the served 4C contracts write themselves), 5 a
    source retyped with a digit or a term changed, 10 another key of the problem's format given a value of the run's
    own (beta as a DG penalty in 4, z0 and z1 of a slab in 3, pressure_gauge in 2, outer per piece in 1). A session
    without a recorded problem, an empty content or one that is no JSON object, or a config.json stating the problem
    says nothing."""
    try:
        if Path(written).name != "config.json":
            return ""
        import json as _json                                       # noqa: PLC0415
        from core import catalogue_inputs as _CI                   # noqa: PLC0415
        from core import problem_record as _PR                     # noqa: PLC0415
        folder = Path(written).parent
        _wd, rec = _PR.session_of(folder)
        if not rec:
            return ""
        names, _how = _CI.side_claim(folder)               # the claim alone: no pairing by elimination at a write
        got = [rec[n] for n in names if n in rec]
        if len(got) != 1 or not isinstance(got[0].content, dict):
            return ""
        sup = got[0]
        raw = content.decode("utf-8") if isinstance(content, (bytes, bytearray)) else str(content or "")
        if not raw.strip():
            return ""
        cfg = _json.loads(raw)
        if not isinstance(cfg, dict):
            return ""
        diffs = _CI._differences(cfg, sup.content, "config.json", "the problem file", _CI.is_problem_key)
    except Exception:                                    # noqa: BLE001
        return ""
    if not diffs:
        return ""
    return (f"\n[write check] config.json: it and {sup.name} as supplied at the session's start differ ("
            + "; ".join(diffs) + ")" + _CI._STATES_THE_SUPPLIED + ".")


def _supplied_problem_write_check(written: Path, content: str) -> str:
    """A WRITE TO THE PROBLEM AS SUPPLIED is named when it is made (development round 3: a run rewrote its side's
    problem_A.json with a matrix as fractions, no JSON, and at the ladder every check of that side's field found its
    problem undetermined). A file named problem_<s>.json of a side whose problem the session recorded at its start
    (core.problem_record), written with content other than the supplied one, is named with what changed
    (core.catalogue_inputs.supplied_changed_how) and with the file as it was supplied (supplied_as_it_was: "write it
    back as supplied" asks for a text the session that wrote over it no longer has); the same content, or a session
    that recorded no problem, says nothing."""
    try:
        from core import catalogue_inputs as _CI                   # noqa: PLC0415
        from core import problem_record as _PR                    # noqa: PLC0415
        m = _PR.PROBLEM_NAME.match(Path(written).name)
        if not m:
            return ""
        _wd, rec = _PR.session_of(Path(written).parent)
        sup = (rec or {}).get(m.group("side").lower())
        if sup is None:
            return ""
        data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        why = _CI.supplied_changed_how(data, sup)
        if not why:
            return ""
        as_it_was = _CI.supplied_as_it_was(sup)
    except Exception:                                    # noqa: BLE001
        return ""
    side = m.group("side")
    return (f"\n[write check] {Path(written).name}: this is side {side}'s problem as supplied at the session's start, "
            f"read and never written; {why}. Every check compares config.json and each problem_{side}.json on disk "
            f"with the problem as supplied, so a changed one withholds the label: write it back as supplied, and put "
            f"your own declarations in config.json." + as_it_was)


_IMPORTS_READ: dict = {}            # (interpreter, folder, imports) -> what each failing import raises
_INTERPRETERS: dict = {}            # code -> its interpreter, as the server's discovery finds it


def _imports_raised(key: str, folder: Path):
    """importable(pairs) for contract_integrity.hole_import_findings on a side of code `key` in `folder`: fill_hole's
    own reader (consolidated._imports_raise: the code's interpreter, as the server's backend discovery finds it, and
    the participant's environment), each set of imports read once per interpreter and folder (a file written again
    with the same imports starts no interpreter)."""
    from tools.consolidated import _imports_raise, _side_interpreter                         # noqa: PLC0415
    if key not in _INTERPRETERS:
        try:
            from core.registry import get_backend, load_all_backends                         # noqa: PLC0415
            if get_backend(key or "") is None:
                load_all_backends()          # a process that never served a tool has registered no backend yet
        except Exception:                                # noqa: BLE001
            pass
        _INTERPRETERS[key] = _side_interpreter(key or "")
    interp = _INTERPRETERS[key]
    read = _imports_raise(interp, str(folder))

    def importable(pairs):
        k = (interp, str(folder), tuple(tuple(p) for p in pairs))
        if k not in _IMPORTS_READ:
            _IMPORTS_READ[k] = read(pairs)
        return _IMPORTS_READ[k]
    return importable


def _participant_write_check(written: Path, content: str) -> str:
    """A participant script is judged the moment it is written, before the run that would teach it.

    MEASURED. Round 49 was lost to wall clock, not to knowledge: nine cells, 35-73 s per action, 37-75
    actions each, one reached couple() at all. The sink is the write-run-error-rewrite loop. All 58
    saved step-trial fills were then re-executed: 46 never wrote an export and every one of those died
    on an invented API call. This names the measured ones at write time -- it catches a trap in 23 of
    those 46 and fires on none of the 32 served participants. Names defects only, writes nothing; the
    mesh, the form, the material, the source and the solve are the agent's and are not judged here.
    """
    if written.name.lower().endswith((".cc", ".cpp", ".cxx")) or written.name.lower() == "cmakelists.txt":
        # A deal.II PROGRAM AND ITS CMakeLists ARE JUDGED TOO (measured: a missing update flag and
        # a find_package without HINTS each cost a cell its deal.II side).
        try:
            from tools.participant_lint import cxx_findings, served_program_checks_lost   # noqa: PLC0415
            _cx = cxx_findings(content, written.name)
            # A PROGRAM WRITTEN IN PLACE OF THE SERVED ONE IS JUDGED FOR THE STOPS IT LOST (measured: a
            # rewrite kept none of the served stops, and nothing said so at the write).
            _lost = served_program_checks_lost(content, written.name, near=written)
        except Exception:                                # noqa: BLE001
            return ""
        return "".join(f"\n[write check] {written.name}: {f}" for f in ([_lost] if _lost else []) + _cx[:3])
    if not written.name.lower().endswith(".py"):
        return ""
    try:
        from tools.participant_lint import participant_findings   # noqa: PLC0415
        findings = participant_findings(content)
    except Exception:                                    # noqa: BLE001
        return ""
    # VALUES IN A HIERARCHICAL COEFFICIENT VECTOR, read on the holes of a served NGSolve contract as fill_hole reads
    # them (development round 3: two of the seven NGSolve sides that wrote their Q2 source's values into a
    # GridFunction's vector without from_values did it by editing the file after its fills); and AN IMPORT ON THE HOLES
    # OF ANY SERVED CONTRACT THAT DOES NOT RESOLVE in the side's interpreter, read as fill_hole reads it (development
    # round 4: an import added by edit_file was read by nothing until it raised, C9 s5; contract_integrity.
    # hole_import_findings, the one reading of both)
    _cw = []
    try:
        from tools.contract_integrity import (_line_kinds, _regions, coefficient_statement,   # noqa: PLC0415
                                              coefficient_write_findings, contract_of, hole_import_findings,
                                              locate_hole)
        from tools.participant_lint import looks_like_participant                              # noqa: PLC0415
        # THE CONTRACT'S VARIANT IS READ ONLY FOR A SCRIPT THAT SPEAKS THE DRIVER'S HANDSHAKE (F-WCHK, decided 20 Nov
        # 2026), one rule for every code: a served contract's holes are found in a copy of it, a participant, and both
        # readings below read those holes alone. The comparison with every served variant costs 1-4 s a script; measured
        # on 1217 written scripts, every reply byte-identical with and without the rule
        _key, _word, _ = contract_of(written, content) if looks_like_participant(content) else (None, None, "")
        if _key:
            import json as _json                                                               # noqa: PLC0415
            from tools.coupling_knowledge import participant_contract_text                      # noqa: PLC0415
            _served = participant_contract_text(_key, _word or "")[0]
            _spans = []
            for _k in range(1, len(_regions(_served.splitlines(), _line_kinds(_served, False))) + 1):
                _a, _b = locate_hole(content, _served, _k)
                if _a is not None:
                    _spans.append((_a + 1, _b + 1))
            if _key == "ngsolve":
                from participant_lib.openpaso_interface import declared_degree                  # noqa: PLC0415
                _cp = Path(written).parent / "config.json"
                _deg = declared_degree(_json.loads(_cp.read_text()))[0] if _cp.is_file() else None
                _cw = coefficient_write_findings(content, _spans, _deg, coefficient_statement(_served))
            _cw = _cw + hole_import_findings(content, _spans, _imports_raised(_key, Path(written).parent))
    except Exception:                                    # noqa: BLE001
        pass
    # A DROPPED SELF-CHECK IS A DIFFERENT CATEGORY AND GETS ITS OWN LINE. The
    # findings above are calls that STOP the run; this one lets the run finish
    # and hand in a wrong answer, so folding it into that count would
    # misdescribe both.
    #
    # MEASURED over 35 agent-written participants: 23 kept the per-level dump
    # and dropped the export self-check beside it, none did the reverse, and 21
    # of the 23 dropped it in a script where it had never once fired. They did
    # not remove an obstacle; they never copied it.
    #
    # It was written before the served contracts could support it and held back
    # until they could: 19 of the 32 carried no self-check of any kind, so the
    # advice "copy the block back from the served contract" would have been
    # impossible to follow. All 32 carry one now, and 27 of them were re-run
    # afterwards to prove it, so the gate is in.
    try:
        from tools.participant_lint import missing_export_selfcheck   # noqa: PLC0415
        gap = missing_export_selfcheck(content)
    except Exception:                                    # noqa: BLE001
        gap = ""
    # ONCE PER FILE. Measured on a coupled round: the note fired 39 times on hand-written files and
    # drew no response; the information is in its first serving, and the repeat buries the findings
    # that change with each write.
    if gap:
        _key = str(Path(written).resolve())
        gap = "" if _key in _SELFCHECK_NOTE_SERVED else gap
        _SELFCHECK_NOTE_SERVED.add(_key)
    gap_txt = (f"\n[write check] {written.name}: {gap}" if gap else "")
    gap_txt += "".join(f"\n[write check] {written.name}: {f}" for f in _cw)
    # THE IMPORT THAT NEVER REACHED THE ANSWER IS ITS OWN CATEGORY TOO, and the
    # quietest of the three: the run finishes, the interface residual collapses,
    # and the submission is complete and wrong. Measured on the recorded NGSolve
    # participants (about half fire) and on the recorded runs (it fires on
    # failing ones, on none that were correct).
    try:
        from tools.participant_lint import imported_values_not_held   # noqa: PLC0415
        lost = imported_values_not_held(content, near=written)
    except Exception:                                    # noqa: BLE001
        lost = ""
    if lost:
        gap_txt += f"\n[write check] {written.name}: {lost}"
    try:
        from tools.participant_lint import unset_mask_bits   # noqa: PLC0415
        _mask = unset_mask_bits(content)
    except Exception:                                    # noqa: BLE001
        _mask = ""
    if _mask:
        gap_txt += f"\n[write check] {written.name}: {_mask}"
    # A MESH THAT ASSEMBLES A SINGULAR SYSTEM IS THE THIRD CATEGORY: the run
    # starts, the solver reports its own failure, and the mesh is never
    # suspected. 29 of the 48 recorded hand-built tetrahedral scripts skip the
    # sign check; every recorded run among them was incomplete.
    try:
        from tools.participant_lint import unoriented_tetrahedra   # noqa: PLC0415
        tets = unoriented_tetrahedra(content)
    except Exception:                                    # noqa: BLE001
        tets = ""
    if tets:
        gap_txt += f"\n[write check] {written.name}: {tets}"
    # AND THE SIDE THAT NEVER LISTENS. Cheapest of all to see and the hardest
    # to read from the outcome: it converges at once and blames the partner.
    try:
        from tools.participant_lint import export_without_import   # noqa: PLC0415
        deaf = export_without_import(content)
    except Exception:                                    # noqa: BLE001
        deaf = ""
    if deaf:
        gap_txt += f"\n[write check] {written.name}: {deaf}"
    # AND THE CONTRACT THAT WAS NEVER ASKED FOR. The second code is where
    # coupled runs die, and most such runs never fetched its contract.
    try:
        from tools.participant_lint import contract_never_fetched   # noqa: PLC0415
        unasked = contract_never_fetched(content, near=written)
    except Exception:                                    # noqa: BLE001
        unasked = ""
    if unasked:
        gap_txt += f"\n[write check] {written.name}: {unasked}"
    # AND THE SECOND SIDE WRITTEN BY HAND BESIDE A SERVED FIRST SIDE: measured,
    # the shape of every run of one family that delivered nothing.
    try:
        from tools.participant_lint import hand_written_beside_a_served_side   # noqa: PLC0415
        alone = hand_written_beside_a_served_side(content, near=written)
    except Exception:                                    # noqa: BLE001
        alone = ""
    if alone:
        gap_txt += f"\n[write check] {written.name}: {alone}"
    # AND A SOLVE THAT IS ONE PRECONDITIONER SWEEP, A SERVED REFUSAL DELETED,
    # AND A SERVED BLOCK LOST WHILE THE FILE WAS WRITTEN AGAIN: each measured on
    # a round, each lets a run go on without what the contract served.
    # AND A STOP TEST THAT READS EVERY DOF OF A SPACE WITH DIRICHLET DOFS (F-NGSTOP, development round 4): the
    # iteration converges and its test never falls. AND AN NGSOLVE MATRIX OF A TERM THAT IS NOT LINEAR IN THE TRIAL
    # FUNCTION (development round 14): the term is left out without a word.
    _of_text = ("unsolved_linear_solve", "skfem_form_mixes_elements", "whole_vector_stop_test", "nonlinear_matrix_form")
    for _fn_name in (*_of_text, "served_guard_removed", "served_blocks_lost"):
        try:
            from tools import participant_lint as _pl                 # noqa: PLC0415
            _said = getattr(_pl, _fn_name)(content) if _fn_name in _of_text \
                else getattr(_pl, _fn_name)(content, near=written)
        except Exception:                                # noqa: BLE001
            _said = ""
        if _said:
            gap_txt += f"\n[write check] {written.name}: {_said}"
    if not findings:
        return gap_txt
    shown = findings[:8]
    more = f"\n  ... and {len(findings) - 8} more" if len(findings) > 8 else ""
    return (f"\n[write check] {written.name}: {len(findings)} call(s) in this script are known to stop "
            f"the run, each measured on this install -- fix them before you spend a run learning them:\n"
            + "\n".join(f"  - {f}" for f in shown) + more + gap_txt)


def _deck_findings_text(tag: str, name: str, findings: list, when: str) -> str:
    real = [f for f in findings if not str(f).startswith("(section names not judged")]
    note = [f for f in findings if str(f).startswith("(section names not judged")]
    if not real:
        return (f"\n{tag} 4C DECK {name}: no defect named by the deck lint {when}"
                + (" " + note[0] if note else "") + " -- not proof it runs; the binary's own console is.")
    shown = real[:15]
    more = f"\n  ... and {len(real) - 15} more" if len(real) > 15 else ""
    return (f"\n{tag} 4C DECK {name}: {len(real)} defect(s) named by the deck lint {when} -- the binary "
            f"stops at the first, these are all of them; fix every one, then run:\n"
            + "\n".join(f"  - {f}" for f in shown) + more + ("\n  " + note[0] if note else ""))


_VIEWERS = {"cat", "head", "tail", "sed", "less", "more", "grep", "egrep", "awk", "wc", "nl",
            "ls", "cd", "echo", "diff", "sort", "uniq", "cut", "find", "stat", "file", "pwd"}


def _only_views(command: str) -> bool:
    """True when every step of a shell command only shows files: a `tail` of a script
    that quotes an error message in its own text is not a run that failed with it."""
    import re as _re                                         # noqa: PLC0415
    steps = [s.strip() for s in _re.split(r"&&|\|\||;|\|", command or "") if s.strip()]
    return bool(steps) and all(s.split()[0].rsplit("/", 1)[-1] in _VIEWERS for s in steps)


def _killed_command_logs(output: str, command: str, workdir=None) -> list:
    """[(the file as the command names it, its last lines)] of the consoles that the commands a signal ended sent to
    a file. The shell's own report of such a command prints it with its redirect (`... Aborted (core dumped) <the
    command> > run.log 2>&1`), so the file is that run's; it lies under the directory the command had changed to by
    then (its `cd`s in order, from `workdir` where the caller hands it). A file whose folder the command does not say
    is not read, nor one named through a shell variable."""
    import os as _os                                         # noqa: PLC0415
    import re as _re                                         # noqa: PLC0415
    try:
        from tools.participant_lint import _REDIRECT, killed_commands   # noqa: PLC0415
        targets = list(dict.fromkeys(x.strip("'\"") for c in killed_commands(output) for x in _REDIRECT.findall(c)
                                     if not x.startswith(("&", "/dev/")) and not _re.search(r"[$`*?~]", x)))
    except Exception:                                    # noqa: BLE001
        return []
    if not targets:
        return []
    cwd, where = (Path(workdir) if workdir else None), {}
    for step in _re.split(r"&&|\|\||;|\||\n", command or ""):
        step = step.strip().lstrip("({ ")
        cd = _re.fullmatch(r"cd\s+(\S+)", step)
        if cd:
            d = cd.group(1).strip("'\"")
            cwd = None if _re.search(r"[$`*?~]", d) else Path(d) if d.startswith("/") else cwd / d if cwd else None
            cwd = Path(_os.path.normpath(cwd)) if cwd else None      # the shell's own `cd ..`: the folder above, by name
            continue
        for t in targets:
            if t in step and t not in where:
                where[t] = Path(t) if t.startswith("/") else cwd / t if cwd else None
    logs = []
    for t, f in where.items():
        try:
            if f is not None and f.is_file():
                # SETTING (a reading cap; decides only how much of a console is read): its last 20,000 characters
                logs.append((t, f.read_text(errors="ignore")[-20000:]))
        except OSError:
            continue
    return logs


def _participant_run_check(output: str, command: str = "", workdir=None) -> str:
    """A run that already failed names its own fix, in the same reply.

    Measured in round 49: 12-36 shell calls per cell and 8-31 file writes, at 35-73 seconds each, and
    the loop that consumed them was write-run-error-rewrite on the participant. When the console
    carries one of the errors this project has measured, the call that works goes back with it.
    It says nothing on a command that only shows files (measured: it fired on the `tail` of a
    participant whose served text quotes the error it answers).

    A program a signal ended has often sent its console to a file (`<run> > run.log 2>&1`): the reply then holds
    the shell's report alone, and the program's own last error line is read from that file (_killed_command_logs;
    `workdir`: the shell's working directory, for a command that names the file without a `cd` of its own).
    """
    if command and _only_views(command):
        return ""
    try:
        from tools.participant_lint import findings_from_output   # noqa: PLC0415
        # the command tells which code crashed when the output cannot (a SIGSEGV prints no traceback)
        findings = findings_from_output(output, command, _killed_command_logs(output, command, workdir))
    except Exception:                                    # noqa: BLE001
        return ""
    if not findings:
        return ""
    return ("\n[run check] this failure is a known one, measured on this install:\n"
            + "\n".join(f"  - {f}" for f in findings))


def _participant_command_check(command: str, workdir, output: str = "") -> str:
    """The wrong interpreter, named from the COMMAND when the output cannot say it.

    The run-side table answers `No module named '<solver>'` from the traceback.
    It is blind when the traceback never reaches the reply -- `python3
    participant.py > log.txt 2>&1` is the common shape, and then the reply is
    empty and the agent has to spend another call to find out why. This reads
    the command instead: a bare `python`/`python3` on a script that imports a
    solver, and it ASKS that interpreter whether it can import it.

    It says nothing when the output already carries the error, because the
    run-side finding names the same thing and two findings for one defect cost
    an action to read.
    """
    edit = _run_log_shell_edit_check(command)       # a run log changed by a shell edit: named from the command too
    if output and "No module named" in output:
        return edit
    try:
        from tools.participant_lint import wrong_interpreter_in_command   # noqa: PLC0415
        findings = wrong_interpreter_in_command(command, workdir)
    except Exception:                                    # noqa: BLE001
        return edit
    if not findings:
        return edit
    return ("\n[command check] this command will not reach your solve:\n"
            + "\n".join(f"  - {f}" for f in findings)) + edit


def _fourc_run_check(command: str, output: str, workdir: Path) -> str:
    """A shell command that ran the 4C binary on a deck: the deck's defects and 4C's own stop line.

    The parent runs 4C itself through the shell (20 shell calls per run measured, against 0-1 calls
    of the standalone gate). The reply carries the console; this adds what the console does not say:
    every deck defect at once (4C reports one), and, when 4C died or MPI_Abort ate the message, the
    PROC 0 error block or the signal with the last printed lines.
    """
    import re as _re
    try:
        from tools.fourc_deck_lint import (config_beside, deck_judgement, fourc_error_lines,   # noqa: PLC0415
                                           run_command_deck)
        deck = run_command_deck(command, Path(workdir))
        if deck is None:
            return ""
        findings = deck_judgement(deck.read_text(errors="ignore"), config_beside(deck), path=deck)
        console = output or ""
        # `4C deck out > run.log 2>&1`: the console went to the file, the reply carries nothing. Read
        # the file the command named, resolved beside the deck and under the working directory.
        red = _re.search(r">\s*([^\s;&|]+)", command or "")
        if red and ("PROC 0 ERROR" not in console and "finished normally" not in console):
            for base in (deck.parent, Path(workdir)):
                f = base / red.group(1).strip("'\"")
                if f.is_file():
                    # SETTING (a reading cap; decides only how much of the console is read): its last 20,000
                    # characters, where 4C prints its error block and 'finished normally'
                    console = console + "\n" + f.read_text(errors="ignore")[-20000:]
                    break
        err = fourc_error_lines(console)
    except Exception:                                    # noqa: BLE001
        return ""
    finished = "finished normally" in console
    out = ""
    real = [f for f in findings if not str(f).startswith("(section names not judged")]
    if real or not finished:
        out += _deck_findings_text("[run check]", deck.name, findings, "in this deck")
    if err and not finished:
        out += "\n[run check] 4C's own stop: " + err.strip()
    if not finished:
        try:
            from tools.fourc_deck_lint import fourc_stop_answer   # noqa: PLC0415
            _ans = fourc_stop_answer(console)
            if _ans:
                out += "\n[run check] " + _ans
        except Exception:                                # noqa: BLE001
            pass
    if finished:
        try:
            from tools.fourc_deck_lint import field_scale_findings   # noqa: PLC0415
            for f in field_scale_findings(deck.read_text(errors="ignore"), deck.parent):
                out += "\n[run check] " + f
        except Exception:                                # noqa: BLE001
            pass
    return out


def _fourc_after_shell_check(workdir: Path, started_at: float, command: str = "") -> str:
    """4C consoles this shell command wrote anywhere under the working directory: 4C's own stop line
    and the defects of the deck beside it, in the reply the parent is reading.

    Covers the run the parent does not launch by hand: `python side_A/participant_A.py`, whose script
    runs 4C itself with the console redirected to a file (measured: 20 shell calls per run, most of them
    exactly this, and the shell reply showed only the script's own last line). A console the command that
    ran 4C directly already answered for (_fourc_run_check) is skipped; at most two consoles are named.
    A log no 4C run wrote is not read for a 4C stop (is_fourc_console: 4C's banner or its own error line).
    """
    try:
        from tools.fourc_deck_lint import (config_beside, deck_judgement, fourc_error_lines,   # noqa: PLC0415
                                           is_fourc_console, run_command_deck)
        root = Path(workdir)
        direct = run_command_deck(command, root) if command else None
        logs = []
        for lg in root.rglob("*.log"):
            try:
                if lg.stat().st_mtime >= started_at:      # written by THIS command; an older console is not its doing
                    logs.append(lg)
            except OSError:
                continue
        out, said_before = [], set()
        for lg in sorted(logs, key=lambda q: q.stat().st_mtime, reverse=True):
            full = lg.read_text(errors="ignore")
            if not is_fourc_console(full):
                continue
            # SETTING (a reading cap; decides only how much of each console is read): its last 60,000 characters
            txt = full[-60000:]
            err = fourc_error_lines(txt)
            if not err or err in said_before:
                continue
            said_before.add(err)
            deck = None
            stem = lg.with_suffix("")                          # slab.4C.yaml.log -> slab.4C.yaml
            if stem.is_file() and stem.name.lower().endswith((".yaml", ".yml", ".dat")):
                deck = stem
            else:
                # THE DECK THIS CONSOLE BELONGS TO, not the newest yaml in the directory. Measured
                # (measured on a recorded run): run_U.log's stop was paired with test_deck.yaml, an older probe
                # deck, while deck_U.4C.yaml sat beside it. Prefer a deck written by this command whose
                # stem shares the log's suffix (run_U <-> deck_U), then any deck written by this command.
                cands = [q for q in lg.parent.glob("*.yaml") if "monitor" not in q.name]
                fresh = [q for q in cands if q.stat().st_mtime >= started_at] or cands
                def _shared_suffix(q):
                    a, b = lg.stem.lower(), q.name.lower().split(".")[0]
                    n = 0
                    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
                        n += 1
                    return n
                if fresh:
                    deck = max(fresh, key=lambda q: (_shared_suffix(q), q.stat().st_mtime))
            if direct is not None and deck is not None and deck.resolve() == direct.resolve():
                continue
            line = f"\n[run check] 4C stopped in {lg.relative_to(root)}: {err}"
            try:
                from tools.fourc_deck_lint import fourc_stop_answer   # noqa: PLC0415
                _ans = fourc_stop_answer(txt)
                if _ans:
                    line += "\n[run check] " + _ans
            except Exception:                            # noqa: BLE001
                pass
            if deck is not None:
                findings = deck_judgement(deck.read_text(errors="ignore"), config_beside(deck), path=deck)
                real = [f for f in findings if not str(f).startswith("(section names not judged")]
                if real:
                    line += _deck_findings_text("[run check]", deck.name, findings, "in this deck")
            out.append(line)
            if len(out) >= 2:
                break
        # A DECK IS JUDGED WHOEVER WRITES IT. The brief promises a deck is
        # "read and judged the moment you write it"; that held for write_file
        # and for a console this command left behind, and for nothing else.
        # The served contracts have the participant SCRIPT write the decks,
        # and a script whose 4C run never started (or whose console went to
        # the shell) leaves no log -- measured on two cells of one round:
        # seventeen and eight minutes spent hand-grepping decks whose defects
        # (a condition on an E id no topology defines; a section written
        # twice; entries without E) the lint names in one call. Every deck
        # this command wrote or changed is judged here, log or no log.
        judged = {d.resolve() for d in ([direct] if direct is not None else [])}
        decks = []
        for q in root.rglob("*.yaml"):
            try:
                if "monitor" in q.name or q.stat().st_mtime < started_at:
                    continue
            except OSError:
                continue
            if q.resolve() in judged:
                continue
            decks.append(q)
        for deck in sorted(decks, key=lambda q: q.stat().st_mtime, reverse=True)[:2]:
            try:
                txt = deck.read_text(errors="ignore")
            except OSError:
                continue
            if "PROBLEM TYPE" not in txt and "PROBLEMTYPE" not in txt:
                continue                                  # not a 4C deck
            findings = deck_judgement(txt, config_beside(deck), path=deck)
            real = [f for f in findings if not str(f).startswith("(section names not judged")]
            if real:
                out.append(f"\n[deck check] {deck.relative_to(root)} was written by this command"
                           + _deck_findings_text("[deck check]", deck.name, findings, "in this deck"))
        return "".join(out)
    except Exception:                                    # noqa: BLE001
        return ""


def _febio_deck_text(tag: str, name: str, findings: list, when: str) -> str:
    shown = findings[:8]
    more = f"\n  ... and {len(findings) - 8} more" if len(findings) > 8 else ""
    return (f"\n{tag} FEBio DECK {name}: {len(findings)} defect(s) named from the deck {when}; FEBio "
            f"accepts some of these without a word, so a run that ends in NORMAL TERMINATION does not clear them:\n"
            + "\n".join(f"  - {f}" for f in shown) + more)


def _febio_deck_write_check(written: Path, content: str) -> str:
    """A FEBio deck written by hand is judged the moment it is written (see _febio_after_shell_check)."""
    if written.suffix.lower() != ".feb":
        return ""
    try:
        from tools.febio_deck_lint import lint_deck, looks_like_deck   # noqa: PLC0415
        if not looks_like_deck(content):
            return ""
        findings = lint_deck(content, written)          # its folder holds the side's problem (body_force_findings)
    except Exception:                                    # noqa: BLE001
        return ""
    return _febio_deck_text("[write check]", written.name, findings, "before any run") if findings else ""


def _febio_after_shell_check(workdir: Path, started_at: float, command: str = "") -> str:
    """Every FEBio deck this shell command wrote, judged from its text.

    MEASURED on three coupled rounds with a FEBio elastic side (15 cells): the participant writes its
    .feb at run time, so no write check ever saw a deck, and the defects that decided the results
    were ones FEBio accepts without a word -- u_z held on 146 of 1386 nodes of a plane-strain slab, a
    held set with 1178 interior nodes, interface tables with 33 entries for 66 nodes, NodeSets
    written with spaces (FEBio kept one node of each). FEBio's own stops ('invalid value for
    attribute "lid"', 'Invalid load curve ID') came 41 times and name no set and no element. Reads
    only the agent's own files, at most the two newest decks; writes nothing.
    """
    try:
        from tools.febio_deck_lint import lint_deck, looks_like_deck   # noqa: PLC0415
        root = Path(workdir)
        decks = []
        for q in root.rglob("*.feb"):
            try:
                # SETTING (a reading cap; decides only which decks are read): a .feb of 50 MB or more is not linted
                if q.stat().st_mtime >= started_at and q.stat().st_size < 50_000_000:
                    decks.append(q)
            except OSError:
                continue
        out = []
        for deck in sorted(decks, key=lambda q: q.stat().st_mtime, reverse=True)[:2]:
            txt = deck.read_text(errors="ignore")
            if not looks_like_deck(txt):
                continue
            findings = lint_deck(txt, deck)
            if findings:
                out.append(_febio_deck_text("[run check]", str(deck.relative_to(root)), findings,
                                            "this command wrote"))
        return "".join(out)
    except Exception:                                    # noqa: BLE001
        return ""


def deliverable_findings_after_worker(workdir: Path) -> str:
    """Defects in the deliverable set on disk, for a parent whose worker just returned.

    THE LADDER IS DELEGATED, SO THE WRITE-TIME HOOKS MISS IT. The served
    ladder asks for one sub-agent per step, and a worker that writes the
    deliverables takes every write-time finding with it when it exits: the
    parent gets a success report. Measured on a cell that built a real
    three-level ladder and had its worker copy the finest level's console
    into all six run logs -- four findings existed, each naming the file and
    the fix, and none of them reached anyone who could act.

    Reads the agent's own files only, and returns '' when they are sound.
    """
    try:
        from tools.result_audit import (                   # noqa: PLC0415
            _level_files, deliverable_proof_due, wrong_level_run_log_findings)
    except Exception:                                      # noqa: BLE001
        return ""
    found: list = []
    try:
        # ONLY WHERE THE LOG IS DEMONSTRABLY ANOTHER LEVEL'S. The body reports
        # any mismatch between a deliverable log's dof count and that side's
        # captured console, and a near-miss is not a copied log: measured on
        # the recorded runs it spoke on a few correct ones, two of them
        # differing by 1% and 6% with no other level to match. It says which
        # case it found -- "it is level N's console" -- so keep that one.
        found += [f for f in (wrong_level_run_log_findings(workdir) or [])
                  if "'s console." in str(f.get("finding", ""))
                  and "it is level" in str(f.get("finding", ""))]
    except Exception:                                      # noqa: BLE001
        pass
    try:
        done = sorted({k for _q, kind, k, _s in _level_files(workdir, "csv")
                       if str(kind).startswith("residual")})
        if done:
            found += list(deliverable_proof_due(workdir, done) or [])
    except Exception:                                      # noqa: BLE001
        pass
    # ndof_ladder_findings IS DELIBERATELY NOT HERE. It speaks on 8 of the 32
    # correct cells -- a quarter of the work that goes on to be right -- so it
    # is not precise enough to interrupt a run with. It stays in the hand-in
    # audit, where the same statement costs nothing.
    decks = _febio_decks_after_worker(workdir) + _fourc_decks_after_worker(workdir)
    if not found:
        return decks
    seen, uniq = set(), []
    for f in found:
        key = str(f.get("finding", ""))[:80]
        if key in seen:
            continue
        seen.add(key)
        uniq.append(f)
    return ("\n\n[the worker changed your deliverables; checked against your own "
            "files:]\n"
            + "\n".join(f"  * {f.get('finding', '')}" for f in uniq[:4])
            + ("\n  ... and %d more" % (len(uniq) - 4) if len(uniq) > 4 else "")
            + "\nEvery one of these is read straight off your own files by "
              "whoever judges the result." + decks)


def _febio_decks_after_worker(workdir: Path) -> str:
    """The defects of the newest FEBio deck in each folder of the work dir, named from its text ('' if none).

    A WORKER TAKES ITS DECK FINDINGS WITH IT. Measured on a coupled round: a worker's run check named three
    true defects of its FEBio deck at 5.4 minutes, the worker reported DONE, and its parent learned of them
    at 13.8 minutes, after a second side and a whole ladder had run on that deck."""
    try:
        from tools.febio_deck_lint import lint_deck            # noqa: PLC0415
        newest: dict = {}
        for q in list(Path(workdir).glob("*.feb")) + list(Path(workdir).glob("*/*.feb")):
            if q.is_file() and (q.parent not in newest or q.stat().st_mtime > newest[q.parent].stat().st_mtime):
                newest[q.parent] = q
        said = []
        for q in sorted(newest.values()):
            for f in lint_deck(q.read_text(errors="replace"), q)[:3]:
                said.append(f"  * {q.relative_to(workdir)}: {f}")
    except Exception:                                          # noqa: BLE001
        return ""
    if not said:
        return ""
    return ("\n\n[the FEBio deck the worker left, checked against its own text -- FEBio runs some of these "
            "without a word:]\n" + "\n".join(said[:6]))


def _fourc_decks_after_worker(workdir: Path) -> str:
    """The defects of the newest 4C deck of each problem type in each folder of the work dir, named from its text ('' if
    none), as _febio_decks_after_worker names a FEBio deck's.

    Measured on a coupled thermoelastic round: a worker's run check named three functions of its 4C deck that no entry
    lists (a source built there is not applied, and 4C finishes normally) at 22.0 minutes, the worker reported DONE at
    23.2, and its parent learned of it at 48.8 minutes, from the reply of a coupled ladder that had run for 7 minutes."""
    decks = [q for q in [*Path(workdir).glob("*.yaml"), *Path(workdir).glob("*/*.yaml")] if q.is_file()]
    if not decks:                              # a run without a 4C deck does not load the 4C deck checker
        return ""
    try:
        from tools.fourc_deck_lint import config_beside, deck_judgement, looks_like_deck      # noqa: PLC0415
        newest: dict = {}
        for q in decks:
            text = q.read_text(errors="replace")
            if not looks_like_deck(text):
                continue
            kind = _re_mod.search(r"PROBLEMTYPE:\s*[\"']?([\w-]+)", text)
            key = (q.parent, kind.group(1) if kind else "")
            if key not in newest or q.stat().st_mtime > newest[key][0].stat().st_mtime:
                newest[key] = (q, text)
        said = []
        for q, text in sorted(newest.values(), key=lambda v: str(v[0])):
            real = [f for f in deck_judgement(text, config_beside(q), path=q)
                    if not str(f).startswith("(section names not judged")]
            for f in real[:3]:
                said.append(f"  * {q.relative_to(workdir)}: {f}")
    except Exception:                                          # noqa: BLE001
        return ""
    if not said:
        return ""
    return ("\n\n[the 4C deck the worker left, checked against its own text -- 4C runs some of these "
            "without a word:]\n" + "\n".join(said[:6]))
