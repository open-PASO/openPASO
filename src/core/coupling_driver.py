"""General, physics-agnostic partitioned coupling driver.

Replaces the overfit `problem=`-enum coupled_solve. The driver owns ONLY the
iteration math (data exchange + relaxation + convergence). It knows nothing about
heat/elasticity/flux, no geometry, no benchmark answer. Physics lives entirely in
the participant scripts (which the agent writes) and the data currency is
InterfaceData JSON (file handshake).

Contract for a PARTICIPANT (any solver, any code, any physics):
  It is a runnable command. Each iteration the driver:
    1. writes <work_dir>/imports.json  = the InterfaceData this participant must
       consume this iteration (boundary values from its coupling partners), or
       an empty file on iteration 0.
    2. runs the participant command in <work_dir>.
    3. reads <work_dir>/exports.json   = the InterfaceData the participant produced
       on the shared interface (whatever quantities it exports — opaque to driver).
  The participant decides HOW to apply imports (Dirichlet, Neumann, Robin, traction,
  flux, concentration, ...) and WHAT to export. The driver treats both as opaque
  numbers on coordinates -> works for ANY coupling.

ONE ALGORITHM: Anderson acceleration of the interface fixed point (the IQN-ILS family, anderson_update) on the data
passed between the sides, each physical field scaled by its own norm, with its window and its initial relaxation
stated parameters. It stops on the stated tolerance (the stop test, stop_statistic), on
divergence (a non-finite export), at the wall clock, or at a max_iter the caller states; there is no iteration budget
of its own. A run that does not converge returns success=False LOUDLY (the most general silent-wrong guard: never
frame a non-converged run as a result).

WHAT A PARTITIONED COUPLING GETS WRONG QUIETLY, and what this driver records so
the validators can catch it (each of these was demonstrated against the previous
version of this file, which reported several of them as a clean convergence):

  * a participant that exits NON-ZERO but leaves an exports.json behind — the
    iteration used to continue on the output of a crashed solve;
  * a participant that never reads imports.json (or reads a stale copy of its own
    last answer) — its export never moves, the residual is zero at iteration 2 and
    the coupling "converges" instantly to the initial condition;
  * a partner name in `imports_from` that matches no participant (a typo) — the
    edge used to be dropped silently, turning a two-way coupling into a one-way
    one with no trace in the output;
  * an export whose length changes between iterations — the relaxation reshape
    either broadcast silently or raised out of the driver;
  * a residual computed as ONE relative norm over every participant and every
    block at once, so a large, quickly-settled block (forces, fluxes) masks a
    small one (displacements, temperatures) that is still moving.

None of these is decided here: the driver records evidence
(`returncodes`, `responsiveness`, `block_residuals`, `graph`, `theta`) and
core.quality_checks turns it into verdict-bearing findings. Enforcement is always
by verdict, never by exception.

STOCHASTIC PARTICIPANTS HAVE A RESIDUAL FLOOR, and the driver knows about it.
A Monte-Carlo participant (DSMC, any sampled estimator) returns a slightly
different export every time it is asked the SAME question. The residual is the
change in the export vector, so it cannot fall below the size of that sampling
scatter no matter how well the physics has settled — and a `tol` underneath the
floor therefore ends every run as "did not converge", on a coupling that is
right. That verdict is honest but useless, and it is the reason a stochastic
coupling could not be assessed on convergence at all.

`noise_replicates` / `noise_floor` fix it without ever softening the guard:

  * the floor is MEASURED, not assumed. With `noise_replicates=N` the driver
    runs each participant N times on the SAME imports (those of iteration 2,
    each side's partners' first exports) and evaluates its OWN residual
    expression across independent replicates, pairwise; the floor is the
    LARGEST of them, a residual a perfectly converged run does still report.
    When the loop ends unconverged it is measured again at the final state,
    there against the loop's own comparison vector (the residual the loop
    reports, measured N times), not pairwise. The floor is an estimate, and a
    stated setting with no confidence level: the next residual of a loop at its
    floor exceeds the largest of N exchangeable replicates with probability
    1/(N + 1) (1/4 at N = 3); more replicates make that rarer;
  * convergence is then declared against `max(tol, floor)` — never below the
    floor, never above the tolerance the caller asked for;
  * the stopping statistic becomes a BLOCK MEAN of the last `noise_block`
    residuals once a floor is in play, so a single lucky dip into the noise
    does not end the run. `noise_block` (default 3) is a stated parameter of
    the rule, as `window` and `theta0` are of the algorithm, with no confidence
    level either: a sampled export declares no statistics of its own (no sample
    count, no standard error) from which a window or a level could be derived;
  * `noise_floor` on the result is what any check of it must use: a tolerance
    tighter than the floor is measuring the sampler, not the coupling;
  * a floor measured as exactly zero is REPORTED for what it measures:
    replicate exports whose every passed field agrees under the stop test's
    zero rule (within REL_FLOOR of its norm), which a deterministic solver
    gives and a Monte-Carlo participant gives only when its seed does not
    change between runs (and then a residual that falls proves only that the
    same draw was repeated).

The feature is inert for deterministic participants: their replicates are
bit-identical, the floor is 0, and `max(tol, 0) == tol`.
"""
from __future__ import annotations
import hashlib
import json
import re
import os
import tempfile
import shutil
import subprocess
import time

from core import sandbox as _sandbox
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# The exports.json each participant held when a coupling this process ran CONVERGED, by
# path, with its digest. A later coupling warm-starts only from these: a file written by a
# standalone run of the participant (its fallback imports, another level's constants) is
# not an interface state of this coupling.
_COUPLED_EXPORTS: dict = {}
# ... and the n_steps that coupling's level stated for that participant (None: not stated),
# so a later level can tell a time axis in the export's width from vector components.
_COUPLED_STEPS: dict = {}
# ... and the mesh keys it stated (nx, ny, nz; None when it stated none). A SEED MADE ON THE MESH
# OF THE LEVEL IT WOULD SEED IS THAT LEVEL'S OWN ANSWER: the level then converges at its second
# iteration, and the reply read that as a side that never reads its imports (measured on three
# runs: two of them deleted converged dumps on that advice).
_COUPLED_MESH: dict = {}


def _stated_mesh(p) -> Optional[tuple]:
    """(nx, ny, nz) as a participant's level states them -- its ./config.json with the level's
    OPENPASO_CONFIG_JSON over it -- or None when it states none of them."""
    cfg: dict = {}
    try:
        c = Path(p.work_dir) / "config.json"
        if c.is_file():
            d = json.loads(c.read_text() or "{}")
            if isinstance(d, dict):
                cfg.update(d)
    except (OSError, ValueError):
        pass
    try:
        d = json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}")
        if isinstance(d, dict):
            cfg.update(d)
    except (TypeError, ValueError):
        pass
    keys = tuple(cfg.get(k) for k in ("nx", "ny", "nz"))
    return None if all(v is None for v in keys) else tuple(str(v) for v in keys)


def _stated_n_steps(p) -> Optional[int]:
    """The n_steps a participant's level states: its ./config.json with the level's
    OPENPASO_CONFIG_JSON merged over it, as the served transient contracts read them."""
    cfg: dict = {}
    try:
        c = Path(p.work_dir) / "config.json"
        if c.is_file():
            d = json.loads(c.read_text() or "{}")
            if isinstance(d, dict):
                cfg.update(d)
    except (OSError, ValueError):
        pass
    try:
        d = json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}")
        if isinstance(d, dict):
            cfg.update(d)
    except (TypeError, ValueError):
        pass
    try:
        return int(cfg["n_steps"]) if cfg.get("n_steps") is not None else None
    except (TypeError, ValueError):
        return None


def _seed_misfit(seed, stated, old_steps) -> str:
    """'' when a stored export fits this level; else what does not fit, in a few words.

    A time-history export holds one column per step of the window it was run with. When
    this level states another n_steps, the partner's trace-length guard stops the run at
    iteration 1 (measured: three level runs of one ladder whose n_steps doubled with the
    mesh). A width that did not track the old n_steps (vector components) is left alone."""
    widths = set()
    for arr in (seed.values, seed.normal_fluxes):
        if arr is None:
            continue
        a = np.asarray(arr, float)
        if a.size:
            widths.add(int(a.shape[1]) if a.ndim >= 2 else 1)
    for m in sorted(widths):
        for n in sorted(stated):
            if m != n and (old_steps is None or m == old_steps):
                return f"{m} column(s) per point; this level's n_steps is {n}"
    return ""


def _file_digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""

import numpy as np

from core.field_transfer import InterfaceData

# How many per-iteration non-finite warnings to keep before collapsing the rest
# into a count. An unbounded list turned a single NaN into ~80 near-identical
# lines, which buries every other finding in the validation block.
_MAX_NONFINITE_WARNINGS = 4
# Non-finite exports of one participant, in a row, that end the coupling. One is enough:
# the residual and the relaxation carry a NaN into every later iteration (measured: a
# single non-finite first pass, with finite exports ever after, still ends 150 iterations
# later in "did not converge ... last residual nan").
_NONFINITE_STOP = 1
from tools.interface_stats import REL_FLOOR as _REL_FLOOR    # noqa: E402  the floating-point zero, one definition
# the algorithm's names a caller may give (one algorithm: Anderson acceleration, IQN-ILS); its window-0 member, plain
# relaxation by theta0, is stated by window=0 and has no name of its own
ACCELERATORS = ("anderson", "auto", "iqn-ils", "iqn_ils")


def accelerator_refusal(name) -> str:
    """The one answer to an accelerator name that is not the algorithm's (the driver and couple() give it)."""
    return (f"accelerator {name!r}: openPASO couples with one algorithm, Anderson acceleration (the IQN-ILS family), "
            f"stated by its window and its initial relaxation theta; plain relaxation by theta is window=0; no other "
            f"algorithm is run")
_MAX_PARTICIPANT_STREAM_BYTES = 3_500_000


@dataclass
class Participant:
    """One coupled solver. `command` reads imports.json / writes exports.json in work_dir."""
    name: str
    command: list[str]        # e.g. ["python", "subdomain_A.py"] or ["/path/4C", "deckB.yaml", "out"]
    work_dir: Path
    # which partner-export this participant imports (edge): partner_name -> None (take its export)
    imports_from: list[str] = field(default_factory=list)
    timeout: int = 3600
    # Files the solver needs in work_dir (species/surface/mesh/config data).
    # Staged (copied in) once before the iteration loop. A missing file is a
    # LOUD setup error — the alternative is the solver dying mid-iteration
    # with an opaque 'Cannot open ...' (the SPARTA failure mode).
    data_files: list[str] = field(default_factory=list)
    # Extra process environment for THIS participant, merged over the server's.
    # Data plumbing only (the multi-level call passes each level's mesh keys this
    # way); openPASO writes no file of the agent's to do it.
    env: dict | None = None


@dataclass
class CouplingResult:
    converged: bool
    iterations: int
    residual: float
    exports: dict[str, dict]          # name -> InterfaceData.to_dict()
    history: list[float]
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    # ── evidence the validators consume (never interpreted here) ──────────
    # participant name -> exit code of its LAST run
    returncodes: dict[str, int] = field(default_factory=dict)
    # "<participant>.values" / "<participant>.normal_fluxes" -> relative change
    # of that block alone on the final iteration. A global norm hides a small
    # block behind a large one; these do not.
    block_residuals: dict[str, float] = field(default_factory=dict)
    # participant -> "responsive" | "unresponsive" | "imports never changed"
    #              | "imports arrived once" | "no imports declared"
    responsiveness: dict[str, str] = field(default_factory=dict)
    # for an "unresponsive" participant: {"changed": [...], "unchanged": [...]}, the
    # imported columns ("<partner>.<key>") that moved, and those that never moved, on
    # the iterations where its imports changed and its export did not
    responsiveness_detail: dict = field(default_factory=dict)
    # the coupling graph as the driver resolved it (declared vs. actually wired)
    graph: dict = field(default_factory=dict)
    # the algorithm and its stated parameters: {"mode": "anderson", "window": int, "theta0": float}
    theta: dict = field(default_factory=dict)
    # participant -> finite-difference interface sensitivity (see
    # probe_interface_sensitivity), or None where it could not be measured
    sensitivity: dict = field(default_factory=dict)
    # ── the stochastic branch ─────────────────────────────────────────────
    # Stochastic branch. `noise_floor` is None when no floor was measured or
    # declared; 0.0 means it WAS established and came out zero, which is a
    # different statement and the reason these are not collapsed.
    noise_floor: Optional[float] = None
    tol_effective: Optional[float] = None
    stopped_at_noise_floor: bool = False
    # PROVENANCE, not warnings. How the floor was measured, and the fixed-seed
    # caveat, belong next to the number rather than in `validation` — the tool
    # copies `warnings` into `validation`, and an agent is told that an empty
    # validation block is what a correct coupling looks like. Putting a routine
    # measurement note there would make every stochastic-aware run look flagged
    # and every deterministic one that merely asked for a floor look flagged
    # too.
    notes: list[str] = field(default_factory=list)
    # THE CRITERION ACTUALLY APPLIED — a third channel, and it exists because
    # the other two are both wrong for it. "This run was judged at the measured
    # noise floor rather than at your tol" is not provenance (an agent MUST see
    # it, and must not apply a tighter tolerance) and it is not a finding
    # either (the coupling is correct). It sat in `warnings` when this branch
    # was written, which was harmless there because the tool then decided
    # trustworthiness with a keyword filter that these words happened to miss.
    # The tool now takes any finding at all as untrustworthy — deliberately, so
    # that no check can be lost by rewording — and under that rule a warning
    # here stamps NOT VERIFIED on every correct stochastic coupling, which is
    # the exact verdict this whole branch exists to stop being unavoidable.
    # So it gets its own list, and the tool reports it in the coverage channel
    # that is always printed and never flips the verdict.
    criterion_notes: list[str] = field(default_factory=list)
    # A CHECK THE DRIVER MADE ITSELF stopped this level (see solve_residual_fault, judged against the solver
    # tolerance the side declares): {"kind": "solve", "side": <name>, "detail": {...}}; empty
    # otherwise. The level is then not converged, whatever its residual did.
    driver_fault: dict = field(default_factory=dict)


def _stack(ifd: InterfaceData) -> np.ndarray:
    v = np.asarray(ifd.values, float).ravel()
    if ifd.normal_fluxes is not None:
        v = np.concatenate([v, np.asarray(ifd.normal_fluxes, float).ravel()])
    return v


# ── TWO CHECKS THE DRIVER MAKES ITSELF, WHERE NO PARTICIPANT CAN EDIT THEM ─────────────────
# A served check inside a participant is the participant's to edit, and it was edited: a
# solve's own residual threshold loosened from 1e-8 to 0.1 of its system scale, and a Neumann
# side's load negated together with its self-check rewritten from |a + b| to |a - b|. Both
# runs converged and handed in a different problem. The driver holds the two numbers each
# check needs -- what it handed a side, what the side exported, what the side's console says
# -- so the checks live here, and a level that fails one of them is not converged.

# THE SERVED SOLVE LINE: the normwise backward error in the 2-norm (Rigal & Gaches; Higham, Thm 7.1) on the free rows
# and on the held dofs, which a served program prints; judged against the solver tolerance the side declares
_SOLVE_LINE = re.compile(r"residual of the solve:\s*backward error\s*([-+0-9.eEnaif]+)\s*\(2-norm\)[^\n]*?,\s*"
                         r"([-+0-9.eEnaif]+) on the")
def declared_solver_tol(p) -> Optional[float]:
    """The linear-solver tolerance a side DECLARES ("solver_tol" in its config.json, or in the keys couple_levels
    hands it; 0 declares a direct solve), None when it declares none: the driver holds no tolerance of its own
    (NORM_v1)."""
    cfg: dict = {}
    try:
        cp = Path(p.work_dir) / "config.json"
        if cp.is_file():
            cfg.update(json.loads(cp.read_text() or "{}"))
    except (OSError, ValueError, TypeError):
        pass
    try:
        cfg.update(json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}"))
    except (ValueError, TypeError):
        pass
    try:
        v = cfg.get("solver_tol")
        return float(v) if v not in (None, "") and float(v) >= 0 else None
    except (TypeError, ValueError):
        return None


# THE ONE SOLVER TEST FROM WHICH eta <= solver_tol FOLLOWS: a solve stopped by ||b - A u||_2 <= solver_tol ||b||_2,
# the unpreconditioned relative 2-norm residual of the system on the dofs no condition holds, with the held values
# moved to its right-hand side, from a zero guess there (a test on a system that keeps the held dofs as rows is
# another test).
# The backward error's denominator ||A|| ||u|| + ||b|| is at least ||b||_2, so eta <= solver_tol (Higham 2002, Thm
# 7.1). A preconditioned residual, or one relative to the first residual of a nonzero initial guess (PETSc's default
# for CG among them), bounds eta only by kappa(B) solver_tol, and a correct solve can then exceed solver_tol. So a
# declared solver_tol is a bound on eta only where the declaration also names this test (config.json "solver_test");
# otherwise eta is reported and judges nothing. The one definition is tools.vv_standards (SOLVER_TEST,
# declared_solve_bound); the driver reads it from there.
from tools.vv_standards import SOLVER_TEST, declared_solve_bound as _declared_solve_bound   # noqa: E402


def declared_solver_test(p) -> Optional[str]:
    """The solver test a side DECLARES its solver_tol to be of (config.json "solver_test", or the keys couple_levels
    hands it), None when it declares none."""
    cfg: dict = {}
    try:
        cp = Path(p.work_dir) / "config.json"
        if cp.is_file():
            cfg.update(json.loads(cp.read_text() or "{}"))
    except (OSError, ValueError, TypeError):
        pass
    try:
        cfg.update(json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}"))
    except (ValueError, TypeError):
        pass
    v = cfg.get("solver_test")
    return str(v).strip().lower() if v not in (None, "") else None


def judged_solver_tol(solver_tol, solver_test) -> Optional[float]:
    """The bound a side's normwise backward error is judged against: its declared positive solver_tol where it also
    declares the test SOLVER_TEST (from which eta <= solver_tol follows), else None (eta reported, not judged):
    tools.vv_standards.declared_solve_bound, the one rule."""
    try:
        return _declared_solve_bound(solver_tol, solver_test)[0]
    except (TypeError, ValueError):
        return None


def solve_residual_fault(console: str, tol: Optional[float] = None) -> Optional[dict]:
    """The first served "residual of the solve: backward error E (2-norm) ..., H on the held dofs" line of a side's
    console with max(E, H) > tol (or not finite), as {"r", "held", "line", "tol"}, where `tol` is the bound
    judged_solver_tol gives (the declared solver_tol, where the side also declares the test SOLVER_TEST); None when
    every such line holds, none is printed, or there is no such bound (then the backward error is the side's own
    report and is not judged). A direct solve (tol 0) is judged against kappa x unit roundoff, and the driver holds no
    operator to estimate kappa from: its line is reported (run_coupling's notes), not judged here."""
    if tol is None or float(tol) == 0.0:
        return None
    for m in _SOLVE_LINE.finditer(console or ""):
        try:
            r, hld = float(m.group(1)), float(m.group(2))
        except ValueError:
            continue
        if not (np.isfinite(r) and np.isfinite(hld)) or max(r, hld) > float(tol):
            line = (console or "")[m.start():].split("\n", 1)[0]
            return {"r": r, "held": hld, "line": line[:300], "tol": float(tol)}
    return None


def _rows(arr) -> Optional[np.ndarray]:
    """An exported array as (n, components) floats, or None."""
    if arr is None:
        return None
    try:
        a = np.asarray(arr, float)
    except (TypeError, ValueError):
        return None
    if a.ndim == 1:
        a = a[:, None]
    return a if a.ndim == 2 and a.size else None


def stated_role(work_dir, env: Optional[dict] = None) -> Optional[str]:
    """"neumann" / "dirichlet" where a participant states its role: its config.json "side" or
    "role" (with the level's OPENPASO_CONFIG_JSON over it), else its script's SIDE line, else a
    contract's "(NEUMANN side)" / "(DIRICHLET side)" head. None when it states none."""
    cfg: dict = {}
    try:
        c = Path(work_dir) / "config.json"
        if c.is_file():
            d = json.loads(c.read_text() or "{}")
            if isinstance(d, dict):
                cfg.update(d)
    except (OSError, ValueError):
        pass
    try:
        d = json.loads((env or {}).get("OPENPASO_CONFIG_JSON") or "{}")
        if isinstance(d, dict):
            cfg.update(d)
    except (TypeError, ValueError):
        pass
    for key in ("side", "role"):
        v = str(cfg.get(key) or "").strip().lower()
        if v in ("neumann", "dirichlet"):
            return v
    try:
        for q in sorted(Path(work_dir).glob("participant*.py")):
            if ".replaced-" in q.name:
                continue
            txt = q.read_text(errors="ignore")
            m = re.findall(r"^SIDE\s*=\s*[\"'](dirichlet|neumann)[\"']", txt, re.M)
            if m:
                return m[-1]
            hm = re.search(r"\((NEUMANN|DIRICHLET) side\)", txt[:400], re.I)
            if hm:
                return hm.group(1).lower()
    except OSError:
        pass
    return None


def applies_partner_flux(p, imported: dict) -> bool:
    """True when participant `p` takes its partner's flux as its load: its stated role is
    Neumann, or -- stating none -- the partner sends a flux and no values, so a flux is all
    there is to apply."""
    role = stated_role(p.work_dir, getattr(p, "env", None))
    if role is not None:
        return role == "neumann"
    vals = imported.get("values") if isinstance(imported, dict) else None
    flx = imported.get("normal_fluxes") if isinstance(imported, dict) else None
    return bool(flx) and not vals


def _solve_stop(name: str, fault: dict, it: int) -> str:
    """The driver's words for a side whose own console says its solve does not solve its system."""
    return (f"SOLVE RESIDUAL -- SIDE {name}'s own console at iteration {it} says its solve leaves a "
            f"backward error of {fault['r']:.3e} on its free rows and {fault['held']:.3e} on its held dofs (2-norm), "
            f"more than {fault['tol']:g}, the solver tolerance it declares for the test ||b - A u||_2 <= tol "
            f"||b||_2 (\"{fault['line']}\"): its solution "
            f"does not solve the system its "
            f"matrix and right-hand side state -- a right-hand side replaced, rebuilt or handed over "
            f"in the wrong argument, or a solver stopped short. A loosened threshold in the "
            f"participant's own check does not change this number, and it is judged here. This level "
            f"is NOT converged; fix that side's solve, then couple this level again.")


# THE ONE PART OF THE PRODUCT A PARTICIPANT MAY IMPORT: the self-contained modules of
# participant_lib, handed over as a COPY in a directory that holds only them. The product's
# own directory would name the tree it sits in (a participant's PYTHONPATH, help()'s FILE
# line and every traceback print it), and that tree holds every served contract unelided.
_PARTICIPANT_LIB = Path(__file__).resolve().parent.parent / "participant_lib"
_LIB_DIGEST: list = []


def _holds_the_product(entry) -> bool:
    p = Path(entry)
    return all((p / d).is_dir() for d in ("tools", "core", "backends"))


def _shows_the_product(entry) -> bool:
    """True for a path inside the product tree, or one that contains it or its participants."""
    try:
        p = Path(entry).resolve()
    except (OSError, RuntimeError):
        return False
    if any(_holds_the_product(q) for q in (p, *p.parents)):
        return True
    return _holds_the_product(p / "src") or (p / "data" / "coupling_participants").is_dir()


def _participant_lib_copy():
    """The directory of a copy of the participant library outside the product tree (the user
    cache, else the temp directory), made once per library content; None when no copy can be
    made, and then no library is offered rather than the product's own directory."""
    srcs = sorted(q for q in _PARTICIPANT_LIB.glob("*.py") if q.name != "__init__.py")
    if not srcs:
        return None
    if not _LIB_DIGEST:
        h = hashlib.sha256()
        for q in srcs:
            h.update(q.name.encode() + b"\0" + q.read_bytes())
        _LIB_DIGEST.append(h.hexdigest()[:16])
    digest = _LIB_DIGEST[0]
    for base in (os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache"),
                 tempfile.gettempdir()):
        dest = Path(base) / "openpaso" / "participant_lib" / digest
        if _shows_the_product(dest.parent):
            continue
        try:
            if all((dest / q.name).is_file() for q in srcs):
                return str(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix=f".{digest}.", dir=dest.parent))
            for q in srcs:
                shutil.copyfile(q, tmp / q.name)
            try:
                os.rename(tmp, dest)
            except OSError:
                shutil.rmtree(tmp, ignore_errors=True)       # another process made it first
            if all((dest / q.name).is_file() for q in srcs):
                return str(dest)
        except OSError:
            continue
    return None


def _participant_env(p: 'Participant'):
    """The subprocess environment for one participant: the server's plus its own `env`, with
    PYTHONPATH SET to a copy of the participant library, then the other entries, every entry
    that shows the product tree dropped. A participant is the caller's own script; the server's
    import path names the tree that holds every served contract unelided, and a participant
    needs none of it (no served participant imports a product module)."""
    merged = dict(os.environ)
    own = {str(k): str(v) for k, v in (getattr(p, 'env', None) or {}).items()}
    merged.update(own)
    lib = _participant_lib_copy()
    entries = [lib] if lib else []
    for raw in (own.get("PYTHONPATH", ""), os.environ.get("PYTHONPATH", "")):
        for e in raw.split(os.pathsep):
            if e and e not in entries and not _shows_the_product(e):
                entries.append(e)
    merged["PYTHONPATH"] = os.pathsep.join(entries)
    return merged


def _relax(prev: np.ndarray, new: np.ndarray, theta: float) -> np.ndarray:
    return (1 - theta) * prev + theta * new


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def _bounded_stream(text: str) -> str:
    """Keep both ends of large solver output below the 8 MB cap on captured
    output."""
    raw = (text or "").encode("utf-8", errors="replace")
    if len(raw) <= _MAX_PARTICIPANT_STREAM_BYTES:
        return raw.decode("utf-8", errors="replace")
    half = _MAX_PARTICIPANT_STREAM_BYTES // 2
    omitted = len(raw) - 2 * half
    return (raw[:half].decode("utf-8", errors="replace")
            + f"\n[... {omitted} bytes omitted ...]\n"
            + raw[-half:].decode("utf-8", errors="replace"))


# A STOP KEEPS ITS NAME. The tail was the last 300 characters of a participant's stderr, and a
# served check's message runs longer: measured, couple()'s lead quoted a solve self-check from
# mid-word ("ale ...") without the check's name, and the run read it as a check of ours that was
# "too strict". The tail now starts at the last line that names a stop (a capitalised label and a
# colon, or a Python exception line) when that line starts within the last `most` characters.
_STOP_LINE = re.compile(r"^(?!NOTE\b|WARNING\b)(?:[A-Z][A-Z0-9_ ()/'-]{2,60}:|\w*(?:Error|Exception):|"
                        r"SPARTA failed)", re.M)


def _stderr_tail(text: str, n: int = 300, most: int = 1500) -> str:
    """The end of a participant's stderr: from the last line that names a stop, when that line
    starts within the last `most` characters, else the last `n` characters."""
    text = text or ""
    hits = [m for m in _STOP_LINE.finditer(text) if m.start() >= len(text) - most]
    return text[hits[-1].start():] if hits else text[-n:]


def _output_tail(r) -> str:
    """The stderr tail, and the stdout tail when stderr carried nothing. Measured on a coupled
    elastic round: a participant that printed the solver's console (FEBio's error box) to stdout
    and exited 1 was reported twice as "stderr tail: ''", the stop it printed nowhere in sight."""
    err = _stderr_tail(r.stderr)
    if (r.stderr or "").strip() or not (r.stdout or "").strip():
        return err
    return f"{err} -- stderr was empty; stdout tail: {_stderr_tail(r.stdout)}"


def _persist_participant_output(p: Participant, result, iteration: int) -> None:
    """Atomically retain the latest native process output for attribution."""
    log = p.work_dir / "participant_output.log"
    tmp = p.work_dir / ".participant_output.log.tmp"
    payload = (
        f"iteration: {iteration}\n"
        f"command: {json.dumps(p.command)}\n"
        f"returncode: {result.returncode}\n"
        "--- stdout ---\n"
        f"{_bounded_stream(result.stdout)}\n"
        "--- stderr ---\n"
        f"{_bounded_stream(result.stderr)}\n"
    )
    tmp.write_text(payload, encoding="utf-8", errors="replace")
    tmp.replace(log)


def _blocks(ifd: InterfaceData) -> dict[str, np.ndarray]:
    """Split an export into the pieces that must each converge on their own.

    Components matter, not just arrays: a TSI or FSI interface carries
    temperature and displacement (or force and displacement) inside ONE `values`
    array of shape (N, n_comp), on scales that differ by many orders of
    magnitude. Lumping them into a single norm is exactly how the small one stops
    being visible.
    """
    b: dict[str, np.ndarray] = {}
    for label, arr in (("values", ifd.values),
                       ("normal_fluxes", ifd.normal_fluxes)):
        if arr is None:
            continue
        a = np.asarray(arr, float)
        if a.ndim >= 2 and a.shape[-1] > 1:
            for c in range(a.shape[-1]):
                b[f"{label}[{c}]"] = a[..., c].ravel()
        else:
            b[label] = a.ravel()
    return b


# THE NORM OF EACH PARTICIPANT'S EXPORT, by participant name, set at its first export: the consistent mass matrix of
# the cells the export DECLARES (exports.json "cells", node index lists into its coordinates in VTK order, its
# "degree" and the cells' dimension "cell_dim"; tools.interface_stats.mass_matrix), the matrix of the exact L2 norm of
# its fields on them. Nothing is inferred from the coordinates.
_WEIGHTS: dict = {}


def _export_weights(name: str, ifd):
    """The norm's matrix of participant `name`'s export `ifd`, one rule for the stop test, the repeat probe and the
    algorithm: the one set at its first export (_WEIGHTS), or, for an export whose rows are not those, the mass
    matrix of its own declared cells (export_mass)."""
    w = _WEIGHTS.get(name)
    rows = int(np.shape(ifd.values)[0]) if np.ndim(ifd.values) else 0
    if w is None or w.shape[0] != rows:
        w = export_mass(ifd)
    return w


def declared_export_cells(ifd) -> tuple:
    """(cells, degree, cell_dim) an export declares, checked against its coordinates; ValueError naming what is
    missing or does not fit."""
    from core.declared_cells import checked
    n = len(np.atleast_2d(np.asarray(ifd.coordinates, float))) if ifd.coordinates is not None else 0
    missing = [k for k, v in (("cells", ifd.cells), ("degree", ifd.degree), ("cell_dim", ifd.cell_dim)) if v is None]
    if missing:
        raise ValueError(f"its exports.json states no {', '.join(repr(m) for m in missing)}: every export declares its "
                         f"cells (node index lists into its coordinates, VTK order), their degree and their dimension")
    dim = ifd.cell_dim
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
        raise ValueError(f"its exports.json \"cell_dim\" is not a whole number ({dim!r})")
    cells, degree = checked(ifd.cells, ifd.degree, n, dim, "its exports.json")
    # ITS ROWS: one per node, or (degree 0, a field constant on each cell) one per cell
    rows = len(cells) if degree == 0 else n
    for label in ("values", "normal_fluxes"):
        arr = getattr(ifd, label, None)
        if arr is None or not np.asarray(arr, float).size:
            continue
        got = int(np.asarray(arr, float).reshape(len(arr), -1).shape[0])
        if got != rows:
            raise ValueError(f"its \"{label}\" has {got} rows for its {rows} "
                             + ("cells (degree 0: one row per cell)" if degree == 0 else "points"))
    return cells, degree, dim


def export_mass(ifd):
    """The consistent mass matrix of an export's declared cells (declared_export_cells; interface_stats.mass_matrix),
    one row per node (per cell at degree 0): the matrix of the exact L2 norm of the export's fields."""
    from tools.interface_stats import mass_matrix
    cells, degree, dim = declared_export_cells(ifd)
    return mass_matrix(np.atleast_2d(np.asarray(ifd.coordinates, float)), cells, degree, dim=dim)


# FIELDS WHOSE DECLARED NAME NAMES SEVERAL PHYSICAL FIELDS: their components in order (a temperature, then a
# displacement with one component per space dimension of the interface points).
_MULTI_FIELD_NAMES = {"thermoelastic": ("T", "u"), "thermo_elastic": ("T", "u"), "thermomechanical": ("T", "u")}


def _declared_groups(ifd, label: str, ncols: int) -> list:
    """[(physical field, column indices)] of one side's export block (`label` "values" or "normal_fluxes"), from the
    DECLARED names: the export's "components" / "flux_components" (interface_stats.field_groups: ux, uy[, uz] one
    field u, T its own), else its field_name -- one physical field (all its columns one vector), or a name that
    names a temperature and a displacement (_MULTI_FIELD_NAMES). The column count never decides."""
    names = getattr(ifd, "components" if label == "values" else "flux_components", None)
    if names and len(names) == ncols:
        from tools.interface_stats import field_groups
        names = [str(c) for c in names]
        return [(f, [names.index(c) for c in cols]) for f, cols in field_groups(names).items()]
    fn = str(getattr(ifd, "field_name", "") or "").strip().lower()
    d = int(np.atleast_2d(np.asarray(ifd.coordinates, float)).shape[1]) if ifd.coordinates is not None else 0
    if fn in _MULTI_FIELD_NAMES and ncols == 1 + d:
        return [("T", [0]), ("u", list(range(1, 1 + d)))]
    return [(fn or label, list(range(ncols)))]


# THE QUANTITIES PASSED BETWEEN THE SIDES, by exporting participant name, set by run_coupling at the start of a run:
# {name: the blocks of its export its partners RECEIVE ("values", "normal_fluxes")}
_PASSED: dict = {}
_ARRAYS = ("values", "normal_fluxes")


def declared_receives(p) -> list:
    """The export arrays participant `p` RECEIVES from its partners: its config.json "receives" (["values"],
    ["normal_fluxes"] or both; the keys couple_levels hands it over it), or the array its stated side receives
    (stated_role: a Dirichlet side the values, a Neumann side the normal fluxes). ValueError naming what is missing
    or contradictory."""
    cfg: dict = {}
    try:
        cp = Path(p.work_dir) / "config.json"
        if cp.is_file():
            d = json.loads(cp.read_text() or "{}")
            if isinstance(d, dict):
                cfg.update(d)
    except (OSError, ValueError, TypeError):
        pass
    try:
        d = json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}")
        if isinstance(d, dict):
            cfg.update(d)
    except (ValueError, TypeError):
        pass
    rec = cfg.get("receives")
    role = stated_role(p.work_dir, getattr(p, "env", None))
    by_role = {"dirichlet": ["values"], "neumann": ["normal_fluxes"]}.get(role)
    if rec is None:
        if by_role is None:
            raise ValueError(f"participant {p.name} declares nothing it receives: its config.json states neither "
                             f"\"receives\" (the export arrays it reads: [\"values\"], [\"normal_fluxes\"] or both) "
                             f"nor its side (\"side\": \"dirichlet\" or \"neumann\")")
        return by_role
    if isinstance(rec, str):
        rec = [rec]
    if not isinstance(rec, list) or not rec or any(r not in _ARRAYS for r in rec):
        raise ValueError(f"participant {p.name}: its \"receives\" {rec!r} is not a list of export arrays "
                         f"(\"values\", \"normal_fluxes\")")
    if by_role is not None and sorted(set(rec)) != by_role:
        raise ValueError(f"participant {p.name}: it states the {role} side, which receives {by_role}, and "
                         f"\"receives\": {rec}: the two contradict")
    return sorted(set(rec))


def passed_blocks(participants) -> dict:
    """{exporting participant: the blocks of its export its partners RECEIVE} (declared_receives of each participant
    that imports from it): the quantities the stop test is taken over. ValueError when a participant's declaration
    is missing or contradictory."""
    out: dict = {p.name: set() for p in participants}
    for q in participants:
        if not q.imports_from:
            continue
        rec = declared_receives(q)
        for src in q.imports_from:
            out.setdefault(src, set()).update(rec)
    return out


def _field_index(ifd, passed=None) -> list:
    """[(field name, positions)] of one side's export, one entry per PHYSICAL field from the declared names
    (_declared_groups): its values and its normal fluxes, each its own entry; `positions` an integer array (points,
    columns) of where the field's numbers sit in the side's flat export (_stack: the values row by row, then the
    normal fluxes); only the arrays in `passed` (passed_blocks) when it is given. The one split of an export into
    the fields the stop test (stop_statistic) and the algorithm (anderson_update) act on."""
    out = []
    nv = int(np.asarray(ifd.values).size) if ifd.values is not None else 0
    for label, base, arr in (("values", 0, ifd.values), ("normal_fluxes", nv, ifd.normal_fluxes)):
        if arr is None:
            continue
        shape = np.asarray(arr).shape
        size = int(np.asarray(arr).size)
        if size == 0 or (passed is not None and label not in passed):
            continue
        n_pts = shape[0] if len(shape) >= 1 and shape[0] else size
        pos = base + np.arange(size).reshape(n_pts, -1)
        groups = _declared_groups(ifd, label, pos.shape[1])
        for fname, g in groups:
            out.append((label if len(groups) == 1 else f"{label}[{fname}]", pos[:, g]))
    return out


def _field_pairs(ifd, raw_new, prev, nv: int, passed=None) -> dict:
    """{field name: (new rows, previous rows)} of one side's export, one entry per PHYSICAL field (_field_index):
    its values and its normal fluxes, each its own entry; only the blocks in `passed` (passed_blocks) when it is
    given. `nv` is not used (kept for callers)."""
    a, b = np.asarray(raw_new, float), np.asarray(prev, float)
    return {nm: (a[pos], b[pos]) for nm, pos in _field_index(ifd, passed)}


def stop_statistic(exports: dict, new: dict, prev: dict, unchanged: dict | None = None,
                   sizes: dict | None = None) -> tuple:
    """THE COUPLING STOP TEST, one definition for the loop, the noise floor and consistency.coupling: per physical
    field of the data passed between the sides (passed_blocks: the arrays each side's partners declare they receive;
    fields from the declared names), the exact L2 norm on the export's declared cells (export_mass) of the change of
    the interface iterate divided by the norm of the new iterate,
    ||g_new - g_prev|| / ||g_new||; the statistic is the largest over the fields. `exports` {side: InterfaceData}
    (the points and names), `new` / `prev` {side: flat vector}. THE ZERO RULE (_field_change): a change at most
    REL_FLOOR x ||g_new|| reads 0; ||g_new|| = 0 makes the field's change undefined (None), and the statistic is
    then undefined too (nan): the test does not pass on a field it cannot measure. `unchanged`, when given, receives
    {side.field: True} for each undefined field whose new iterate equals the previous one exactly (zero both times).
    `sizes`, when given, receives {side.field: (||g_new - g_prev||, ||g_new||)}, the two sizes themselves
    (_field_sizes), which the driver records per iteration (coupling_record.json).
    Returns (statistic, {side.field: change or None})."""
    changes: dict = {}
    for n, ifd in exports.items():
        if n not in new or n not in prev or prev[n] is None or np.asarray(prev[n]).size != np.asarray(new[n]).size:
            continue
        w = _export_weights(n, ifd)                             # an export whose rows changed: its own cells
        nv = int(np.asarray(ifd.values).size)
        for bname, (new_b, old_b) in _field_pairs(ifd, np.asarray(new[n], float), np.asarray(prev[n], float),
                                                  nv, _PASSED.get(n)).items():
            key = f"{n}.{bname}"
            changes[key] = _field_change(new_b, old_b, w)
            if sizes is not None:
                sizes[key] = _field_sizes(new_b, old_b, w)
            if changes[key] is None and unchanged is not None:
                unchanged[key] = bool(np.array_equal(np.asarray(new_b), np.asarray(old_b)))
    vals = [c for c in changes.values() if c is not None]
    if any(c is None for c in changes.values()):
        return float("nan"), changes
    return (float(max(vals)) if vals else float("nan")), changes


def _wnorm(a, w) -> float:
    """The norm of rows `a`: the exact L2 norm when `w` is the mass matrix of their declared cells, else with the
    point weights `w` (interface_stats.norm); ValueError when they do not fit the rows."""
    from tools.interface_stats import norm
    if hasattr(w, "tocsr"):
        return norm(a, mass=w)
    return norm(a, w)


def _field_change(new, old, w, scale=None):
    """||new - old|| / ||new|| in the exact L2 norm on the export's cells (`w` their mass matrix, or a point set's
    weights) (a quantity against its reference, the new iterate). Its zero floor is
    REL_FLOOR x ||new||, the test's own denominator: a change at most that is zero in floating point (0.0). A new
    iterate exactly zero has no relative change: the quantity is UNDEFINED (None), never read as 0.0 or as agreement
    (the one rule of an undefined relative quantity); the stop test never passes on it (the loop goes on while it
    changes, and stops and says so once it is zero twice running with every other field below tol). `scale` is not
    used (kept for callers).
    THE RATIO IS SCALE-FREE, so both iterates are first scaled by the power of two nearest below their largest
    magnitude: exact in binary floating point (the ratio is bit for bit the unscaled one wherever that is
    representable), and no squared value overflows or underflows. Until 7 Nov 2026 the squares overflowed for values
    of about 1e154, both norms read inf, inf <= REL_FLOOR x inf held, and the change read 0.0 (measured by batch 7b: a
    diverging plain relaxation, amplification 3, reported CONVERGED at iteration 322 with values of 3.9e152). A norm
    that is still not finite (an iterate holding inf) is no zero change: it reads inf, and the stop test never passes
    on it."""
    import math
    from tools.interface_stats import REL_FLOOR
    a, b = np.asarray(new, float), np.asarray(old, float)
    big = float(max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0)))
    if math.isfinite(big) and big > 0.0:
        e = int(np.frexp(big)[1])
        a, b = np.ldexp(a, -e), np.ldexp(b, -e)
    den = _wnorm(a, w)
    num = _wnorm(a - b, w)
    if math.isinf(num) or math.isinf(den):
        return float("inf")
    if not den > 0.0:
        return None
    if num <= REL_FLOOR * den:
        return 0.0
    return num / den


def _field_sizes(new, old, w) -> tuple:
    """(||new - old||, ||new||): the stop test's numerator and denominator themselves (_field_change takes their
    ratio), in the exact L2 norm on the export's cells (`w` their mass matrix, or a point set's weights). Computed as
    _field_change computes them, both iterates scaled by the power of two nearest below their largest magnitude, and
    scaled back by the same power: exact in binary floating point; a size beyond the largest double reads inf. THE
    CHANGE'S SIZE PER ITERATION, which the driver records (coupling_record.json): a relative change cannot show
    whether a step contracted when the iterate grows with it (both sides growing together keep it level), its size
    can (the audit's contraction finding, result_audit.diverged_exports_findings)."""
    import math
    a, b = np.asarray(new, float), np.asarray(old, float)
    big = float(max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0)))
    e = 0
    if math.isfinite(big) and big > 0.0:
        e = int(np.frexp(big)[1])
        a, b = np.ldexp(a, -e), np.ldexp(b, -e)
    num, den = _wnorm(a - b, w), _wnorm(a, w)
    with np.errstate(over="ignore"):
        return float(np.ldexp(num, e)), float(np.ldexp(den, e))


# THE DRIVER'S RECORD OF ONE COUPLING RUN, written into every participant's work directory when the run ends (removed
# when a run starts iterating, so a record is never an earlier run's): per iteration from the second on (the first
# has no previous iterate), for each field passed between the sides, the size of its change ||g_new - g_prev|| and of
# its new iterate ||g_new|| in the stop test's own norm (the stop test is their ratio), and whether the run reached
# its tolerance. It adds nothing to the output contract's files (residual_level<k>.csv keeps the stop test's ratio).
COUPLING_RECORD = "coupling_record.json"


def _json_size(x):
    """A recorded size as JSON can hold it: a finite float, else null (a size beyond the largest double, or none)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def write_coupling_record(participants, record: list, converged: bool, iterations: int,
                          window: int | None = None, theta0: float | None = None) -> None:
    """Write the run's record (COUPLING_RECORD) into each participant's work directory; `record` holds one entry per
    iteration whose stop test ran: {"iteration": k, "sizes": {side.field: (change, norm)}}; `window` and `theta0`
    the algorithm's stated parameters (window 0: plain relaxation by theta0). Never raises: a record that cannot be
    written leaves none (the audit then judges no contraction, and says nothing of it)."""
    keys = sorted({k for e in record for k in e["sizes"]})
    body = {
        "written_by": "openPASO's coupling driver (core.coupling_driver.run_coupling)",
        "what": ("per iteration whose stop test ran, for each field passed between the sides: change = ||g_new - "
                 "g_prev|| and norm = ||g_new||, in the stop test's norm (the exact L2 norm on the export's "
                 "declared cells); the stop test is change / norm, the largest over the fields"),
        "converged": bool(converged),
        "iterations": int(iterations),
        "window": None if window is None else int(window),
        "theta0": None if theta0 is None else float(theta0),
        "iteration": [int(e["iteration"]) for e in record],
        "change": {k: [_json_size(e["sizes"][k][0]) if k in e["sizes"] else None for e in record] for k in keys},
        "norm": {k: [_json_size(e["sizes"][k][1]) if k in e["sizes"] else None for e in record] for k in keys},
    }
    text = json.dumps(body, indent=1)
    for p in participants:
        try:
            q = Path(p.work_dir) / COUPLING_RECORD
            tmp = q.with_name("." + COUPLING_RECORD + ".tmp")
            tmp.write_text(text)
            tmp.replace(q)
        except OSError:
            continue


# THE DRIVER'S RECORD OF EACH LEVEL'S FILES, kept in every participant's work directory across runs (COUPLING_RECORD
# holds the last run only): for each file of a level -- a name <kind>_level<k>[_<tag>].<ext>, the per-level names the
# audit reads (tools.result_audit._LEVEL_FILE) -- that a run wrote, judged by its content: new since the run started, or
# holding other bytes when the run ends than when it started (its SHA-256 at the two ends); with whether that run's
# coupling converged, in how many iterations, and the file's SHA-256 when the run ended, so that a reader knows whether
# the file it holds is that run's (a file whose bytes differ was written since, by something else). A later run that
# changes the file's bytes replaces its entry; one that rewrites it with the bytes it held leaves the earlier entry
# (the math referee, 28 Nov 2026: a re-run that rewrote a level's cells file with the same bytes and then stopped was
# recorded as its writer, by the file's time, and the level was named as written by an unconverged coupling). Development round 6: a re-coupling of
# one level that stopped after one iteration rewrote one side's files of that level while the other levels' files were
# a converged ladder's, and the audit read the files of the two couplings as one ladder.
# THE BYTES OF A LEVEL'S FILE ARE A CONVERGED COUPLING'S WHERE A COUPLING OF THAT LEVEL THAT CONVERGED LEFT THE FILE
# WITH THEM, by content as above: a run that converged and changed a file of a level also left that level's other
# files in the folder, and where one of them holds the bytes an earlier run is recorded with, not converged, its entry
# becomes this run's. A level's mesh file holds the same bytes at every run of the level: a level coupled again until
# it converged kept that file's entry of the first attempt, and the level was named as written by a coupling that did
# not converge, beside its field and interface file of the coupling that did. A run that did not converge changes no
# entry of a file whose bytes it left (the referee's case), and a run changes no entry of a level none of whose files
# it changed.
COUPLING_LEVELS = "coupling_levels.json"
# THE ENTRIES THE DRIVER OF THIS PROCESS WROTE, by the record file's path: {file: its entry}. They are the driver's
# own record of a folder, as _COUPLED_EXPORTS above is its own state of an interface: kept where no command of a
# participant writes. The file in the folder is the record's copy for a process that judges without this one's
# memory, and it lies where every command run in that folder writes. So for a file that still holds the bytes this
# process's driver recorded, the driver's own entry is read (recorded_run), whatever the record file says by then,
# and the next run writes its own entries over the file's (write_levels_record): an entry changed in the file since
# is not the driver's.
_LEVELS_WRITTEN: dict = {}


def _levels_key(record_path) -> str:
    try:
        return str(Path(record_path).resolve())
    except OSError:
        return str(Path(record_path).absolute())


def _levels_file_entries(record_path) -> dict:
    """The entries ("files") the levels record file at `record_path` holds; {} where there is none or it cannot be
    read as a record."""
    q = Path(record_path)
    if not q.is_file():
        return {}
    try:
        files = json.loads(q.read_text()).get("files")
    except (OSError, ValueError, AttributeError):
        return {}
    return files if isinstance(files, dict) else {}


def _levels_entry(record_path, rel: str, digest: str):
    """The entry of the file `rel` in the levels record at `record_path`, for a file that holds the bytes of SHA-256
    `digest`: this process's driver's own entry where it recorded those bytes (_LEVELS_WRITTEN), else the record
    file's entry, else the driver's own of other bytes; None where neither names the file."""
    own = (_LEVELS_WRITTEN.get(_levels_key(record_path)) or {}).get(rel)
    if isinstance(own, dict) and own.get("sha256") and own.get("sha256") == digest:
        return own
    e = _levels_file_entries(record_path).get(rel)
    return e if isinstance(e, dict) else (own if isinstance(own, dict) else None)


# THE SAME RECORD IN A PROCESS THAT JUDGES BESIDE THE ONE THAT COUPLES. The driver runs in openPASO's server. A second
# process that runs openPASO's audit in itself (a harness's hand-in audit) holds none of the entries above: it read the
# record file as it stood, and an entry changed in the file after the coupling was the driver's to it (measured: a
# shell command set an entry to converged, and the session's two audits, the server's and the harness's, both read the
# level as a converged coupling's). Such a process takes the entries a coupling tool's call sets, at the one moment it
# sees them as that call left them: it reads the record files under the session's folder when the call starts
# (levels_records_under) and, when the call returns, takes every entry that is not as it was as the driver's own
# (take_levels_entries). An entry changed outside such a call is never taken. The tools whose calls run this driver
# are LEVELS_RECORD_TOOLS (tools.consolidated: couple, and couple_levels through it). The other process owns the hook
# point only; which calls, which files and which entries is said here. Limit, stated: what a command changes in a
# record file while such a call is running is taken with the call's entries (the server's own entries are not
# changed by it), and a process that starts later, or a replay of the folder, has the file alone.
LEVELS_RECORD_TOOLS = ("couple", "couple_levels")


def levels_records_under(root) -> dict:
    """{each levels record file under `root`, outside hidden folders (by _levels_key): the entries it holds}."""
    out: dict = {}
    try:
        base = Path(root)
        for q in base.rglob(COUPLING_LEVELS):
            if not any(part.startswith(".") for part in q.relative_to(base).parts[:-1]):
                out[_levels_key(q)] = _levels_file_entries(q)
    except (OSError, ValueError):
        pass
    return out


def take_levels_entries(root, before: dict) -> None:
    """The entries of the levels record files under `root` that are not as `before` has them (levels_records_under,
    read when a call of a coupling tool started) join this process's own (_LEVELS_WRITTEN): they are the entries
    that call set. Never raises."""
    try:
        for key, files in levels_records_under(root).items():
            was = (before or {}).get(key) or {}
            mine = {rel: e for rel, e in files.items() if isinstance(e, dict) and was.get(rel) != e}
            if mine:
                _LEVELS_WRITTEN[key] = {**(_LEVELS_WRITTEN.get(key) or {}), **mine}
    except Exception:                                             # noqa: BLE001
        pass


def level_files_state(work_dir) -> dict:
    """{path relative to `work_dir`: the SHA-256 of its bytes} of every file under the participant's work directory
    whose name is a level's (tools.result_audit._LEVEL_FILE), outside hidden folders."""
    try:
        from tools.result_audit import _LEVEL_FILE
    except Exception:                                             # noqa: BLE001
        return {}
    base = Path(work_dir)
    out: dict = {}
    try:
        for q in base.rglob("*level*"):
            rel = q.relative_to(base)
            if any(part.startswith(".") for part in rel.parts) or not _LEVEL_FILE.match(q.name) or not q.is_file():
                continue
            out[rel.as_posix()] = _file_digest(q)
    except (OSError, ValueError):
        return out
    return out


def write_levels_record(participants, before: dict, converged: bool, iterations: int) -> None:
    """Enter into COUPLING_LEVELS, in each participant's work directory, the files of a level this run wrote: those
    whose bytes differ from `before` ({participant name: level_files_state at the run's start}: the SHA-256 of each),
    each with whether the run converged, its iterations and the file's SHA-256. A file the run rewrote with the bytes it
    held keeps its earlier entry, unless the run converged, changed another file of that file's level in its folder,
    and the entry is of those bytes and of a run that did not converge: then the entry becomes this run's (the bytes
    are a converged coupling's where a coupling of the level that converged left the file with them). The record
    is the file's entries with this process's own over them (_LEVELS_WRITTEN), and the entries this run sets join
    this process's own. Never raises: a record that cannot be written keeps its earlier entries (the audit then
    reads, for a file rewritten since, no run)."""
    for p in participants:
        try:
            was = before.get(p.name) or {}
            now = level_files_state(p.work_dir)
            wrote = sorted(r for r, h in now.items() if was.get(r) != h)
            if not wrote:
                continue
            q = Path(p.work_dir) / COUPLING_LEVELS
            own = dict(_LEVELS_WRITTEN.get(_levels_key(q)) or {})
            files = {**_levels_file_entries(q), **own}
            this = {r: {"converged": bool(converged), "iterations": int(iterations), "sha256": now[r]} for r in wrote}
            levels_written = {_level_in_folder(r) for r in wrote}
            for r, h in now.items():
                e = files.get(r)
                if (r not in this and _level_in_folder(r) in levels_written and isinstance(e, dict)
                        and e.get("sha256") == h and bool(converged) and not e.get("converged")):
                    this[r] = {"converged": True, "iterations": int(iterations), "sha256": h}
            own.update(this)
            files.update(this)
            _LEVELS_WRITTEN[_levels_key(q)] = own
            body = {"written_by": "openPASO's coupling driver (core.coupling_driver.run_coupling)",
                    "what": ("for each file of a level in this folder that a coupling run wrote, the last such run: "
                             "whether its coupling converged, in how many iterations, and the file's SHA-256 when the "
                             "run ended (a file whose bytes differ was written since, by something else)"),
                    "files": files}
            tmp = q.with_name("." + COUPLING_LEVELS + ".tmp")
            tmp.write_text(json.dumps(body, indent=1))
            tmp.replace(q)
        except OSError:
            continue


def _level_in_folder(rel: str) -> tuple:
    """(the folder, the level) of a level's file given by its path `rel` under a participant's work directory."""
    from tools.result_audit import _LEVEL_FILE
    q = Path(rel)
    m = _LEVEL_FILE.match(q.name)
    return q.parent.as_posix(), (int(m.group("k")) if m else None)


def recorded_run(path) -> dict | None:
    """The coupling run COUPLING_LEVELS records as the writer of the file at `path`, {"converged": bool, "iterations":
    int}, where a record in its folder, or in one of the two folders above it, holds the file under its path from there
    with the SHA-256 the file has now; None otherwise (no record of it, or a file whose bytes changed since). For
    the bytes this process's driver recorded, the entry is the driver's own, else the record file's (_levels_entry)."""
    q = Path(path)
    if not q.is_file():
        return None
    digest = _file_digest(q)
    folder = q.parent
    for _up in range(3):
        e = _levels_entry(folder / COUPLING_LEVELS, q.relative_to(folder).as_posix(), digest)
        if isinstance(e, dict):
            if e.get("sha256") and e.get("sha256") == digest:
                return {"converged": bool(e.get("converged")), "iterations": e.get("iterations")}
            return None
        if folder.parent == folder:
            break
        folder = folder.parent
    return None


def _export_change(new, old) -> tuple:
    """(the largest per-field change, {field: change}) of a participant's export `new` against another export `old`
    of it, by the stop test's rule (_field_change in the exact L2 norm on the export's declared cells), over every
    block it exports."""
    w = export_mass(new)
    nv = int(np.asarray(new.values).size)
    a, b = _stack(new), _stack(old)
    if a.shape != b.shape:
        return float("nan"), {}
    changes = {name: _field_change(nb, ob, w) for name, (nb, ob) in _field_pairs(new, a, b, nv).items()}
    vals = [c for c in changes.values() if c is not None and c == c]
    return (float(max(vals)) if vals else float("nan")), changes


def _invoke(p: Participant, imp: dict) -> tuple[Optional[InterfaceData], Optional[str]]:
    """Write imports, run the participant once, read its export back.

    Returns (InterfaceData, None) or (None, error). This is the NOISE-FLOOR
    MEASUREMENT's way of driving a participant, and it deliberately reproduces
    the iteration loop's own path byte for byte where that is observable from
    inside the participant: the same `sort_keys=True` serialisation of
    imports.json, the same deletion of any stale exports.json, the same refusal
    of a non-zero exit code. A floor measured by a different mechanism than the
    residual it is compared against would not be a floor for that residual.

    It is NOT used by the loop itself, which carries evidence collection
    (returncodes, digests, block residuals, length and emptiness refusals) that
    a replicate run has no use for and that would only be recorded twice.
    """
    (p.work_dir / "imports.json").write_text(
        json.dumps(imp, indent=2, sort_keys=True))
    ep = p.work_dir / "exports.json"
    if ep.exists():
        ep.unlink()
    try:
        r = _sandbox.run(p.command, cwd=str(p.work_dir), env=_participant_env(p), capture_output=True,
                         text=True, timeout=p.timeout, stdin=subprocess.DEVNULL, work_dir=p.work_dir,
                         solvers=_sandbox.ALL_BACKENDS, purpose=f"coupling participant {p.name}")
    except subprocess.TimeoutExpired:
        return None, f"participant {p.name} timed out"
    if not ep.exists():
        return None, (f"participant {p.name} wrote no exports.json "
                      f"(rc={r.returncode}). stderr tail: {_output_tail(r)}")
    # Same rule as the loop: a solver that writes its last iterate and then
    # aborts has not answered the question, and a floor measured across crashed
    # runs is a floor on the crash, not on the sampling.
    if r.returncode != 0:
        return None, (f"participant {p.name} exited with code {r.returncode} "
                      f"during a replicate run; its exports.json is the output "
                      f"of a FAILED run and cannot define a noise floor. "
                      f"stderr tail: {_output_tail(r)}")
    try:
        return InterfaceData.from_json(ep), None
    except Exception as e:
        return None, f"participant {p.name} bad exports.json: {e}"


def _residual_of(new: dict, prev: dict) -> float:
    """The driver's stop statistic (stop_statistic) on two sets of exports, {side: (InterfaceData, flat vector)}
    for the replicate and {side: flat vector} (or the same pairs) for what it is compared against: the same
    expression the loop stops on, so the noise floor and the convergence test cannot drift apart."""
    ex = {n: v[0] for n, v in new.items()}
    nf = {n: v[1] for n, v in new.items()}
    pf = {n: (v[1] if isinstance(v, tuple) else v) for n, v in prev.items()}
    stat, _ch = stop_statistic(ex, nf, pf)
    return stat


def _repeat_change(p: "Participant", ifd, ref: np.ndarray) -> float:
    """THE STOP TEST'S OWN MEASURE of a repeat: the largest over the fields of `p`'s export its partners receive of
    ||g_repeat - g_last|| / ||g_repeat|| in the exact L2 norm on the export's declared cells (_field_change), the
    repeat `ifd` against the last iteration's raw export `ref`; a field exactly zero in the repeat and not in the last
    export changed without bound (inf), one exactly zero in both did not change (0)."""
    got = _stack(ifd)
    w = _export_weights(p.name, ifd)
    worst = 0.0
    for _nm, (nb, ob) in _field_pairs(ifd, got, np.asarray(ref, float), 0, _PASSED.get(p.name)).items():
        c = _field_change(nb, ob, w)
        if c is None:
            c = 0.0 if np.array_equal(np.asarray(nb), np.asarray(ob)) else float("inf")
        worst = max(worst, float(c))
    return worst


def _repeat_probe(participants: list[Participant], last_imports: dict[str, str],
                  raw_last: dict[str, np.ndarray], tol: float = 0.0, measured: Optional[dict] = None) -> list[str]:
    """One more run of each participant on the imports its last iteration read,
    compared with the export that iteration produced, LIKE WITH LIKE: the repeat's change in the stop test's own
    measure (_repeat_change) against the stop test's own bound `tol` (math review 7 Nov 2026, B: until then the
    largest pointwise difference over the largest value was compared with the declared solver tolerance, a bound on a
    residual, not on a solution's scatter). Returns a finding per participant whose repeat moved, by at least `tol`
    -- the stop test reads the same measure and passes below that scatter only by chance, whatever the iteration
    does; a repeat that did not move (0 under the zero rule) is never named, whatever `tol`; [] when every one repeats
    within it (or cannot be re-run -- a failed probe says nothing). `measured`, when given, receives {participant:
    change} for each participant measured."""
    out: list[str] = []
    for p in participants:
        ref = raw_last.get(p.name)
        text = last_imports.get(p.name)
        if ref is None or text is None:
            continue
        try:
            imp = json.loads(text)
        except (TypeError, ValueError):
            continue
        ifd, err = _invoke(p, imp)
        if err or ifd is None:
            continue
        got = _stack(ifd)
        if got.size != ref.size:
            out.append(f"PARTICIPANT {p.name} IS NOT A FUNCTION OF ITS IMPORTS: run again on "
                       f"the imports its last iteration read, it exported {got.size} numbers "
                       f"where that iteration exported {ref.size}.")
            continue
        try:
            dev = _repeat_change(p, ifd, ref)
        except ValueError:
            continue                                     # an export whose cells cannot be read: nothing measured
        if measured is not None:
            measured[p.name] = dev
        if dev > 0.0 and dev >= float(tol):
            out.append(
                f"PARTICIPANT {p.name} IS NOT A FUNCTION OF ITS IMPORTS: run again on the "
                f"imports its last iteration read, it returned an export {dev:.2%} off that "
                f"iteration's (the stop test's own measure, ||g_repeat - g_last|| / ||g_repeat||, at least the "
                f"tolerance {float(tol):g}), and the stop test, which reads that measure, passes below that "
                f"scatter only by chance, whatever the relaxation. If it samples by "
                f"design (a Monte-Carlo or particle method), re-run with noise_replicates>=2 "
                f"so the driver measures that floor and judges against it. A finite-element "
                f"solve repeats bit for bit, so there the scatter is a defect: look for state "
                f"its inputs do not set -- memory allocated but never initialised (a mask or "
                f"vector built at a size and only partly written), a list where a full-length "
                f"array belongs, an unseeded random draw, a file left by an earlier run.")
    return out


def _measure_noise_floor(participants: list[Participant], replicates: int,
                         imports_for: dict[str, dict], where: str,
                         against: Optional[dict] = None
                         ) -> tuple[Optional[float], Optional[str], list[str]]:
    """Run every participant `replicates` times on the SAME imports and report
    the residual the driver would still see between independent answers.

    Returns (floor, error, notes). `floor` is None when the measurement could
    not be made at all (`error` says why) or when no replicate residual is
    defined (a passed field exactly zero in the replicates: the notes say so,
    and the loop goes on without a measured floor, as it does on such a field).

    WHY REPLICATES AND NOT A STANDARD DEVIATION. The quantity that has to be
    beaten is the residual, and the residual is a normalised difference of two
    export vectors. So the floor is that same expression, evaluated on
    independent answers to one question — no distributional assumption, no
    conversion factor, and directly comparable to the number the loop reports.

    `against` decides WHICH comparison, and the two are genuinely different:

      * `against=<the loop's relaxed_prev>` is the faithful one. Each replicate
        is evaluated against the very vector the loop compares to, so the value
        IS the residual the loop reports, measured several times.
      * `against=None` (on the imports of iteration 2, where the previous relaxed
        vector is iteration 1's export and a residual against it measures the
        iteration's own first change, not the noise) evaluates replicates against
        EACH OTHER. That is a LOWER BOUND, not the same number. It was first
        written down here as conservative on the argument that the relaxed
        blend averages noise down — and measuring it showed the
        opposite: the relaxed vector is a lagged average carrying its own
        accumulated noise, and noise that has propagated through a partner over
        earlier iterations is missing from the pairwise figure entirely. On one
        two-participant case the pairwise estimate came out around a third of
        the faithful one. It is used to avoid a pointless long run, never as the
        final word.
    """
    notes: list[str] = []
    draws: list[dict] = []
    for k in range(replicates):
        one: dict[str, np.ndarray] = {}
        for p in participants:
            ifd, err = _invoke(p, imports_for.get(p.name, {}))
            if err:
                return None, f"noise-floor measurement ({where}): {err}", notes
            one[p.name] = (ifd, _stack(ifd))
        if draws and any(one[n][1].size != draws[0][n][1].size for n in one):
            return None, (f"noise-floor measurement ({where}): a participant "
                          f"changed its export size between replicate runs, so "
                          f"no floor can be defined for it"), notes
        draws.append(one)
    if against is not None:
        # THE FAITHFUL MEASUREMENT, available only once the loop has a previous
        # relaxed vector to compare against: repeat the iteration N times from
        # the same state and take the residual it ACTUALLY REPORTS each time.
        # Nothing is modelled — this is the same expression on the same two
        # operands the loop uses.
        vals = [_residual_of(d, against) for d in draws]
        n_ind = len(vals)
    else:
        # AT ITERATION 2 a residual against the previous relaxed vector (iteration 1's export) measures the
        # iteration's own first change, so the measure is the scatter BETWEEN independent answers. That is a LOWER
        # BOUND on the loop's floor and not the same number: in the loop the
        # comparison is against a lagged relaxed average which carries its own
        # accumulated noise, and noise that has propagated through a partner
        # over earlier iterations is not in this at all. It is used to avoid a
        # pointless long run; the verdict is re-judged against the faithful
        # measurement if the loop ends un-converged.
        pairs = [(i, j) for i in range(replicates)
                 for j in range(i + 1, replicates)]
        vals = [_residual_of(draws[i], draws[j]) for i, j in pairs]
        n_ind = len(pairs)
    # THE BOUND IS THE LARGEST REPLICATE RESIDUAL (8A D4, 7 Nov 2026). It was their mean, and a residual that is all
    # noise lies below its own mean about half the time, so a coupling converged to its floor passed the rule only
    # about half the time; the largest of the samples is a residual the converged loop does report. (Measured with
    # the mean: the same coupling gave 1.2e-03 from three replicates and 9.6e-03 from five.)
    defined = [v for v in vals if v == v]
    if not defined:
        notes.append(f"noise floor not measured ({where}): no replicate residual is defined (a field passed between "
                     f"the sides is exactly zero in the replicates), so the run goes on without a measured floor")
        return None, None, notes
    floor = float(max(defined))
    notes.append(f"noise floor {floor:.3e}: the largest of {len(defined)} replicate residuals ({replicates} replicate "
                 f"runs per participant, {where}"
                 + (f"; {n_ind - len(defined)} undefined, a passed field exactly zero there" if n_ind > len(defined)
                    else "") + ")")
    return floor, None, notes


def _field_inner(A: np.ndarray, B: np.ndarray, w) -> float:
    """The inner product whose norm is interface_stats.norm, of two (points, columns) arrays: with a mass matrix `w`
    (scipy.sparse; the matrix of the field's declared cells) sum over the columns of A_c^T w B_c / sum(w), the exact
    L2 inner product over the domain's measure; with point weights sum_i w_i A_i . B_i / sum(w); with neither the
    mean over the points of A_i . B_i."""
    if w is None:
        return float(np.sum(A * B)) / A.shape[0]
    if hasattr(w, "tocsr"):
        return float(np.sum(A * (w @ B))) / float(w.sum())
    W = np.asarray(w, float).reshape(-1)
    return float(np.sum(W[:, None] * A * B)) / float(W.sum())


def anderson_update(xs, gs, fields=None, window: int = 5, theta0: float = 0.5) -> np.ndarray:
    """THE ONE ALGORITHM'S STEP, one function for the driver (run_coupling) and the builder's G8
    (the evaluation's reference solver): Anderson acceleration of type II (Walker and Ni 2011, SIAM J. Numer. Anal.
    49, 1715), which is the interface quasi-Newton method IQN-ILS of partitioned coupling (Degroote, Bathe and
    Vierendeels 2009, Comput. Struct. 87, 793), on THE DATA PASSED BETWEEN THE SIDES, each passed physical field
    scaled by its own norm (the per-field scaling of the IQN-ILS family: preCICE's preconditioners scale each data
    field by a norm of its own, its "value" preconditioner by the norm of the field's values).

    anderson_update(xs, gs, fields=None, window=5, theta0=0.5) -> x_next
      xs, gs  sequences of 1-D float arrays of one length, oldest first: the passed data handed to the sides at each
              iteration (x_i) and what the sides returned on them (g_i = G(x_i), before any relaxation); the last
              pair is the current iteration k. Only the last window + 1 pairs are used; nothing is modified.
      fields  [(idx, w)], one entry per passed physical field (a side's values and its normal fluxes each their
              own, and a declared temperature and displacement each their own): idx an integer array (points,
              columns) of the field's positions in the flat state, row by row (a node's components, and the time
              steps of a time history passed at once, in its row); w what the stop test norms the field with
              (tools.interface_stats.norm): the (points, points) consistent mass matrix of its declared cells
              (scipy.sparse; the exact L2 norm), point weights (points,), or None (equal weights). Every position
              of the state lies in exactly one field (ValueError otherwise). None: the whole state is one field with
              equal weights.
      window  m >= 0, the number of differences of past iterations the step fits; 0 is plain relaxation by
              theta0 at every step (a stated parameter: couple()'s default and build_tasks.ANDERSON, 5).
      theta0  the relaxation of a step taken before two iterations exist, and of every step at window 0 (a stated
              parameter, default 1/2).

    THE STEP. With f_i = g_i - x_i over the last m + 1 iterations, dF = [f_(i+1) - f_i], dG = [g_(i+1) - g_i]:
      x_next = g_k - dG gamma,   gamma = argmin sum_j ||(f_k - dF gamma)|_j||_j^2 / s_j^2,
    ||.||_j the stop test's norm of field j and s_j = ||g_k|_j||_j, the stop test's denominator (the norm of the
    field's newest data): the least-squares problem is the sum of the squares of the per-field relative changes
    whose largest the stop test (stop_statistic) compares with the tolerance, so the stop test and the iteration act
    on the same data in the same norm, and neither a field's unit (a factor on its numbers) nor its mesh density
    changes gamma. (Weighted by the stop test's norm, this is Anderson acceleration of the same map in the variables
    in which that norm is the Euclidean one, i.e. with the preconditioner of each field its own norm.) A field
    whose newest data are zero is scaled by its largest norm over the window; one that is zero over the whole
    window adds nothing. The problem is solved by modified Gram-Schmidt in that inner product, each column
    orthogonalised twice, and numpy.linalg.lstsq on the triangular factor (its default cutoff rcond, a stated
    setting). Before two iterations exist, at window 0, and where the step is not finite: x_next = (1 - theta0) x_k
    + theta0 g_k."""
    m = max(int(window), 0)
    X = [np.asarray(v, float).ravel() for v in xs][-(m + 1):]
    Gs = [np.asarray(v, float).ravel() for v in gs][-(m + 1):]
    if not X or len(X) != len(Gs):
        raise ValueError("anderson_update: xs and gs must hold the same, non-zero number of iterations")
    x, g = X[-1], Gs[-1]
    relax = (1.0 - float(theta0)) * x + float(theta0) * g
    n = x.size
    if any(v.size != n for v in X + Gs):
        raise ValueError("anderson_update: every iterate must have the same length")
    if fields is None:
        fields = [(np.arange(n).reshape(n, 1), None)]
    idx = [np.asarray(i, int).reshape(np.shape(i)[0] if np.ndim(i) else 1, -1) for i, _w in fields]
    allpos = np.concatenate([i.ravel() for i in idx]) if idx else np.zeros(0, int)
    if allpos.size != n or (n and not np.array_equal(np.sort(allpos), np.arange(n))):
        raise ValueError("anderson_update: the fields must hold every position of the state exactly once")
    if m == 0 or len(X) < 2 or n == 0:
        return relax
    F = [gi - xi for xi, gi in zip(X, Gs)]
    dF = [F[i + 1] - F[i] for i in range(len(F) - 1)]
    dG = [Gs[i + 1] - Gs[i] for i in range(len(F) - 1)]
    # each field on its own scale: its numbers times 2^-e (exact in binary floating point; e from the field's largest
    # magnitude over the window, so no product overflows), its weight 1 / s_j^2 taken relative to the largest
    from tools.interface_stats import norm as _norm
    J, E, S = [], [], []
    for (I, (_i, w)) in zip(idx, fields):
        big = max(float(np.max(np.abs(v[I]))) for v in X + Gs)
        if not (np.isfinite(big) and big > 0.0):
            continue                                       # zero over the whole window (or not finite): no data
        e = int(np.frexp(big)[1])

        def _n(v, I=I, e=e, w=w):
            a = np.ldexp(v[I], -e)
            return _norm(a, mass=w) if hasattr(w, "tocsr") else _norm(a, w)
        s = _n(g)
        if not s > 0.0:
            s = max(max(_n(v) for v in X), max(_n(v) for v in Gs))
        if not (np.isfinite(s) and s > 0.0):
            continue
        J.append((I, w))
        E.append(e)
        S.append(s)
    if not J:
        return relax
    s_ref = min(S)
    om = [(s_ref / s) ** 2 for s in S]

    def split(v):
        return [np.ldexp(v[I], -e) for (I, _w), e in zip(J, E)]

    def ip(U, V):
        return sum(o * _field_inner(u, v_, w) for o, u, v_, (_I, w) in zip(om, U, V, J))

    cols = [split(d) for d in dF]
    nc = len(cols)
    Q, R = [], np.zeros((nc, nc))
    for a in range(nc):
        v = cols[a]
        for _twice in range(2):
            for b in range(a):
                c = ip(Q[b], v)
                R[b, a] += c
                v = [vj - c * qj for vj, qj in zip(v, Q[b])]
        r = float(np.sqrt(max(ip(v, v), 0.0)))
        R[a, a] = r
        Q.append([vj / r for vj in v] if r > 0.0 else [0.0 * vj for vj in v])
    rhs = split(F[-1])
    c = np.zeros(nc)
    for _twice in range(2):
        for b in range(nc):
            cb = ip(Q[b], rhs)
            c[b] += cb
            rhs = [rj - cb * qj for rj, qj in zip(rhs, Q[b])]
    try:
        gamma = np.linalg.lstsq(R, c, rcond=None)[0]
    except np.linalg.LinAlgError:
        return relax
    x_new = g - sum(ga * d for ga, d in zip(gamma, dG))
    return x_new if np.all(np.isfinite(x_new)) else relax


class _Anderson:
    """The driver's history for anderson_update: the last window + 1 iterations (x_i the passed data handed to the
    sides, g_i what they returned), its window m and its first relaxation beta (theta0). The one algorithm of the
    driver (decision E2, 7 Nov 2026), for every exchange, scalar or vector."""

    def __init__(self, m: int = 5, beta: float = 0.5):
        self.m, self.beta = int(m), float(beta)
        self.xs: list = []
        self.gs: list = []

    def last_residual(self):
        """The last fixed-point residual f = g - x the algorithm was given, or None."""
        return (self.gs[-1] - self.xs[-1]) if self.xs else None

    def step(self, x: np.ndarray, g: np.ndarray, fields=None) -> np.ndarray:
        self.xs.append(np.asarray(x, float).copy())
        self.gs.append(np.asarray(g, float).copy())
        if len(self.xs) > max(self.m, 0) + 1:
            self.xs.pop(0)
            self.gs.pop(0)
        return anderson_update(self.xs, self.gs, fields, self.m, self.beta)


def run_coupling(participants: list[Participant], max_iter: Optional[int] = None,
                 tol: float = 1e-6, accelerator: str = "anderson",
                 theta0: float = 0.5, probe: bool = True,
                 noise_floor: Optional[float] = None,
                 noise_replicates: int = 0,
                 noise_block: int = 3, warm_start: bool = True,
                 window: int = 5, wall_clock: Optional[float] = None) -> CouplingResult:
    """Run a general fixed-point partitioned coupling. Physics-agnostic.

    Each iteration: every participant consumes its partners' latest exports (the passed data as the algorithm
    stepped them), runs, and produces new exports. Converges when the stop test (stop_statistic) passes. Returns
    success=False if not converged within max_iter.

    probe: after the iteration settles, spend ONE extra solve per participant
        measuring whether its answer actually depends on its imports (see
        probe_interface_sensitivity). Turn it off only if that solve is
        genuinely unaffordable — the result then says the question was not asked.

    THE ONE ALGORITHM: Anderson acceleration (type II, the IQN-ILS family of partitioned-coupling libraries) on the
    data passed between the sides (passed_blocks), each physical field scaled by its own norm, for every exchange,
    scalar or vector (anderson_update): the last `window` differences of the residual and of the participants'
    outputs, `theta0` the relaxation of the first step (before two residuals exist). Both are stated algorithm
    parameters. An array no partner receives is handed on as its side exported it. `accelerator` names the algorithm ("anderson"; "auto" and
    "iqn-ils" read the same); no other is run. The loop stops on the stated `tol`, on divergence (a non-finite
    export), or at a limit the caller states (`max_iter` iterations, `wall_clock` seconds); it holds no budget of its
    own. (A participant call's own `timeout`, a parameter of each participant, guards against a hung process.)
    When the loop ends, each participant's work directory receives the run's record (COUPLING_RECORD): the size of
    every passed field's change and of its new iterate per iteration, and whether the run converged.

    STOCHASTIC PARTICIPANTS (see the module docstring):
      * `noise_replicates >= 2` measures the residual noise floor by running
        every participant that many times on the same imports, those of
        iteration 2 (each side's partners' first exports): the LARGEST of the
        pairwise replicate residuals. A stated setting with no confidence
        level: the next residual of a loop at its floor exceeds the largest of
        N exchangeable replicates with probability 1/(N + 1).
      * `noise_floor` declares one instead (or raises a measured one), for a
        caller who established it independently.
      * whichever is larger of `tol` and the floor becomes the convergence
        criterion, and once a non-zero floor is in play the stopping statistic
        is the mean of the last `noise_block` residuals rather than a single
        one, so one lucky dip into the noise cannot end the run. `noise_block`
        is a stated parameter (default 3), as `window` and `theta0` are.
      * if the loop still ends un-converged, the floor is RE-MEASURED at the
        final state — the estimate at iteration 2 is taken on the partners'
        first exports, which need not carry the same relative scatter as the
        settled state — this time each replicate against the loop's own
        comparison vector (not pairwise), and the verdict is re-judged against
        it.
        That second measurement is paid only on failure.
    """
    names = [p.name for p in participants]
    # ── coupling graph: an unknown partner name is a SETUP error, not a no-op ──
    # `imports_from` used to be filtered with `if src in exports`, so a typo
    # ("Bee" for "B") silently deleted that edge and the run became a one-way
    # coupling that converged in a few iterations and reported nothing unusual.
    for p in participants:
        unknown = [s for s in p.imports_from if s not in names]
        if unknown:
            return CouplingResult(
                False, 0, float("nan"), {}, [],
                error=(f"participant {p.name}: imports_from names no such "
                       f"participant: {unknown} (participants are {names}). "
                       "Refusing to run: dropping the edge would silently turn "
                       "this into a one-way coupling."),
                graph={"participants": names,
                       "declared_edges": {q.name: list(q.imports_from)
                                          for q in participants}})
        if p.name in p.imports_from:
            return CouplingResult(
                False, 0, float("nan"), {}, [],
                error=f"participant {p.name}: imports_from includes itself.",
                graph={"participants": names,
                       "declared_edges": {q.name: list(q.imports_from)
                                          for q in participants}})
    graph = {"participants": names,
             "declared_edges": {p.name: list(p.imports_from) for p in participants}}

    # ── stage participant data files BEFORE the loop (loud on missing) ──
    for p in participants:
        p.work_dir.mkdir(parents=True, exist_ok=True)
        for df in p.data_files:
            src = Path(df).expanduser()
            if not src.is_file():
                return CouplingResult(
                    False, 0, float("nan"), {}, [],
                    error=f"participant {p.name}: data file not found: {df}",
                    graph=graph)
            dest = p.work_dir / src.name
            if dest.resolve() != src.resolve():
                shutil.copy(src, dest)

    exports: dict[str, InterfaceData] = {}      # latest relaxed exports per participant
    relaxed_prev: dict[str, np.ndarray] = {}
    prev_blocks: dict[str, dict[str, np.ndarray]] = {}
    accelerator = str(accelerator or "anderson").strip().lower()
    if accelerator not in ACCELERATORS:
        return CouplingResult(False, 0, float("nan"), {}, [], error=accelerator_refusal(accelerator))
    accelerator = "anderson"
    anderson = _Anderson(m=int(window), beta=theta0)
    # the passed data's place in each side's flat export and its fields (set at the first step; an export's layout
    # cannot change, the length checks below stop a run whose layout does)
    passed_layout: Optional[list] = None
    passed_fields: list = []
    accelerator_requested = accelerator
    _t_start = time.monotonic()
    _WEIGHTS.clear()
    _PASSED.clear()
    try:
        _PASSED.update(passed_blocks(participants))
    except ValueError as exc:
        return CouplingResult(False, 0, float("nan"), {}, [],
                              error=f"refused before the first iteration: {exc}", graph=graph)
    _wall = float(wall_clock) if wall_clock else None          # no limit unless the caller states one
    _stop_why = None
    history: list[float] = []
    warnings: list[str] = []
    returncodes: dict[str, int] = {}
    block_residuals: dict[str, float] = {}
    # participant -> list of (imports digest, exports digest) per iteration
    trace: dict[str, list[tuple[str, str]]] = {p.name: [] for p in participants}
    last_imports: dict[str, str] = {}
    nonfinite_hits = 0
    nonfinite_run: dict[str, int] = {}          # participant -> consecutive non-finite exports
    # ── the stochastic branch's state, bound BEFORE _finish so every exit
    # carries it. `floor` and `tol_eff` are rebound below once the floor is
    # measured; _finish reads them at call time, so a late measurement is
    # reported by an early-written return path without any threading.
    notes: list[str] = []
    criterion_notes: list[str] = []
    floor: Optional[float] = None if noise_floor is None else float(noise_floor)
    tol_eff: float = tol
    block: int = 1
    at_floor: bool = False

    warm_seeded: list = []                  # filled at the warm start below; _finish reads it
    # the run's record (COUPLING_RECORD): one entry per iteration whose stop test ran, written by _finish once the
    # loop has started
    crec: list = []
    rec_on: list = [False]
    # each participant's files of a level when the loop starts (COUPLING_LEVELS: _finish records the ones this run wrote)
    levels_before: dict = {}

    def _finish(**kw) -> CouplingResult:
        if rec_on[0]:
            write_coupling_record(participants, crec, bool(kw.get("converged")), int(kw.get("iterations") or 0),
                                  window=int(window), theta0=float(theta0))
            write_levels_record(participants, levels_before, bool(kw.get("converged")),
                                int(kw.get("iterations") or 0))
        if kw.get("converged"):
            for _p in participants:
                _ep = _p.work_dir / "exports.json"
                if _ep.is_file():
                    _COUPLED_EXPORTS[str(_ep.resolve())] = _file_digest(_ep)
                    _COUPLED_STEPS[str(_ep.resolve())] = _stated_n_steps(_p)
                    _COUPLED_MESH[str(_ep.resolve())] = _stated_mesh(_p)
        # (not on an error of the noise-floor measurement: its replicates ran on iteration 2's imports, this run's)
        if kw.pop("warm_note", True) and warm_seeded and kw.get("iterations") == 1 and kw.get("error"):
            kw["error"] = (str(kw["error"]) + f" (iteration 1's imports were a WARM START seeded from the "
                           f"exports.json a previous coupling left in the work directories of "
                           f"{', '.join(warm_seeded)}, not this run's partner output)")
        kw.setdefault("warnings", warnings)
        kw.setdefault("returncodes", returncodes)
        kw.setdefault("block_residuals", block_residuals)
        kw.setdefault("responsiveness", _responsiveness(trace, participants))
        kw.setdefault("responsiveness_detail", _responsiveness_detail(trace, participants))
        kw.setdefault("graph", graph)
        # the last fixed-point residual r = G(x) - x the algorithm was given (small at convergence by definition)
        _rl = anderson.last_residual()
        kw.setdefault("theta", {"mode": "anderson", "window": int(window), "theta0": theta0, "applied": theta0,
                                "residual_norm": None if _rl is None else float(np.linalg.norm(_rl))})
        kw.setdefault("notes", notes)
        kw.setdefault("criterion_notes", criterion_notes)
        kw.setdefault("noise_floor", floor)
        # Only reported once a floor is in play. Naming an effective tolerance
        # on a run that had none would invite anyone checking it to use it.
        kw.setdefault("tol_effective", None if floor is None else tol_eff)
        kw.setdefault("stopped_at_noise_floor", at_floor)
        return CouplingResult(**kw)

    def _bind_floor(measured=None, note=True):
        """tol_eff and the stop rule's window, from the declared floor and a measured one; the criterion note."""
        nonlocal floor, tol_eff, block
        if measured is not None:
            floor = measured if floor is None else max(floor, measured)
        tol_eff = tol if not floor else max(tol, float(floor))
        block = max(1, int(noise_block)) if floor else 1
        if note and floor and tol_eff > tol:
            criterion_notes.append(
                f"CONVERGENCE IS AT THE NOISE FLOOR, NOT AT tol: the requested "
                f"tol={tol:.1e} is below the residual noise floor {floor:.3e}, "
                f"which no amount of iterating can cross. The run is judged against "
                f"{tol_eff:.3e} instead, over a block mean of the last {block} "
                f"residuals. ANY TOLERANCE APPLIED TO THIS RESULT — including an "
                f"acceptance tolerance — MUST BE AT LEAST {floor:.3e} RELATIVE.")

    # THE NOISE FLOOR IS MEASURED ON REAL IMPORTS (8A D4, 7 Nov 2026): at the end of iteration 1, on the imports
    # iteration 2 hands out (each side's partners' first exports). It was measured before the loop on empty imports,
    # where every side runs its own iteration-1 fallback, which a sampled side may answer without sampling at all
    # (measured on the DSMC tier-2 fixture: a floor of exactly 0 before the loop, 6.7e-02 at the final state).
    _bind_floor(note=not (noise_replicates and noise_replicates >= 2))     # a declared floor binds from the start

    # WARM START FROM A PREVIOUS RUN'S EXPORTS. A level k+1 coupling run in the
    # same work directories finds level k's converged exports.json there; seeding
    # iteration 1's IMPORTS with it starts the fixed-point iteration next to its
    # answer instead of at nothing (each participant maps the coarse samples onto
    # its own nodes, as the served contracts do). Only the imports are seeded: the
    # relaxation state still starts at iteration 1 from the new exports, so a
    # changed point count between levels is never relaxed against. Measured on a
    # manufactured 4C+FEniCSx thermo-elastic pair: 55 iterations cold at every
    # level; recorded runs reached level 2 or 3 and ran out of wall clock.
    warm_seeded = []
    stale_skipped = []
    shape_skipped = []
    same_mesh_skipped = []
    for p in (participants if warm_start else []):
        ep = p.work_dir / "exports.json"
        if not ep.is_file():
            continue
        # A STANDALONE RUN'S EXPORT IS NOT A PREVIOUS LEVEL'S STATE. Measured: a ladder was
        # seeded from a side's standalone exports.json (another time-window length), failed at
        # iteration 1 on the partner's length guard, and the reply named the partner.
        if _COUPLED_EXPORTS.get(str(ep.resolve())) != _file_digest(ep):
            try:                          # named only where the old rule would have seeded from it
                _sv = _stack(InterfaceData.from_json(ep))
                if _sv.size and np.all(np.isfinite(_sv)):
                    stale_skipped.append(p.name)
            except Exception:             # noqa: BLE001 -- an unreadable file seeds nothing either way
                pass
            continue
        try:
            seed = InterfaceData.from_json(ep)
            sv = _stack(seed)
            if sv.size and np.all(np.isfinite(sv)):
                # THE SEED MUST FIT THIS LEVEL: the stated n_steps of the side that wrote it
                # and of every side that reads it.
                _stated = {n for n in [_stated_n_steps(p)] + [_stated_n_steps(q) for q in participants
                                                               if p.name in (q.imports_from or [])]
                           if n is not None}
                _why = _seed_misfit(seed, _stated, _COUPLED_STEPS.get(str(ep.resolve())))
                if _why:
                    shape_skipped.append(f"{p.name} ({_why})")
                    continue
                # THE SEED MUST COME FROM ANOTHER MESH (see _COUPLED_MESH); a mesh neither run
                # states cannot be told apart, so it seeds nothing either
                _was, _now = _COUPLED_MESH.get(str(ep.resolve())), _stated_mesh(p)
                if _was is None or _now is None or _was == _now:
                    same_mesh_skipped.append(p.name)
                    continue
                exports[p.name] = seed
                warm_seeded.append(p.name)
        except Exception:                             # noqa: BLE001 -- a stale file is not an error
            continue
    if warm_seeded:
        notes.append(f"warm start: iteration 1 imports were seeded from the exports.json already in the "
                     f"work directories of {', '.join(warm_seeded)} (the interface state a converged "
                     f"coupling left there, typically the previous mesh level's); the relaxation starts "
                     f"fresh at iteration 1")
    if stale_skipped:
        notes.append(f"no warm start from {', '.join(stale_skipped)}: the exports.json there was not left by "
                     f"a converged coupling (a standalone run writes one too), so iteration 1 starts cold")
    if shape_skipped:
        notes.append(f"no warm start from {'; '.join(shape_skipped)}: the previous level's export does not fit "
                     f"this level's window, so the sides that read it start cold at iteration 1")
    if same_mesh_skipped:
        notes.append(f"no warm start from {', '.join(same_mesh_skipped)}: the converged exports.json there was "
                     f"made on this same mesh (or on a mesh no config states), and a level seeded with its own "
                     f"answer converges at once, so iteration 1 starts cold")

    raw_last: dict[str, np.ndarray] = {}
    raw_dicts: dict[str, dict] = {}                # each participant's export, as it wrote it
    for p in participants:                         # an earlier run's record is not this run's
        try:
            (p.work_dir / COUPLING_RECORD).unlink(missing_ok=True)
        except OSError:
            pass
    levels_before.update({p.name: level_files_state(p.work_dir) for p in participants})
    rec_on[0] = True
    it = 0
    while True:
        it += 1
        # NO ITERATION BUDGET OF ITS OWN: the loop ends on the stated tolerance (below), on divergence (a non-finite
        # export, below), at the wall clock, or after the max_iter a caller states
        if max_iter is not None and it > int(max_iter):
            it -= 1
            _stop_why = f"after the {int(max_iter)} iterations the caller stated (max_iter)"
            break
        if _wall is not None and it > 1 and time.monotonic() - _t_start > _wall:
            it -= 1
            _stop_why = f"at the wall clock the caller stated ({_wall:g} s) after {it} iterations"
            break
        new_exports: dict[str, InterfaceData] = {}
        for p in participants:
            # assemble imports = latest exports of the partners this participant reads
            imp = {src: exports[src].to_dict() for src in p.imports_from if src in exports}
            imp_text = json.dumps(imp, indent=2, sort_keys=True)
            (p.work_dir / "imports.json").write_text(imp_text)
            last_imports[p.name] = imp_text
            ep = p.work_dir / "exports.json"
            if ep.exists():
                ep.unlink()
            try:
                r = _sandbox.run(p.command, cwd=str(p.work_dir), env=_participant_env(p), capture_output=True,
                                 text=True, timeout=p.timeout, stdin=subprocess.DEVNULL, work_dir=p.work_dir,
                                 solvers=_sandbox.ALL_BACKENDS, purpose=f"coupling participant {p.name}")
            except subprocess.TimeoutExpired:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=(f"participant {p.name} timed out after "
                                      f"{p.timeout}s at iteration {it} — the "
                                      "coupling was killed, no result"))
            except (OSError, ValueError) as e:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=f"participant {p.name} could not be launched: {e}")
            _persist_participant_output(p, r, it)
            returncodes[p.name] = int(r.returncode)
            if not ep.exists():
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=f"participant {p.name} wrote no exports.json "
                                     f"(rc={r.returncode}). stderr tail: {_output_tail(r)}")
            # A NON-ZERO exit code is a failed solve even when exports.json is
            # present: a solver that diverges often writes its last iterate and
            # then aborts. Continuing on that output produced a converged-looking
            # coupling built on a crashed participant.
            if r.returncode != 0:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={n: e.to_dict() for n, e in exports.items()},
                               history=history,
                               error=(f"participant {p.name} exited with code "
                                      f"{r.returncode} at iteration {it}; its "
                                      "exports.json is the output of a FAILED run "
                                      "and must not be coupled on. stderr tail: "
                                      f"{_output_tail(r)}"))
            try:
                new_exports[p.name] = InterfaceData.from_json(ep)
            except Exception as e:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=f"participant {p.name} bad exports.json: {e}")
            # AN EXPORT DECLARES ITS CELLS, AT ITS FIRST APPEARANCE: the stop test's norm is the exact L2 norm on
            # those cells, and what its partners receive must be in it (an empty export is named by the EMPTY stop below)
            if p.name not in _WEIGHTS and _stack(new_exports[p.name]).size:
                try:
                    _WEIGHTS[p.name] = export_mass(new_exports[p.name])
                except ValueError as exc:
                    return _finish(converged=False, iterations=it, residual=float("nan"), exports={}, history=history,
                                   error=f"participant {p.name}'s export at iteration {it} is refused: {exc}")
                _carried = [a for a in sorted(_PASSED.get(p.name, ()))
                            if getattr(new_exports[p.name], a) is None
                            or not np.asarray(getattr(new_exports[p.name], a), float).size]
                if _carried:
                    return _finish(converged=False, iterations=it, residual=float("nan"), exports={}, history=history,
                                   error=(f"participant {p.name}'s export at iteration {it} is refused: its partners "
                                          f"receive {_carried}, which its export does not carry"))
            try:
                raw_dicts[p.name] = json.loads(ep.read_text(errors="replace") or "{}")
            except ValueError:
                raw_dicts[p.name] = {}
            # THE SIDE'S OWN CONSOLE SAYS WHETHER ITS SOLVE SOLVED ITS SYSTEM (solve_residual_fault), judged against
            # the declared solver_tol only where the side declares the test it is of (SOLVER_TEST)
            _dtol = declared_solver_tol(p)
            _dtest = declared_solver_test(p)
            _sf = solve_residual_fault((r.stdout or "") + "\n" + (r.stderr or ""), judged_solver_tol(_dtol, _dtest))
            if _dtol == 0.0 and not any(n_.startswith(f"side {p.name} declares a direct solve") for n_ in notes):
                _m = _SOLVE_LINE.search((r.stdout or "") + "\n" + (r.stderr or ""))
                if _m:
                    notes.append(f"side {p.name} declares a direct solve (solver_tol 0): its served solve line "
                                 f"reads backward error {_m.group(1)} (free rows), {_m.group(2)} (held dofs); the "
                                 f"driver holds no operator to estimate kappa, so it is reported, not judged here")
            elif (_dtol and judged_solver_tol(_dtol, _dtest) is None
                  and not any(n_.startswith(f"side {p.name} declares solver_tol") for n_ in notes)):
                _m = _SOLVE_LINE.search((r.stdout or "") + "\n" + (r.stderr or ""))
                if _m:
                    notes.append(f"side {p.name} declares solver_tol {_dtol:g} but not the test it is of: its served "
                                 f"solve line reads backward error {_m.group(1)} (free rows), {_m.group(2)} (held "
                                 f"dofs), reported, not judged here. Only a solve stopped by ||b - A u||_2 <= "
                                 f"solver_tol ||b||_2, the unpreconditioned relative 2-norm residual of the system on "
                                 f"the dofs no condition holds, with the held values moved to its right-hand side, "
                                 f"from a zero guess there (config.json \"solver_test\": \"{SOLVER_TEST}\"; a test "
                                 f"on a system that keeps the held dofs as rows is another test), bounds the backward "
                                 f"error by solver_tol")
            if _sf:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={n: e.to_dict() for n, e in exports.items()}, history=history,
                               error=_solve_stop(p.name, _sf, it),
                               driver_fault={"kind": "solve", "side": p.name, "iteration": it,
                                             "detail": _sf})
            trace[p.name].append((_digest(imp_text), _digest(ep.read_text(errors="replace")),
                                  _import_columns(imp_text)))
            ifd = new_exports[p.name]
            v = _stack(ifd)
            # An EMPTY export is not a converged one. With nothing in the stacked
            # vector the residual is 0/1e-30 = 0 at iteration 2, so a participant
            # that writes a well-formed but empty interface converges instantly
            # and every value-based check has nothing to look at and says nothing.
            if v.size == 0:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=(f"participant {p.name} exported an EMPTY "
                                      "interface (no values) at iteration "
                                      f"{it} — there is nothing to couple, and an "
                                      "empty exchange would otherwise report a "
                                      "residual of zero"))
            coords = np.asarray(ifd.coordinates, float)
            bad = (not np.all(np.isfinite(v))) or (
                coords.size and not np.all(np.isfinite(coords)))
            if bad:
                nonfinite_hits += 1
                if nonfinite_hits <= _MAX_NONFINITE_WARNINGS:
                    where = "values/fluxes" if not np.all(np.isfinite(v)) else "coordinates"
                    warnings.append(
                        f"{p.name}: non-finite export {where} at iter {it}")
                # A NON-FINITE EXPORT ENDS THE COUPLING, BY NAME. Measured: a run whose side
                # exported NaN flux iterated 150 times (two minutes) to "did not converge ...
                # last residual nan", and a NaN first pass never recovers (see _NONFINITE_STOP).
                nonfinite_run[p.name] = nonfinite_run.get(p.name, 0) + 1
                if nonfinite_run[p.name] >= _NONFINITE_STOP:
                    cols = [name for name, arr in (("values", getattr(ifd, "values", None)),
                                                   ("normal_fluxes", getattr(ifd, "normal_fluxes", None)),
                                                   ("coordinates", ifd.coordinates))
                            if arr is not None and np.asarray(arr, float).size
                            and not np.all(np.isfinite(np.asarray(arr, float)))]
                    return _finish(converged=False, iterations=it, residual=float("nan"),
                                   exports={}, history=history,
                                   error=(f"participant {p.name} exported non-finite "
                                          f"{', '.join(cols) or 'data'} at iteration {it}: the "
                                          "residual and the relaxation carry a non-finite number "
                                          "into every later iteration, so the coupling stops here. "
                                          "Find where that side's own computation produces it -- "
                                          "a division by a zero weight or norm, a solve that "
                                          "failed -- and run that side standalone first."))
            else:
                nonfinite_run[p.name] = 0
            # An export whose length changes between iterations breaks relaxation:
            # numpy either broadcasts a length-1 block up to the new length or
            # raises out of the driver. Neither is a result.
            if p.name in relaxed_prev and v.shape != relaxed_prev[p.name].shape:
                return _finish(converged=False, iterations=it, residual=float("nan"),
                               exports={}, history=history,
                               error=(f"participant {p.name} changed its export "
                                      f"length from {relaxed_prev[p.name].shape[0]} to "
                                      f"{v.shape[0]} at iteration {it} — the exported "
                                      "interface must have the same layout every "
                                      "iteration or relaxation is meaningless"))

        # THE UNAMBIGUOUS LOAD SIGNATURES STOP THE LEVEL EARLY. A side that returns its imported
        # flux with the same sign, about zero or as one value at every node does so at every
        # iterate, whatever the partner sends; a right side never does. Two iterations in a row
        # stop the level there (measured: a negated load ran 73 iterations to a fixed point of
        # another problem before the converged-iterate check below named it). A scale or a
        # profile off is judged on the converged iterate only: an early iterate's rough flux
        # moves the recovery's O(h^2) term.

        # the algorithm on the passed data, and the stop test per passed field (iteration 1 only stores)
        if it == 1:
            for n, ifd in new_exports.items():
                exports[n] = ifd
                relaxed_prev[n] = _stack(ifd)
                prev_blocks[n] = _blocks(ifd)
            history.append(float("nan"))
            if noise_replicates and noise_replicates >= 2:
                _imp2 = {p.name: {s: exports[s].to_dict() for s in p.imports_from if s in exports}
                         for p in participants}
                measured, err, got = _measure_noise_floor(participants, int(noise_replicates), _imp2,
                                                          "on the imports of iteration 2")
                if err:
                    return _finish(converged=False, iterations=it, residual=float("nan"),
                                   exports={}, history=history, error=err, warm_note=False)
                notes.extend(got)
                if measured == 0.0:
                    notes.append(
                        f"noise floor measured as EXACTLY 0 from {noise_replicates} replicate runs on the imports of "
                        f"iteration 2: every replicate residual is zero under the stop test's zero rule (each passed "
                        f"field's change at most REL_FLOOR of its norm). A "
                        f"deterministic solver gives that; a sampled one only when its sampling repeats itself (a seed "
                        f"that does not change between runs), and then the residual measures the repeatability of "
                        f"one draw, not whether the physics settled. Vary the seed between replicates to measure a "
                        f"real floor.")
                _bind_floor(measured)
            continue

        # A participant that changes its export LENGTH between iterations used
        # to reach _relax and raise a bare numpy broadcast ValueError straight
        # out of run_coupling — or, when the new length was 1, broadcast
        # silently and be misreported as a non-convergence with no clue why.
        # Both are the same setup error, so name it here.
        for p in participants:
            m, k = _stack(new_exports[p.name]).size, relaxed_prev[p.name].size
            if m != k:
                return CouplingResult(
                    False, it, float("nan"), {}, history,
                    error=(f"participant {p.name} changed its export size from "
                           f"{k} to {m} at iteration {it}. Every participant must "
                           f"export the SAME number of points, in the same order, "
                           f"every iteration (and keep normal_fluxes present or "
                           f"absent consistently) — the driver relaxes export "
                           f"vectors element by element."),
                    warnings=warnings, notes=notes,
                    criterion_notes=criterion_notes)

        raw_last = {n: _stack(e).copy() for n, e in new_exports.items()}   # before relaxation
        field_changes: list = []
        undefined: dict = {}          # passed quantities whose new iterate is exactly zero: {key: unchanged since}
        it_sizes: dict = {}           # this iteration's sizes for the record: {side.field: (change, norm)}
        # THE ONE ALGORITHM (anderson_update) on THE DATA PASSED BETWEEN THE SIDES: the arrays each side's partners
        # receive (passed_blocks), field by physical field, each scaled by its own norm -- the data the stop test
        # reads, in its norm. An array no partner receives (what a side imposed, exported back) is no part of the
        # iteration: it is handed on as the side exported it.
        if passed_layout is None:
            passed_layout, passed_fields, _off = [], [], 0
            for p in participants:
                _fl = _field_index(new_exports[p.name], _PASSED.get(p.name, set()))
                _pos = np.concatenate([i.ravel() for _nm, i in _fl]) if _fl else np.zeros(0, int)
                _k = 0
                for _nm, i in _fl:
                    passed_fields.append((p.name, _off + _k + np.arange(i.size).reshape(i.shape)))
                    _k += i.size
                passed_layout.append((p.name, _pos, _off))
                _off += _pos.size
        x_all = np.concatenate([relaxed_prev[n][pos] for n, pos, _o in passed_layout])
        g_all = np.concatenate([raw_last[n][pos] for n, pos, _o in passed_layout])
        # each field in the norm the stop test reads it in this iteration (_export_weights, the one rule)
        x_next = (anderson.step(x_all, g_all, [(i, _export_weights(nm, new_exports[nm])) for nm, i in passed_fields])
                  if x_all.size else x_all)
        for p in participants:
            n = p.name
            raw_new = _stack(new_exports[n])
            prev = relaxed_prev[n]
            relaxed = raw_new.copy()
            for _n, pos, off in passed_layout:
                if _n == n:
                    relaxed[pos] = x_next[off:off + pos.size]
            # THE STOP TEST PER PHYSICAL FIELD (stop_statistic, the one definition): for each field this side
            # exchanges (its values, its fluxes), ||g_new - g_prev|| / ||g_new|| in the exact L2 norm on its export's
            # declared cells; the coupling has converged when the largest over every side's fields is below tol
            nb = _blocks(new_exports[n])
            if prev is not None and np.asarray(prev).size == raw_new.size:
                _same: dict = {}
                _st, _ch = stop_statistic({n: new_exports[n]}, {n: raw_new}, {n: prev}, unchanged=_same,
                                          sizes=it_sizes)
                for key, rc in _ch.items():
                    block_residuals[key] = rc
                    if rc is not None:
                        field_changes.append(rc)
                    else:
                        undefined[key] = _same.get(key, False)
            prev_blocks[n] = nb
            # write relaxed values back into the InterfaceData carrier
            ifd = new_exports[n]
            ncomp = ifd.values.size
            ifd.values = relaxed[:ncomp].reshape(ifd.values.shape)
            if ifd.normal_fluxes is not None:
                ifd.normal_fluxes = relaxed[ncomp:].reshape(ifd.normal_fluxes.shape)
            exports[n] = ifd
            relaxed_prev[n] = relaxed
        if it_sizes:
            crec.append({"iteration": it, "sizes": it_sizes})

        if undefined:
            # THE STOP TEST IS UNDEFINED, NOT PASSED: a passed quantity whose new iterate is exactly zero has no
            # relative change (the one rule of an undefined relative quantity: NOT CHECKABLE, never read as 0.0 or as
            # agreement). While it is changing the iteration goes on (this iteration's test does not pass); once it
            # is exactly zero twice running and every other quantity passes the test, nothing more can be learnt by
            # iterating, and the loop stops and says which quantity it could not test
            history.append(float("nan"))
            if all(undefined.values()) and (not field_changes or float(max(field_changes)) < tol_eff):
                return _finish(converged=False, iterations=it, residual=float("nan"), exports={}, history=history,
                               error=(f"the coupling stop test is undefined (NOT CHECKABLE) at iteration {it}: the "
                                      f"new iterate of {', '.join(sorted(undefined))} is exactly zero, as was the "
                                      f"previous one, so its relative change ||g_new - g_old|| / ||g_new|| has no "
                                      f"denominator; every other quantity passed is below {tol_eff:g}. A field "
                                      f"passed between the sides that is zero is not tested, and the test does not "
                                      f"read it as agreement"))
            # (the iteration goes on: the Anderson step below runs as on any iteration whose test does not pass)
        elif not field_changes:
            return _finish(converged=False, iterations=it, residual=float("nan"), exports={}, history=history,
                           error=("no quantity passed between the sides can be tested: each side's partner applies "
                                  + "; ".join(f"{k}: {sorted(v) if v is not None else 'all'}" for k, v in
                                              _PASSED.items())
                                  + " (the field to a Dirichlet side, the flux to a Neumann side), and no export "
                                    "carries it"))
        res = float(max(field_changes)) if (field_changes and not undefined) else float("nan")
        if not undefined:
            history.append(res)
        # `_stat`/`tol_eff` are the plain last-residual-against-tol test unless a
        # noise floor is in play: with floor=None, block is 1 and tol_eff is tol,
        # so this is `res < tol` exactly. (An iteration whose test is undefined does not pass.)
        if not undefined and _stat(history, block) < tol_eff:
            at_floor = bool(floor and tol_eff > tol)
            if nonfinite_hits > _MAX_NONFINITE_WARNINGS:
                warnings.append(f"... {nonfinite_hits - _MAX_NONFINITE_WARNINGS} "
                                "further non-finite export warnings suppressed")
            # Only on the success path: a run that already failed has a finding,
            # and the probe would cost a solve to say something already known.
            # A SEEDED LEVEL THAT CONVERGED AT ONCE TELLS NOTHING: its seed was close enough to be its
            # answer, and a fixed point reached at its second iteration is also what a side that never
            # reads its imports gives. It is run again here from a cold start, in the same call, and the
            # cold run is the level's evidence. (The history holds iteration 1's NaN, so fewer than 3 entries are fewer
            # than tools.result_audit.RESIDUALS_OF_A_CONVERGED_LEVEL = 2 residuals: the one derived count, spec 6.7.)
            if warm_seeded and len(history) < 3 and warm_start:
                cold = run_coupling(participants, max_iter=max_iter, tol=tol,
                                    accelerator=accelerator_requested, theta0=theta0, probe=probe,
                                    noise_floor=noise_floor, noise_replicates=noise_replicates,
                                    noise_block=noise_block, warm_start=False, window=window,
                                    wall_clock=(None if wall_clock is None
                                                else max(float(wall_clock) - (time.monotonic() - _t_start), 1.0)))
                cold.notes.insert(0, (f"re-run cold: seeded from the converged exports of "
                                      f"{', '.join(warm_seeded)}, this level converged at iteration {it}, which "
                                      f"shows nothing, so it was run again from a cold start in this call; the "
                                      f"history and verdict are the cold run's"))
                return cold
            try:
                sens = (probe_interface_sensitivity(participants, last_imports)
                        if probe else {})
            except ProbeRestoreError as _rf:
                return _finish(converged=False, iterations=it, residual=res,
                               exports={n: e.to_dict() for n, e in exports.items()}, history=history,
                               error=_restore_stop(_rf, participants),
                               driver_fault={"kind": "restore", "side": _rf.side, "files": [f for f, _w in _rf.failed],
                                             "level": _stated_level(next((q for q in participants
                                                                          if q.name == _rf.side), None))
                                             if any(q.name == _rf.side for q in participants) else None})
            return _finish(converged=True, iterations=it, residual=res,
                           exports={n: e.to_dict() for n, e in exports.items()},
                           history=history, sensitivity=sens)
        # A RESIDUAL THAT HAS STOPPED FALLING STOPS THE LOOP. Measured: a
        # coupling whose outer boundary condition was never applied iterated 150
        # times at a residual of 3e-2 -- about twelve minutes of a forty-five
        # minute run -- and ended where it stood after twenty. A deterministic
        # fixed-point iteration whose residual no longer falls does not converge
        # by iterating on. Not with a noise floor in play: a sampled participant
        # plateaus by design, and that route re-measures its floor instead.
        # A RESIDUAL THAT STILL FALLS IS NOT A STALL: it goes on while its rate reaches
        # tol within max_iter, and stops, said as what it is, when it cannot.
        # (NO EARLY STOP on a residual judged to stall or to fall too slowly: that rule held numbers of its own --
        # 30 iterations, windows of 10, a ratio of 0.9 -- and the iteration now runs to the max_iter the caller
        # states, NORM_v1)

    if nonfinite_hits > _MAX_NONFINITE_WARNINGS:
        warnings.append(f"... {nonfinite_hits - _MAX_NONFINITE_WARNINGS} further "
                        "non-finite export warnings suppressed")

    # ── did not converge. If a floor was in play, the estimate at iteration 2 was
    # taken on the partners' first exports, which need not carry the same
    # relative scatter as the settled state. Re-measure THERE
    # before calling a stochastic coupling a failure. Paid only on failure.
    last = history[-1] if history else float("nan")
    if noise_replicates and noise_replicates >= 2:
        # The sensitivity probe FIRST, while the work directories still hold
        # what the iteration left: _measure_noise_floor overwrites imports.json
        # and exports.json with replicate content and does not restore them, so
        # a probe run afterwards would compare the participant against a
        # replicate rather than against its own converged answer.
        try:
            sens = (probe_interface_sensitivity(participants, last_imports)
                    if probe else {})
        except ProbeRestoreError as _rf:
            return _finish(converged=False, iterations=len(history), residual=last,
                           exports={n: e.to_dict() for n, e in exports.items()}, history=history,
                           error=_restore_stop(_rf, participants),
                           driver_fault={"kind": "restore", "side": _rf.side, "files": [f for f, _w in _rf.failed],
                                         "level": _stated_level(next((q for q in participants
                                                                      if q.name == _rf.side), None))
                                         if any(q.name == _rf.side for q in participants) else None})
        imports_now = {p.name: {s: exports[s].to_dict()
                                for s in p.imports_from if s in exports}
                       for p in participants}
        measured, err, got = _measure_noise_floor(
            participants, int(noise_replicates), imports_now,
            "final state, against the residual the loop reports",
            against=relaxed_prev)
        if not err:
            notes.extend(got)
            if measured is not None and measured > (floor or 0.0):
                floor = measured
                tol_eff = max(tol, float(floor))
                # THE STATED WINDOW, NOW THAT A FLOOR IS IN PLAY. It is bound at iteration 2 from the floor measured
                # there; one that measured exactly 0, or none, leaves it at 1, and the re-measured floor would then be
                # judged against the last residual alone (measured on the DSMC tier-2 fixture when the floor was
                # measured before the loop: floor 0 there, final floor 6.7e-02, block 1).
                block = max(1, int(noise_block))
            if _stat(history, block) < tol_eff:
                at_floor = True
                criterion_notes.append(
                    f"CONVERGED AT THE RE-MEASURED NOISE FLOOR. The iteration did "
                    f"not reach tol={tol:.1e}, but the residual noise floor "
                    f"measured with the participants in their FINAL state is "
                    f"{floor:.3e}, and the block mean of the last {block} "
                    f"residuals is below it. The residual has stopped measuring "
                    f"the coupling and started measuring the sampler. Any "
                    f"tolerance applied to this result must be at least "
                    f"{floor:.3e} relative.")
                return _finish(
                    converged=True, iterations=it, residual=last,
                    exports={n: e.to_dict() for n, e in exports.items()},
                    history=history, sensitivity=sens)

    # ONE MORE RUN OF EACH SIDE ON THE IMPORTS ITS LAST ITERATION READ. A finite-
    # element solve is a function of its inputs and returns the same export bit for
    # bit; one that does not puts a floor under the residual that no iteration can
    # beat. Measured on one coupled round: every coupling that stalled had a side
    # whose free-dof mask was uninitialised memory -- six runs on one imports.json,
    # six exports 11-92 % apart -- while the pair itself converges in 5-8 iterations
    # when that side is repeatable, and nothing served named it.
    repeat_notes: list[str] = []
    probe_ran = False
    _rep: dict = {}
    if not noise_replicates and floor is None and raw_last:
        repeat_notes = _repeat_probe(participants, last_imports, raw_last, tol=tol_eff, measured=_rep)
        probe_ran = True
    err_msg = (f"did not converge to tol={tol_eff:g}: stopped {_stop_why} (last residual {last:.2e}) — result is "
               f"NOT trustworthy")
    if repeat_notes:
        err_msg += "; " + " ".join(repeat_notes)
    elif probe_ran and not _rep:
        err_msg += ("; no participant could be run again on the imports of its last iteration and measured, so "
                    "nothing is said of scatter in a side")
    elif probe_ran:
        # MEASURED, NOT GUESSED: every side measured was run again on its last imports and
        # returned the same export, so no side measured is noisy and the sampled-estimator
        # route below would only relax the criterion onto a real defect.
        _unmeasured = [p.name for p in participants if p.name not in _rep]
        err_msg += ("; " + ("every participant" if not _unmeasured else
                            f"participant{'s' if len(_rep) > 1 else ''} {', '.join(sorted(_rep))}")
                    + " returned the same export when run again on "
                    "the imports of its last iteration"
                    + (f", to within the tolerance in the stop test's own measure (largest change "
                       f"{max(_rep.values()):.1e})" if max(_rep.values()) > 0.0 else "")
                    + (f" ({', '.join(_unmeasured)} could not be run again or measured: nothing is said of "
                       f"{'it' if len(_unmeasured) == 1 else 'them'})" if _unmeasured else "")
                    + ", so the stall is not scatter in "
                    "one side: look at the exchange itself -- which side imposes what, "
                    "the sign of each exported flux, the order of the interface points")
    return _finish(converged=False,
                   iterations=it,
                   residual=last,
                   exports={n: e.to_dict() for n, e in exports.items()},
                   history=history, error=err_msg)


def probe_interface_sensitivity(participants: list[Participant],
                                last_imports: dict[str, str],
                                delta: float = 1e-3) -> dict[str, dict]:
    """Does each participant's answer ACTUALLY depend on what it is handed?

    Watching the iteration cannot establish this. A participant that never opens
    imports.json but advances some internal state produces a different export
    every iteration, converges, and reads as fully responsive — it was stamped
    trustworthy. One that adds a token 1e-16 multiple of its import to defeat a
    byte-identity test does the same.

    So ask the question directly, twice, after the coupling has settled:

      NOISE   re-run the participant on EXACTLY the imports it last had. A solver
              that is a function of its boundary data returns the same answer. A
              non-zero value here means hidden state or nondeterminism, and a
              fixed-point iteration over such a participant has not converged to
              anything, whatever the residual says. This is the run that catches
              a participant which ignores imports.json while advancing a counter
              — the single-run probe cannot, because its output moves anyway.

      SIGNAL  re-run it again with every exchanged number nudged by `delta`
              relative, and measure how far the answer moves from the NOISE run
              (one further step of whatever internal drift exists, so the two are
              directly comparable).

    S = signal / delta is a finite-difference interface sensitivity; S = 0 means
    the output is not a function of the input at all. Two extra solves per
    participant for the whole coupling.

    WHAT `delta` DECIDES: nothing by itself. The verdict (quality_checks.check_interface_sensitivity) is whether the
    export's relative change is zero in floating point (signal at most REL_FLOOR, i.e. S at most REL_FLOOR / delta),
    which delta cancels out of. delta is the size of the test perturbation, a stated parameter of this measurement
    (1e-3 of each imported number): it lifts the response of any participant whose sensitivity exceeds
    REL_FLOOR / delta (1e-11) above round-off, and a small change of the data it remains. It is not the forward-
    difference step that balances truncation against rounding (sqrt of the output's accuracy times its scale, as the
    boundary check's slope step is): that step estimates the VALUE of a derivative, and as a perturbation here it would
    leave a participant of sensitivity below REL_FLOOR / sqrt(machine epsilon) (7e-7) read as not coupled.

    Runs in place and restores imports.json and exports.json, so the work
    directory is left as the coupling left it. Returns per participant
    {"noise", "signal", "S"} with None where a quantity could not be measured —
    never a number that would read as a pass.
    """
    out: dict[str, dict] = {}

    def _blank(reason):
        return {"noise": None, "signal": None, "S": None, "blocks": {},
                "detail": reason}

    for p in participants:
        if not p.imports_from:
            out[p.name] = _blank("participant declares no imports")
            continue
        ip, ep = p.work_dir / "imports.json", p.work_dir / "exports.json"
        if not ep.exists():
            out[p.name] = _blank("no exports.json left from the run")
            continue
        snapshot = None
        try:
            base_ifd = InterfaceData.from_json(ep)
            saved_exports = ep.read_text()
            saved_imports = last_imports.get(
                p.name, ip.read_text() if ip.exists() else "{}")
            imp = json.loads(saved_imports or "{}")
            # taken before the first perturbed re-run, restored in `finally`
            snapshot = _snapshot_tree(p.work_dir)
        except Exception as e:
            out[p.name] = _blank(f"could not read the run state: {e}")
            continue
        if snapshot is None:
            # NO SNAPSHOT, NO PROBE: a perturbed re-run whose files could not be put back would be left as the level's
            # result
            out[p.name] = _blank("its work directory could not be copied before the probe, so the probe did not run "
                                 "(a perturbed file it could not put back would be left as this level's result)")
            continue

        def _run(text) -> Optional[InterfaceData]:
            try:
                ip.write_text(text)
                if ep.exists():
                    ep.unlink()
                r = _sandbox.run(p.command, cwd=str(p.work_dir), env=_participant_env(p),
                                 capture_output=True, text=True, timeout=p.timeout, stdin=subprocess.DEVNULL,
                                 work_dir=p.work_dir, solvers=_sandbox.ALL_BACKENDS,
                                 purpose=f"coupling participant {p.name} (interface probe)")
                if r.returncode != 0 or not ep.exists():
                    return None
                return InterfaceData.from_json(ep)
            except Exception:
                return None

        try:
            repeat = _run(saved_imports)
            if repeat is None:
                out[p.name] = _blank("the participant did not re-run cleanly")
                continue
            noise = _export_change(repeat, base_ifd)[0]

            touched = False
            for d in imp.values():
                if not isinstance(d, dict):
                    continue
                try:
                    _tv = np.asarray(d.get("values") or [], float)
                    _tscale = float(np.max(np.abs(_tv[np.isfinite(_tv)]))) if _tv.size else 0.0
                except (TypeError, ValueError):
                    _tscale = 0.0
                for key in ("values", "normal_fluxes"):
                    if d.get(key) is None:
                        continue
                    a = np.asarray(d[key], float)
                    if a.size == 0 or not np.all(np.isfinite(a)):
                        continue
                    scale = float(np.max(np.abs(a))) or 1.0
                    # A FLUX AT ROUND-OFF IS NUDGED ON THE TRACE'S SCALE. Nudged relative to
                    # itself it never really moved, and a side that ignores it read as
                    # responsive or unresponsive by chance (measured: 1e-17 fluxes).
                    if key == "normal_fluxes" and _tscale > 0 and scale <= _REL_FLOOR * _tscale:
                        d[key] = (a + delta * _tscale).tolist()
                        touched = True
                        continue
                    # relative nudge, with an absolute floor so exactly-zero
                    # entries still move (a zero import is still an import)
                    d[key] = (a + delta * np.where(np.abs(a) > 0,
                                                   np.abs(a), scale)).tolist()
                    touched = True
            if not touched:
                out[p.name] = {"noise": _f(noise), "signal": None, "S": None,
                               "blocks": {},
                               "detail": "its imports carry no numbers to perturb"}
                continue
            nudged = _run(json.dumps(imp, indent=2, sort_keys=True))
            if nudged is None:
                out[p.name] = {"noise": _f(noise), "signal": None, "S": None,
                               "blocks": {},
                               "detail": "the perturbed run did not complete"}
                continue
            signal, _per_field = _export_change(nudged, repeat)
            # PER BLOCK as well as in total. A participant can hold its physics
            # frozen at a stale value while echoing an imported quantity back in
            # another block: the stacked vector then responds fully and the
            # frozen half is invisible. Demonstrated — the values block was
            # pinned to a constant while normal_fluxes passed the import
            # straight through, and the coupling was stamped trustworthy.
            blocks = {k: _f(v if v is not None else float("nan")) for k, v in _per_field.items()}
            out[p.name] = {"noise": _f(noise), "signal": _f(signal),
                           "S": (None if signal != signal else float(signal) / delta),
                           "blocks": {k: (None if v is None else v / delta)
                                      for k, v in blocks.items()},
                           "detail": ""}
        finally:
            # RESTORE THE WHOLE WORK DIRECTORY, NOT JUST THE TWO JSON FILES.
            #
            # This probe re-runs the participant TWICE — once on its own saved
            # imports, once on imports nudged by `delta` — and used to restore
            # only imports.json and exports.json. Every OTHER file the
            # participant writes was therefore left in the state produced by
            # the PERTURBED run: solution CSVs, VTU dumps, logs, RESULT files.
            # Anything downstream that reads those files reads a solve of a
            # deliberately wrong problem, off by a relative 1e-3, with nothing
            # in the output saying so. Found when a convergence study measured
            # orders 1.98, 0.32, -0.12 off a perturbed dump.
            #
            # The snapshot is taken lazily, only for participants that are
            # actually probed, and only of regular files.
            try:
                ip.write_text(saved_imports)
                ep.write_text(saved_exports)
            except OSError:
                pass
            _failed = []
            if snapshot is not None:
                _failed = _restore_tree(p.work_dir, snapshot)
                shutil.rmtree(snapshot, ignore_errors=True)
            if _failed:
                # A FILE THE RESTORE COULD NOT PUT BACK STOPS THE RUN (ProbeRestoreError): never left as a result
                raise ProbeRestoreError(p.name, p.work_dir, _failed)
    return out


class ProbeRestoreError(RuntimeError):
    """THE PROBE COULD NOT PUT A SIDE FOLDER BACK AS THE LEVEL LEFT IT: `failed` [(file relative to the folder, why)].
    run_coupling stops the level on it, naming the files and the level (a perturbed file is never left as a level's
    result)."""

    def __init__(self, side: str, work_dir, failed: list):
        self.side, self.work_dir, self.failed = side, Path(work_dir), list(failed)
        super().__init__(f"side {side}: " + "; ".join(f"{f} ({w})" for f, w in self.failed))


def _library_names() -> frozenset:
    """The participant library's modules as they lie beside a participant (the set _participant_lib_copy hands over,
    contract_integrity.library_files writes): the probe's snapshot and restore leave them out -- the probe never changes
    them, and the coupling tools' gate checks their sha256 against the server's modules."""
    return frozenset(q.name for q in _PARTICIPANT_LIB.glob("*.py") if q.name != "__init__.py")


def _snapshot_tree(work_dir: Path) -> Optional[Path]:
    """Copy every regular file under `work_dir` into a temp tree, but the participant library's copies at its top
    (_library_names); None where a file cannot be copied, and then the probe does not run (a perturbed file it could
    not put back would be left as the level's result)."""
    lib = _library_names()
    dest = None
    try:
        dest = Path(tempfile.mkdtemp(prefix="openpaso_probe_snap_"))
        for src in work_dir.rglob("*"):
            if not src.is_file():
                continue
            rel = src.relative_to(work_dir)
            if len(rel.parts) == 1 and rel.name in lib:
                continue
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
        return dest
    except OSError:
        if dest is not None:
            shutil.rmtree(dest, ignore_errors=True)
        return None


def _same_bytes(a: Path, b: Path) -> bool:
    try:
        return a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()
    except OSError:
        return False


def _restore_tree(work_dir: Path, snapshot: Path) -> list:
    """Put back everything the snapshot holds; delete what it does not (but the library's copies, which it left out).
    Returns [(file relative to work_dir, why)] of every file it could not put back or delete; [] when the folder holds
    the snapshot's bytes again.

    NEVER SILENT (meas8, 16 Nov 2026: this stopped at the first file it could not write, inside one try, and said
    nothing; the library's copies beside every participant are read-only since f7b9ad2d, so every coupled level was
    left with the perturbed run's files). Every file is tried: one that holds the snapshot's bytes already is left; one
    that cannot be written in place (read-only) is replaced by a copy written beside it and renamed over it, which the
    folder's write permission allows; a file still not restored is returned, and the caller stops the run naming it.
    Files the probe CREATED are removed too -- a stray output from a perturbed solve is as misleading as a modified
    one."""
    lib = _library_names()
    failed, kept = [], set()
    for src in snapshot.rglob("*"):
        if not src.is_file():
            continue
        rel = src.relative_to(snapshot)
        kept.add(rel)
        dst = work_dir / rel
        if dst.is_file() and not dst.is_symlink() and _same_bytes(src, dst):
            continue
        tmp = None
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(src, dst)
            except PermissionError:
                tmp = dst.with_name(f".{dst.name}.openpaso-restore-{os.getpid()}")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
                tmp = None
        except OSError as exc:
            failed.append((str(rel), f"{type(exc).__name__}: {exc.strerror or exc}"))
        finally:
            if tmp is not None:
                try:
                    tmp.unlink()
                except OSError:
                    pass
    for cur in list(work_dir.rglob("*")):
        try:
            if not (cur.is_file() or cur.is_symlink()):
                continue
            rel = cur.relative_to(work_dir)
            if rel in kept or (len(rel.parts) == 1 and rel.name in lib):
                continue
            cur.unlink()
        except OSError as exc:
            failed.append((str(cur.relative_to(work_dir)), f"a file the probe's runs created, not removed "
                                                           f"({type(exc).__name__}: {exc.strerror or exc})"))
    return failed


def _stated_level(p) -> Optional[str]:
    """The level a participant's run states: its ./config.json with the level's OPENPASO_CONFIG_JSON over it ("level")."""
    cfg: dict = {}
    try:
        c = Path(p.work_dir) / "config.json"
        if c.is_file():
            d = json.loads(c.read_text() or "{}")
            if isinstance(d, dict):
                cfg.update(d)
    except (OSError, ValueError):
        pass
    try:
        d = json.loads((getattr(p, "env", None) or {}).get("OPENPASO_CONFIG_JSON") or "{}")
        if isinstance(d, dict):
            cfg.update(d)
    except (TypeError, ValueError):
        pass
    v = cfg.get("level")
    if v in (None, ""):
        v = (getattr(p, "env", None) or {}).get("OPENPASO_LEVEL")          # the level alone, as couple_levels hands it
    return None if v in (None, "") else str(v)


def _restore_stop(e: ProbeRestoreError, participants) -> str:
    """The words of a level the probe's restore stopped (driver_fault "restore")."""
    p = next((q for q in participants if q.name == e.side), None)
    lv = _stated_level(p) if p is not None else None
    return (f"the interface-sensitivity probe re-ran side {e.side} after this level converged, the second time on its "
            f"imports moved by 1e-3 of themselves, and could not put its folder {e.work_dir} back as the level left it: "
            + "; ".join(f"{f} ({w})" for f, w in e.failed[:8])
            + (f"; and {len(e.failed) - 8} more" if len(e.failed) > 8 else "")
            + f". Those files hold the perturbed run's output, not level {lv or '(not stated)'}'s result, so this level "
              f"is not converged and no file of it is a result. Make those files and their folders writable, then "
              f"couple this level again.")


def _f(x) -> Optional[float]:
    return None if x is None or x != x else float(x)


def _import_columns(imp_text: str) -> dict:
    """{"<partner>.<key>": array} for every numeric array in an imports.json text."""
    try:
        data = json.loads(imp_text or "{}")
    except Exception:                                        # noqa: BLE001
        return {}
    out: dict = {}
    if isinstance(data, dict):
        for partner, block in data.items():
            if isinstance(block, dict):
                for key, val in block.items():
                    if isinstance(val, list):
                        try:
                            out[f"{partner}.{key}"] = np.asarray(val, dtype=float).ravel()
                        except (TypeError, ValueError):
                            continue
    return out


def _column_moved(a, b) -> bool:
    """A column moved when it changed by more than round-off of its own scale:
    relaxing a constant column shifts it by a bit, which is no change at all."""
    if a is None or b is None or a.shape != b.shape:
        return True
    scale = max(float(np.abs(a).max(initial=0.0)), float(np.abs(b).max(initial=0.0)), 1e-300)
    return bool(np.abs(a - b).max(initial=0.0) > _REL_FLOOR * scale)


def _responsiveness_detail(trace: dict, participants: list[Participant]) -> dict:
    """WHICH IMPORTED COLUMNS MOVED. A side's export can stay byte-identical while its
    imports change in a column it does not apply: measured, a Neumann side whose partner
    exported the same placeholder flux (1e-10 at every point) every iteration saw only the
    partner's values move under relaxation, and was told its answer did not depend on its
    imports and that it never read imports.json -- it did, and applied the flux."""
    out: dict = {}
    for name, status in _responsiveness(trace, participants).items():
        if status != "unresponsive":
            continue
        hist = trace.get(name) or []
        changed: set = set()
        seen: set = set()
        for a, b in zip(hist, hist[1:]):
            if len(a) < 3 or len(b) < 3 or a[0] == b[0] or a[1] != b[1]:
                continue
            both = set(a[2]) & set(b[2])                     # a column that appears is no change
            seen |= both
            changed |= {k for k in both if _column_moved(a[2][k], b[2][k])}
        # the points and their cells never move; naming them as "unchanged" says nothing
        static = {k for k in seen if k.endswith((".coordinates", ".cells"))}
        if seen:
            out[name] = {"changed": sorted(changed), "unchanged": sorted(seen - changed - static)}
            # WHAT IT RECEIVES (declared_receives): the columns its export must follow
            p = next((q for q in participants if q.name == name), None)
            try:
                recv = declared_receives(p) if p is not None else None
            except ValueError:
                recv = None
            if recv is not None:
                out[name]["received"] = sorted(f"{src}.{a}" for src in p.imports_from for a in recv)
    return out


def _responsiveness(trace: dict[str, list[tuple[str, str]]],
                    participants: list[Participant]) -> dict[str, str]:
    """Did each participant's export ever MOVE when its imports moved?

    The discriminator between a real converged solve and a participant that
    exits 0 having done nothing (or that re-serves a cached answer, or that
    never opened imports.json): compare the byte digest of what it was handed
    with the byte digest of what it produced. A solver whose input changed and
    whose output is byte-identical is not a function of its input.

    A genuinely converged participant does not trip this: its export becomes
    byte-identical only once the imports it is given have also stopped changing,
    and the check only looks at iteration pairs where the imports DID change.

    THE FIRST ARRIVAL CANNOT TELL. The iteration-1 export is made before any import (from the side's own initial
    guess); when the only change of its imports is their first arrival and its export stays the same, it may not read
    them, or what it received may equal its guess: one exchange cannot tell ("imports arrived once"; no blame).
    """
    declared = {p.name: list(p.imports_from) for p in participants}
    out: dict[str, str] = {}
    for name, hist in trace.items():
        if not declared.get(name):
            out[name] = "no imports declared"
            continue
        moved_in = moved_out = arrivals = 0
        for h0, h1 in zip(hist, hist[1:]):
            i0, e0, i1, e1 = h0[0], h0[1], h1[0], h1[1]
            if i0 != i1:
                moved_in += 1
                if e0 != e1:
                    moved_out += 1
                elif len(h0) > 2 and not h0[2]:            # nothing was imported before: the first arrival
                    arrivals += 1
        if moved_in == 0:
            out[name] = "imports never changed"
        elif moved_out == 0 and arrivals == moved_in:
            out[name] = "imports arrived once"
        elif moved_out == 0:
            out[name] = "unresponsive"
        else:
            out[name] = "responsive"
    return out


def _stat(history: list[float], block: int) -> float:
    """The stopping statistic: the last residual, or the mean of the last
    `block` of them once a noise floor is in play.

    Block-averaging is the whole discipline for a stochastic coupling. A single
    residual that dips under the floor says nothing — the noise puts it there
    roughly half the time — so with a floor active the run only stops when a
    WHOLE BLOCK of consecutive residuals averages below it.
    """
    vals = [v for v in history[-block:] if np.isfinite(v)]
    if not vals:
        return float("inf")
    if len(vals) < block:
        # Not enough post-NaN history yet to fill the block; refuse to stop.
        return float("inf")
    return float(sum(vals) / len(vals))
