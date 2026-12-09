"""openPASO's checks of a computed result: one catalogue, one definition per check, and the verified label.

A computed result rests on the solves of n >= 1 codes (sides) on mesh levels l = 1..L (coarse to fine). n = 1 is a
single-code result; n >= 2 is a coupled result whose codes exchange interface data. Every judgment openPASO makes
about the mathematics of such a result is one of the checks below, decided by the function of the same name in this
module. Every tool and the result audit call these functions, so no tool can judge the same property in its own way.
What each tool computes as INPUT (a residual, a statistic, a field's values) comes from the engines (pde_consistency
for the weak residual, conormal_flux for the interface fluxes, catalogue_inputs for a result's files); WHETHER it
passes is decided here.

  solve        every solve, every field: the solve finished and wrote its result; its values are finite; the field
               is not zero everywhere.
  convergence  a result on L >= 3 levels, every field: the levels refine, the size of the field's change between
               consecutive levels falls at every refinement over all levels, and its observed order on the three
               finest levels is at least its formal order minus TAU_P (one-sided); the changes in the weighted
               discrete L2 norm, reported relative to the pooled norm of the two levels (the level change; the
               fine-grid GCI is reported, and judges nothing).
  weak_form    a result on L >= 3 levels, every equation of every field: the normwise backward error of the weak
               form on a fixed family of test functions falls at every refinement and at least at its derived rate
               minus TAU_P, or lies within the bound the discretisation error implies (weak_form); necessary, not
               sufficient.
  boundary     every field with declared Dirichlet data: the field takes those values on its Dirichlet boundary (the
               departure ||u - g|| / ||g||, length-weighted), at the precision its file states its numbers with or
               converging at the formal rate of a trace.
  coupling     n >= 2, every level: the coupling iteration reached its prescribed tolerance (the stop test; no
               iteration budget is held).
  interface    n >= 2, every interface: the traces of the two sides' own fields agree and their own-element
               outward conormal fluxes cancel, and each side's reported interface data (where given at the nodes
               of its interface cells) are its own field's trace and flux, each an exact L2 integral over the
               whole interface on the common refinement of the two sides' interface cells
               (core.interface_refinement, tools/interface_stats.py); each statistic is at most its derived floor at
               the finest level (the coupling tolerance in the stop test's norm for the trace jump and the flux
               mismatch, and the files' printing precision), or every split of it into a part within the floor and
               a discretisation part has that part fall at every refinement and at least at its formal rate minus
               TAU_P between the two finest levels (rate_rule).
  hand_in      every side, every per-level file of point values the result hands in (n = 1 and n >= 2 alike), by one
               construction with reported_trace: the weighted L2 statistic of the file's departure from the level's
               dump read by its own cells at the file's points (with the weights the side declares for them), within
               its floor -- the weighted L2 combination of the per-point floors of the two files' printing and the
               two evaluations' rounding -- at the finest level, or falling at the field's formal rate (the one rate
               rule; hand_in); a file whose values depart by more fails, naming the file, the statistic, its floor
               and its largest single departure.
  slab         every side whose declared problem is 2-D and whose dump is a one-layer slab, read at its bottom face
               (core.catalogue_inputs.slab_reading; n = 1 and n >= 2 alike): where the opposite face is on disk, its
               values agree with the bottom face's at every level within the floor of the files' printing and the
               evaluation's rounding plus twice the solve error the passing convergence check of the same field bounds
               (both faces; the level change adjacent to the level; an assumption, slab); beyond it FAIL; beyond the
               printing floor with no passing convergence check of the field, NOT_CHECKABLE. A field that varies
               through the slab by less than this floor is not seen at this resolution (about 1 to 4 % of the field at
               the level changes of 5e-3 to 2e-2).
  run_log      every side whose run logs hold any code's own lines (n = 1 and n >= 2 alike; run_log): the logs are
               those of the code the side is declared for -- the code it was prepared for in the session, else the
               code its config.json or its served contract names, never read from a log; a log that holds another
               code's own lines and none of the declared code's fails: a result of another code is not that side's.

Every statistic judged by its fall follows ONE RATE RULE (rate_rule): it falls at every refinement and its observed
order between the two finest levels is at least its rate minus TAU_P. A statistic with a derived floor passes when it
lies within the floor at the finest level or when every split of it into a part within the floor and a falling part
passes, fails when none does, and is otherwise NOT_CHECKABLE: within its floor's reach at that resolution.

The weak-form check tests each equation inside the domain with a fixed family of functions that vanish with their
slope on its boundary, the boundary check tests the stated boundary conditions, and the interface check tests the
transmission conditions: each is a necessary condition of the declared problem, none is sufficient.

The outward conormal flux is the natural boundary term of a second-order equation in divergence form,
-div A(grad u) = f: q = -A(grad u) . n with n the side's outward unit normal. For a scalar field (diffusion,
heat conduction) A(grad u) = K grad u; for a displacement (linear elasticity, with the thermal stress in
thermoelasticity) A(grad u) = sigma(u). The interface rule is the same for both: the decisive property is the
divergence form of the equation, not the physics.

Verified label (label): a result is labeled verified if and only if it rests on L >= 3 levels, every check that
applies to it passed, the convergence and weak-form checks passed for every field, and an approving review of its
setup is on record. The label has no checks of its own. n = 1 and n >= 2 differ only in which checks apply:
coupling and interface apply when n >= 2; hand_in applies, for n = 1 and n >= 2 alike, to every side whose result
hands in per-level files of point values, and run_log to every side whose run logs hold a code's own lines. A single solve (L = 1) cannot pass the convergence check and is never
labeled.

Outcomes of every check: PASS, FAIL, NOT_APPLICABLE (the check does not apply to this result, e.g. a field with no
held boundary), NOT_CHECKABLE (it applies, but its input is missing, a quantity it needs is undefined -- its
denominator at the relative zero floor, tools/interface_stats.py -- or the declaration does not say what it needs, or
states it twice and the two statements disagree: a config.json that does not state its problem file unchanged, a
declaration its files or another declaration contradict, such as an element that is not the element of the cells
the files declare (core.catalogue_inputs.undetermined_why; no check then judges against either statement, but that a
check which fails under both readings of contradicted print digits is said as failing:
core.catalogue_inputs.failing_under_every_reading); the
reason says which: the one treatment of "undefined"). Only PASS and NOT_APPLICABLE are compatible with the label, except that the convergence and weak-form checks
must PASS.

Standards: Roache 1998 (Verification and Validation in Computational Science and Engineering, ch. 5); Celik et al.
2008 (J. Fluids Eng. 130, 078001); Oberkampf & Roy 2010 (Verification and Validation in Scientific Computing);
ASME V&V 20-2009; Higham 2002 (Accuracy and Stability of Numerical Algorithms, 2nd ed.); Quarteroni & Valli 1999
(Domain Decomposition Methods for Partial Differential Equations); Ciarlet 1978 and Brenner & Scott 2008 (the formal
orders of Lagrange elements).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from tools.vv_standards import TAU_P, falls, falls_at_rate, finest_pair_order, observed_order

PASS = "PASS"
FAIL = "FAIL"
NOT_APPLICABLE = "NOT_APPLICABLE"
NOT_CHECKABLE = "NOT_CHECKABLE"
STATUSES = (PASS, FAIL, NOT_APPLICABLE, NOT_CHECKABLE)

CHECKS = ("solve", "convergence", "weak_form", "boundary", "coupling", "interface", "hand_in", "slab", "run_log")

def _zero_in_floating_point(value) -> bool:
    """A relative quantity at most the relative zero floor (tools/interface_stats.REL_FLOOR) is zero in floating
    point: its numerator is round-off against its denominator, so no rate can be read from it and none is needed."""
    try:
        from tools.interface_stats import REL_FLOOR
    except ImportError:
        from interface_stats import REL_FLOOR
    return value is not None and value == value and float(value) <= REL_FLOOR


# A result needs this many levels: the observed order needs two differences, hence three solutions.
MIN_LEVELS = 3

# The Grid Convergence Index safety factor for three or more grids with a computed order (Roache 1998, ch. 5;
# Celik et al. 2008, step 5); it scales the reported GCI and decides nothing.
GCI_SAFETY_FACTOR = 1.25


@dataclass
class Check:
    """One check's outcome on one subject (a field of a side, a level, an interface statistic)."""
    name: str                     # one of CHECKS
    subject: str                  # what was judged, in words: "side B, field T", "level 2", ...
    status: str                   # one of STATUSES
    reason: str                   # one sentence: why this status
    numbers: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.name not in CHECKS:
            raise ValueError(f"unknown check {self.name!r}; the catalogue has {CHECKS}")
        if self.status not in STATUSES:
            raise ValueError(f"unknown status {self.status!r}")

    def as_dict(self) -> dict:
        return {"check": self.name, "subject": self.subject, "status": self.status, "reason": self.reason,
                "numbers": self.numbers}


# ── solve ────────────────────────────────────────────────────────────────────────────────────────────────


def solve(subject: str, finished: bool | None, values: Iterable | None, why_not_finished: str = "",
          interior: Iterable | None = None, source: Iterable | None = None, prefactor: float | None = None,
          length: float | None = None, data_zero: bool = False, weights=None, scale: float | None = None,
          scale_says: str = "") -> Check:
    """The solve check of one field of one solve: the solve finished, and the field it left is finite and not zero.

    `finished`: the solve exited without error and wrote its result (None: not known to the caller).
    `values`: the field's values at its nodes (numbers or vectors), None when they could not be read.
    `interior`: the field's values at its nodes inside its domain (not on its boundary), when the caller can tell
    them; None otherwise.
    `source`, `scale`: the source term the field's declared equation states, at the same nodes, and the scale s of the
    operator that maps the field to it (core.catalogue_inputs._ratio_inputs: for every declared equation its
    operator's own scaling, the smallest coefficient of its principal part over L^order, the step operator's for a
    time step; `scale_says` how). With them THE NORM RATIOS of Christian's comment 5 are REPORTED,
        r_p = s ||u||_p / ||f||_p,   p = 2 and infinity,
    the L2 norms the exact ones of the finite-element functions u and f on the level's declared cells (`weights` their
    mass matrix, interface_stats.mass_matrix). (`prefactor` and `length`, where a caller gives them instead: s =
    prefactor / length^2.) THE RATIOS ARE REPORTED AND DECIDE NOTHING: the field's own values decide "finite and not
    zero" (a ratio is zero exactly when the field is zero everywhere, which that test fails), and a ratio of a finite
    field that overflows is reported as it is, not judged (math review of 7 Nov 2026, second pass, B9). Without a
    source, or where the source is zero everywhere (a field driven by its boundary or interface data), no ratio is
    formed.
    A field exactly zero at every node inside its domain while its boundary holds values never solved inside it.
    `data_zero`: every datum the problem declares (source, boundary and interface data) is zero, so its exact
    solution is zero: a field that finished and is finite is then NOT_APPLICABLE (zero is the answer, and there is
    nothing to measure it against).
    Whether the field solves the declared equation is the weak-form check's question.
    """
    if scale is None and prefactor and length:
        try:
            scale = float(prefactor) / float(length) ** 2
        except (TypeError, ValueError, ZeroDivisionError):
            scale = None
    if finished is False:
        return Check("solve", subject, FAIL, "the solve did not finish or wrote no result"
                     + (f": {why_not_finished}" if why_not_finished else ""))
    if values is None:
        return Check("solve", subject, NOT_CHECKABLE, "the field's values could not be read")
    flat = []
    for v in values:
        if isinstance(v, (list, tuple)):
            flat.extend(float(c) for c in v)
        else:
            try:
                flat.extend(float(c) for c in v)            # numpy rows
            except TypeError:
                flat.append(float(v))
    if not flat:
        return Check("solve", subject, NOT_CHECKABLE, "the field has no values")
    bad = sum(1 for x in flat if not math.isfinite(x))
    if bad:
        return Check("solve", subject, FAIL, f"{bad} of {len(flat)} values are not finite (NaN or Inf)",
                     {"non_finite": bad, "values": len(flat)})
    if data_zero:
        return Check("solve", subject, NOT_APPLICABLE, "every datum the problem declares (source, boundary and "
                     "interface data) is zero, so its exact solution is zero: there is no field to measure",
                     {"values": len(flat), "max_abs": max(abs(x) for x in flat)})
    ratios = _norm_ratios(values, source, scale, weights)
    rn = {} if ratios is None else {"ratios": ratios, **({"ratio_scale": scale_says} if scale_says else {})}
    if all(x == 0.0 for x in flat):
        return Check("solve", subject, FAIL, "the field is zero everywhere"
                     + (f" (relative to its source: {_ratios_said(ratios)})" if ratios is not None else ""),
                     {"values": len(flat), **rn})
    if interior is not None:
        inner = []
        for v in interior:
            try:
                inner.extend(float(c) for c in v)
            except TypeError:
                inner.append(float(v))
        if inner and all(x == 0.0 for x in inner):
            return Check("solve", subject, FAIL, f"the field is exactly 0.0 at every one of its {len(inner)} nodes "
                         f"inside its domain while its boundary holds values: the solve did not reach its interior",
                         {"values": len(flat), "interior": len(inner), **rn})
    if ratios is not None:
        return Check("solve", subject, PASS, "finished, finite and not zero everywhere; its norm ratios to its "
                     "source (reported; they decide nothing): " + _ratios_said(ratios),
                     {"values": len(flat), "max_abs": max(abs(x) for x in flat), **rn})
    return Check("solve", subject, PASS, "finished, finite and not zero everywhere",
                 {"values": len(flat), "max_abs": max(abs(x) for x in flat)})


def _rows(values) -> list[list[float]]:
    out = []
    for v in values:
        try:
            out.append([float(c) for c in v])
        except TypeError:
            out.append([float(v)])
    return out


def _is_mass(m) -> bool:
    """Whether `m` is a mass matrix of declared cells (a scipy sparse matrix), not a list of point weights."""
    return hasattr(m, "tocsr") and hasattr(m, "shape")


def _norm_ratios(values, source, scale, weights=None) -> dict | None:
    """{"L2": r_2, "max": r_inf} (see solve), or None when no source is stated, the source is zero everywhere, its
    values are not finite, or the scale is not a positive number. r_2 with the exact L2 norms of field and source on
    the level's declared cells (`weights` their mass matrix, tools.interface_stats.norm), r_inf with the largest length
    per node."""
    if source is None or values is None or not scale:
        return None
    try:
        s_ = float(scale)
        U, F = np.asarray(_rows(values), float), np.asarray(_rows(source), float)
    except (TypeError, ValueError):
        return None
    if not (s_ > 0 and math.isfinite(s_)) or len(U) != len(F) or not len(U):
        return None
    if not np.isfinite(F).all():
        return None
    try:
        from tools.interface_stats import norm as _norm
    except ImportError:
        from interface_stats import norm as _norm
    # the L2 ratio needs the level's declared cells (their mass matrix); without them only the maximum-norm ratio
    w = weights if _is_mass(weights) and weights.shape[0] == len(U) else None
    finf = float(np.max(np.sqrt(np.sum(F * F, axis=1))))
    if finf == 0.0:
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        uinf = float(np.max(np.sqrt(np.sum(U * U, axis=1))))
        l2 = None
        if w is not None:
            fl2 = _norm(F, mass=w)
            l2 = s_ * _norm(U, mass=w) / fl2 if fl2 > 0.0 else None
    return {"L2": l2, "max": s_ * uinf / finf}


def _ratios_said(r: dict) -> str:
    if r.get("L2") is None:
        return (f"s ||u|| / ||f|| is {r['max']:.3g} in the maximum norm (the L2 norm needs the level's declared "
                f"cells)")
    return f"s ||u|| / ||f|| is {r['L2']:.3g} in the L2 norm and {r['max']:.3g} in the maximum norm"


# ── convergence ──────────────────────────────────────────────────────────────────────────────────────────


def _differences(phi: Sequence, w=None, field_norm: float | None = None) -> tuple[list, list]:
    """(d, rel) over the levels coarse to fine: d_i = ||phi_(i+1) - phi_i|| (the weighted discrete L2 norm of the
    change at the points every level shares, interface_stats.norm; a number's absolute change) and rel_i its level
    change ||phi_(i+1) - phi_i|| / S(phi_i, phi_(i+1)) (interface_stats.level_change, None where S is zero relative
    to `field_norm`). Each entry of `phi` is a number, or the field at the same points as rows (a vector field
    counts by its length per point; `w` the mass matrix of the declared cells those points are the nodes of -- the
    exact L2 norm -- or a point set's quadrature weights)."""
    try:
        from tools.interface_stats import level_change, norm as _norm
    except ImportError:                                       # src/tools itself on sys.path
        from interface_stats import level_change, norm as _norm
    rows = [np.asarray(v if isinstance(v, (list, tuple, np.ndarray)) else [v], float) for v in phi]
    rows = [r.reshape(len(r), -1) for r in rows]
    field = any(isinstance(v, (list, tuple, np.ndarray)) for v in phi)
    ww = w if field else None
    mm = ww if _is_mass(ww) else None
    ww = None if mm is not None else ww
    d, rel = [], []
    for a, b in zip(rows, rows[1:]):
        d.append(_norm(b - a, ww, mm))
        rel.append(level_change(b, a, ww, field_norm=field_norm, mass=mm))
    return d, rel


def _rel_floor() -> float:
    try:
        from tools.interface_stats import REL_FLOOR
    except ImportError:                                      # pragma: no cover
        from interface_stats import REL_FLOOR
    return REL_FLOOR


# SETTINGS of Celik's fixed-point iteration for unequal refinement ratios (_order_from): at most CELIK_STEPS steps
# towards |p_new - p| < CELIK_STOP. They decide only whether an observed order is returned: an iteration that does
# not meet the stop test returns none, and the convergence check is then NOT_CHECKABLE with that reason (math review
# of 7 Nov 2026, second pass, B8); they never move an order that is returned.
CELIK_STEPS = 100
CELIK_STOP = 1e-10


def _order_from(d_ab: float, d_bc: float, h3: Sequence) -> tuple[float | None, str]:
    """(p, "") or (None, why): the observed order from the two finest changes of three levels (Roache 1998, ch. 5;
    Celik et al. 2008, eqs. 3-5 with s = 1, iterated for unequal refinement ratios; equal ratios give vv_standards'
    self-convergence order). It assumes the asymptotic range: the changes are dominated by one power of h with the
    same constant on the three levels. For unequal ratios Celik et al. iterate p = (ln(e_ab / e_bc) + ln((r_bc^p - 1)
    / (r_ab^p - 1))) / ln r_bc without a guarantee of convergence: an iterate that has not met the stop test within
    the stated steps (CELIK_STEPS, CELIK_STOP) is no order, and none is returned."""
    if not (d_ab > 0.0 and d_bc > 0.0):
        return None, "a change between the three finest levels is zero"
    r_ab, r_bc = h3[0] / h3[1], h3[1] / h3[2]
    p = math.log(d_ab / d_bc) / math.log(r_bc)
    if abs(r_ab - r_bc) <= _rel_floor() * r_bc:            # equal ratios, to the floating-point zero
        return p, ""
    for _ in range(CELIK_STEPS):              # p = (ln(e_ab / e_bc) + ln((r_bc^p - 1) / (r_ab^p - 1))) / ln r_bc
        try:
            q = math.log((r_bc ** p - 1.0) / (r_ab ** p - 1.0))
        except (ValueError, ZeroDivisionError, OverflowError):
            return None, (f"Celik's iteration for the unequal refinement ratios {r_ab:.6g} and {r_bc:.6g} cannot be "
                          f"evaluated at p = {p:.6g} (a logarithm of a non-positive number, or an overflow)")
        new = (math.log(d_ab / d_bc) + q) / math.log(r_bc)
        if abs(new - p) < CELIK_STOP:
            return new, ""
        p = new
    return None, (f"Celik's iteration for the unequal refinement ratios {r_ab:.6g} and {r_bc:.6g} did not meet its "
                  f"stop test |p_new - p| < {CELIK_STOP:g} within {CELIK_STEPS} steps (last iterate {p:.6g}), so "
                  f"no observed order is returned")


# a level change between the two finest levels at most the relative zero floor: no order is read from it
_STILL = "the field does not change between the two finest levels (zero in floating point)"


def convergence(subject: str, h: Sequence[float], quantities: dict, formal_order: float | None) -> Check:
    """The convergence check of one field over its levels (Grid Convergence Index study, Roache 1998, ch. 5;
    Celik et al. 2008).

    `h`: the representative grid size of every level, coarse to fine, measured from the levels' own nodes
    (interface_stats.mesh_size). `quantities`: {name: (values per level, formal order of that quantity or None for
    the field's, judged[, the mass matrix of the declared cells those points are the nodes of (the exact L2 norm), or
    a point set's quadrature weights[, the field's own domain norm[, the floor of each change]]])}: the values a
    number, or the field at points every level shares as rows. `formal_order`: the order the declared discretisation
    guarantees for the field (vv_standards.formal_order_of); None when it is not known, and then the rate cannot be
    judged (NOT_CHECKABLE).

    THE FLOOR OF EACH CHANGE (batch 10K item 2, decision 12.8.18): what the files' printing alone can put into the
    change d_l between levels l and l + 1, in the same norm, f_l = F_l + F_(l+1) with F_l the bound of the printing of
    level l's field at the points (the caller's: core.catalogue_inputs._printing_floors, u_d ||phi_l|| made a bound: the
    half unit of the printing and the rounding of the evaluation, times the norm of the field's absolute nodal values).
    Where floors are given, the changes are judged by THE ONE RATE RULE WITH FLOORS (rate_rule): a finest change within
    its floor passes (the field does not change by more than its files can print: an exact field, such as plane
    Poiseuille flow in a P2/P1 pair, whose changes are printing noise and read no order), and otherwise every split of
    the changes into a part within the floors and the rest is judged, its orders read by Celik's rule below (the
    worst-case order is reported). Without floors this is the rule below, exactly.

    Per judged quantity, over ALL levels, THE ONE RATE RULE (rate_rule, vv_standards.falls_at_rate): the size of its
    change between consecutive levels, d_i = ||phi_(i+1) - phi_i|| in the L2 norm of its points (exact on declared
    cells), must fall at every refinement (d_(i+1) < d_i: the quantity converges monotonically, the same rule for a
    number, a scalar field and a vector field), and the observed order from the three finest levels (Celik's, below)
    must be at least its formal order minus TAU_P (one-sided: the error of a correct discretisation has no term of
    lower order than h^p, so in the asymptotic range its observed order tends to a value of at least p; a higher order
    (superconvergence, a vanishing leading coefficient) is no defect, a lower one is). Where Celik's iteration returns
    no order (_order_from: for unequal refinement ratios it did not meet its stop test within its stated steps, or it
    cannot be evaluated), a change that falls at every refinement is NOT_CHECKABLE with that reason. The level changes
    d_i / S(phi_i, phi_(i+1)) (interface_stats.level_change) are reported; the last one is THE LEVEL CHANGE of the
    field between the two finest levels. The fine-grid GCI = F_s e / (r^p - 1) with e that level change, p =
    min(p_obs, p_formal), F_s = 1.25, is reported; it is an error estimate and decides nothing.
    """
    hs = [None if x is None else float(x) for x in h]
    if len(hs) < MIN_LEVELS:
        return Check("convergence", subject, NOT_CHECKABLE, f"{len(hs)} level(s); a convergence study needs at "
                     f"least {MIN_LEVELS} (the observed order needs two differences)", {"levels": len(hs)})
    if any(x is None or not (x > 0.0) or not math.isfinite(x) for x in hs):
        # NO MESH SIZES (rate_rule): a change that does not fall at every refinement fails for every refinement
        # ratio of the declared levels; one that falls is not checked, since no ratio is assumed
        grows, within, flat = [], [], []
        judged = [name for name, spec in quantities.items() if spec[2]]
        for name, spec in quantities.items():
            if not spec[2]:
                continue
            d, _rel = _differences(spec[0], spec[3] if len(spec) > 3 else None, spec[4] if len(spec) > 4 else None)
            fl = _per_level(spec[5], len(hs) - 1) if len(spec) > 5 and spec[5] is not None else None
            # no ratio: only whether it falls at every refinement (with the files' printing floor of each change, on
            # every split within it; a finest change within its floor passes, as rate_rule says)
            verdict, info = rate_rule(d, None, floors=fl) if fl is not None else rate_rule(d, None)
            if verdict == FAIL:
                k = info["rises_at"]
                grows.append((f"{name}: {_changes_rise_said(d, info)}" if info.get("floored") else
                              f"{name}: its change does not fall at every refinement (between levels {k + 2}-{k + 3} "
                              f"it is {d[k + 1]:.3e}, not below {d[k]:.3e} between levels {k + 1}-{k + 2})")
                             + ", which no refinement ratio of the declared levels makes a convergence")
            elif info.get("within_floor"):
                within.append(f"{name}: {d[-1]:.2e} within {fl[-1]:.2e}")
            else:
                said_fall = _fall_said_without_rate(d)
                if not said_fall.startswith("falling"):
                    flat.append(f"{name}: {said_fall}")
        if grows:
            return Check("convergence", subject, FAIL, "; ".join(grows), {"h": hs})
        if judged and len(within) == len(judged):
            return Check("convergence", subject, PASS, "its change between the two finest levels lies within the "
                         "floor its files' printing gives it, so it does not change by more than its files can print "
                         f"({'; '.join(within)})", {"h": hs})
        return Check("convergence", subject, NOT_CHECKABLE,
                     ("its change falls at every refinement; " if not flat else
                      f"its change does not fall at every refinement by itself ({'; '.join(flat)}), within the floors of "
                      f"the files' printing; ") +
                     f"NOT CHECKED: no mesh sizes (a level has no positive grid size, and no refinement ratio is "
                     f"assumed)", {"h": hs})
    ratios = [hs[i] / hs[i + 1] for i in range(len(hs) - 1)]
    if any(r <= 1.0 for r in ratios):
        return Check("convergence", subject, FAIL, f"the levels do not refine: refinement factors {ratios}, each "
                     f"must exceed 1 (h must fall from level to level); 1 is the same mesh twice",
                     {"refinement_ratios": ratios})
    h3 = hs[-3:]
    r_bc = h3[1] / h3[2]
    rows, failures, undefined, no_order = [], [], [], []
    reach = []
    for name, spec in quantities.items():
        per_level, q_own, judged = spec[0], spec[1], spec[2]
        wts = spec[3] if len(spec) > 3 else None
        fnorm = spec[4] if len(spec) > 4 else None
        fl = _per_level(spec[5], len(hs) - 1) if len(spec) > 5 and spec[5] is not None else None
        if len(per_level) != len(hs):
            raise ValueError(f"{name}: {len(per_level)} values for {len(hs)} levels")
        d, rel = _differences(per_level, wts, fnorm)
        p_obs, p_why = _order_from(d[-2], d[-1], h3)
        falls_every = all(d[i + 1] < d[i] for i in range(len(d) - 1))
        lc = rel[-1]
        row = {"quantity": name, "observed_order": p_obs, "changes": d, "level_changes": rel,
               "monotone": falls_every, "judged": judged, "level_change": lc,
               **({"order_why": p_why} if p_obs is None else {}), **({"floors": fl} if fl is not None else {})}
        if formal_order is None and q_own is None:
            rows.append(row)
            continue
        p_q = float(formal_order if q_own is None else q_own)
        row["formal_order"] = p_q
        if lc is None:
            # the field is zero relative to its own domain norm on the two finest levels: its change is undefined
            row["note"] = "the level change is undefined (the field is zero in floating point)"
            rows.append(row)
            if judged:
                undefined.append(name)
            continue
        if _zero_in_floating_point(lc):
            row["note"] = _STILL
            rows.append(row)
            continue
        p_use = min(p_obs, p_q) if p_obs is not None else None
        if p_use is not None and p_use > 0.0:
            row["gci_fine"] = GCI_SAFETY_FACTOR * lc / (r_bc ** p_use - 1.0)
        # THE ONE RATE RULE on the changes, with the observed order of the three finest levels (Celik's); with the
        # files' printing floor of each change, on every split of the changes within it (rate_rule), Celik's order
        # read for the worst and the best case
        if fl is None:
            verdict, info = rate_rule(d, p_q, order=p_obs) if p_obs is not None else rate_rule(d, None)
            ok = p_obs is not None and verdict == PASS
        else:
            verdict, info = rate_rule(d, p_q, floors=fl, order_of=lambda a, b: _order_from(a, b, h3)[0])
            ok = verdict == PASS
            row.update(order_worst=info.get("order"), order_best=info.get("order_best"),
                       within_floor=bool(info.get("within_floor")))
        row["in_asymptotic_range"] = bool(ok)
        rows.append(row)
        if judged and not ok:
            floored = fl is not None and info.get("floored")
            if info.get("rises_at") is not None:
                k = info["rises_at"]
                if floored:
                    failures.append(f"{name}: {_changes_rise_said(d, info)}")
                else:
                    failures.append(f"{name}: its change does not fall at every refinement (between levels "
                                    f"{k + 2}-{k + 3} it is {d[k + 1]:.3e}, not below {d[k]:.3e} between levels "
                                    f"{k + 1}-{k + 2})")
            elif verdict == NOT_CHECKABLE and info.get("not_checkable") == FLOOR_REACH:
                reach.append(f"{name}: its change between the two finest levels, {d[-1]:.3e}, is above its "
                             f"printing floor {fl[-1]:.3e}; {_floor_reach_said(info, p_q)}")
            elif p_obs is None or (fl is not None and verdict == NOT_CHECKABLE):
                # NO OBSERVED ORDER of a change that falls at every refinement (Celik's iteration did not meet its
                # stop test, or cannot be evaluated): the rate is not known, so it is not judged (the one treatment of
                # an undefined quantity)
                no_order.append(f"{name}: {p_why or info.get('not_checkable')}")
            elif floored:
                failures.append(f"{name}: its change {_fall_said(d, None, info)} on the three finest levels, below "
                                f"its formal order {p_q:g} - TAU_P {TAU_P:g}")
            else:
                failures.append(f"{name}: observed order {p_obs:.2f} on the three finest levels, below its formal "
                                f"order {p_q:g} - TAU_P {TAU_P:g}")
    nums = {"refinement_ratios": ratios, "quantities": rows, "safety_factor": GCI_SAFETY_FACTOR}
    if formal_order is None and all(r.get("formal_order") is None for r in rows):
        return Check("convergence", subject, NOT_CHECKABLE, "the formal order of the declared discretisation is not "
                     "known, so the rate of convergence cannot be judged", nums)
    def _order_said(r):
        o = r.get("order_worst", r["observed_order"]) if r.get("floors") is not None else r["observed_order"]
        return (f"{r['quantity']}: order {('%.2f' % o) if o is not None else 'n/a'} (formal {r['formal_order']:g})"
                + (f", GCI {100 * r['gci_fine']:.3g} %" if r.get("gci_fine") is not None else ""))
    judged_rows = [r for r in rows if r["judged"] and r.get("formal_order") is not None]
    within = [r for r in judged_rows if r.get("within_floor")]
    still = [r for r in judged_rows if r.get("note") == _STILL]          # zero in floating point: no order is read
    summary = "; ".join(_order_said(r) for r in judged_rows if not r.get("within_floor") and r not in still)
    if failures:
        return Check("convergence", subject, FAIL, "; ".join(failures), nums)
    if reach:
        return Check("convergence", subject, NOT_CHECKABLE, "NOT CHECKED: " + "; ".join(reach), nums)
    if undefined:
        try:
            from tools.interface_stats import why_undefined
        except ImportError:
            from interface_stats import why_undefined
        return Check("convergence", subject, NOT_CHECKABLE, why_undefined(
            f"the level change of {', '.join(undefined)}", 0.0, None) + "; the field is zero on the finest levels",
            nums)
    if no_order:
        return Check("convergence", subject, NOT_CHECKABLE, "its change falls at every refinement; NOT CHECKED: no "
                     "observed order on the three finest levels (" + "; ".join(no_order) + ")", nums)
    if not any(r["judged"] for r in rows):
        return Check("convergence", subject, NOT_CHECKABLE, "no judged quantity", nums)
    if within or still:
        parts = []
        if within:
            said = "; ".join(f"{r['quantity']}: {r['changes'][-1]:.2e} within {r['floors'][-1]:.2e}" for r in within)
            parts.append("its change between the two finest levels lies within the floor its files' printing gives "
                         f"it, so it does not change by more than its files can print ({said})")
        if still:
            said = "; ".join(f"{r['quantity']}: {r['level_change']:.1e}" for r in still)
            parts.append(f"its level change between the two finest levels is zero in floating point ({said})")
        if summary:
            parts.append("the rest falls at every refinement with its observed order on the three finest levels at "
                         f"least its formal order minus TAU_P ({summary})")
        return Check("convergence", subject, PASS, "; and ".join(parts), nums)
    return Check("convergence", subject, PASS, "its change falls at every refinement and its observed order on the "
                 f"three finest levels is at least its formal order minus TAU_P ({summary})", nums)


def _changes_rise_said(d: Sequence[float], info: dict) -> str:
    """The first FAIL condition of the rate rule with floors (rate_rule) on the convergence check's changes, in the
    levels' words: d_i is the change between levels i + 1 and i + 2."""
    i, j = info["rises_at"], info["rises_to"]
    e = info["above_floor"]
    return (f"its changes do not fall at every refinement, however they are split into parts within their printing "
            f"floors and the rest: between levels {j + 1}-{j + 2} the change less its floor, {e[j]:.3e}, is not below "
            f"the change between levels {i + 1}-{i + 2}, {float(d[i]):.3e}")


# ── weak form ────────────────────────────────────────────────────────────────────────────────────────────


def weak_form(subject: str, residuals: Sequence[float], loads: Sequence[float] | None = None,
              h: Sequence[float] | None = None, q: float = 2.0, level_change: float | None = None,
              bound_why: str = "", form_growth: float | None = None, formal_order: float | None = None) -> Check:
    """The weak-form check of one equation of one field with a declared equation.

    `residuals`: per level, THE NORMWISE BACKWARD ERROR OF THE WEAK FORM ON A FIXED FAMILY OF TEST FUNCTIONS
    (tools.pde_consistency.check_equation; Rigal & Gaches 1967, Higham 2002 Thm 7.1, vv_standards.
    normwise_backward_error, the one definition of every residual of an equation, the discrete solve check's too):
    with a_m = a(u_h; v_m), l_m = l(v_m), eta = ||a - l|| / (||A|| ||u_h|| + ||l||), the norm over the family, ||A||
    the norm of the form between the exact L2 norm of u_h and the family's; the zero field reads 1. It is
    NECESSARY, NOT SUFFICIENT: a field solving the equation makes it fall to zero, a field that makes it fall may
    still differ from the solution outside what the family tests. NaN where a level could not be integrated.
    `loads`: ||l|| per level (reported). `q`: THE DERIVED RATE of eta (pde_consistency._expected_rate: the field's
    order on its own cells capped by the declared discretisation's, plus the growth rate rho_A of the norm of the
    level's form, its step operator's for a time step). `form_growth`: that rho_A, ln(||A_L|| / ||A_(L-1)||) /
    ln(h_(L-1) / h_L). `formal_order`: the formal order p the declared discretisation gives the field
    (vv_standards.formal_order_of). `level_change`: the form's unknown's relative level change between the two finest
    levels (pde_consistency._bound_of, the convergence check's level change), or None where the bound does not apply
    (`bound_why` says why).

    THE RATE (the one rate rule, rate_rule): eta falls at every refinement and its observed order between the two
    finest levels is at least q - TAU_P.

    THE BOUND, an alternative pass (decision 12.2, corrected after the math review of 7 Nov 2026, 4e). Where the exact
    solution u satisfies the form itself, A u = l, the residual is l - A u_h = A (u - u_h). The code's ||A|| is the
    norm the exact L2 norm of the field's finite-element function (sqrt(x^T (M / |O|) x), M the mass matrix of its
    declared cells) and the family's root mean square induce, sqrt(lambda_max(A (M / |O|)^-1 A^T) / m)
    (pde_consistency._backward_error_rows), so ||A x|| <= ||A|| ||x|| holds as computed for every x of the field's
    space. The exact u is not in that space: with P the L2-orthogonal projection onto it, A (u - u_h) = A P (u - u_h)
    + a(u - P u; .), the first part at most ||A|| ||u - u_h||. So, dropping ||l|| >= 0 from the denominator, the bound
    holds ASYMPTOTICALLY,
        eta <= ||u - u_h|| / ||u_h|| + O(h^(2k+2)),
    where the second part, a(u - P u; v) = (u - P u, L* v - P L* v), is of that higher order: on conforming spaces with
    smooth coefficients, and on any space for a form that takes the field's values only (the biharmonic form
    (u, D lap^2 v), which integrates no derivative of the field). It is NOT ESTABLISHED on broken spaces for a form that
    takes the field's broken gradient: there a(u - P u; v) carries the face terms sum_F int_F [P u] K grad v . n, of the
    order of the bound itself, and ||A|| grows like 1 / h. a and l are quadratures (degree-5 rules), so A u = l holds
    only up to their quadrature error.

    WHERE THE BOUND APPLIES, all four at once (else the rate alone decides):
    1. The bound is established for the form (decision (b) of 7 Nov 2026; pde_consistency.Form.bound_established): the
       form is exact, the exact solution satisfying it with the declared data alone (Form.exact: every coefficient and
       the load are declared data, and the unknown is the field itself; a form that reads a computed value -- a
       coefficient frozen at the field, another computed field, the previous time step, the field's time history -- is
       not); its coefficients are smooth over the domain (a number, a matrix, or one expression built from the
       coordinates by sums, products, non-negative integer powers and entire functions; a coefficient that differs
       between regions jumps); and it takes the field's values only, or the field lies in a conforming space. A broken
       space with a form that takes the field's gradient gets no bound: there only the rate decides. The caller passes
       level_change None otherwise, and `bound_why` says which condition fails; the verdict text says it.
    2. The levels lie in the asymptotic range, converging AT the declared order, not merely at least at it: the
       convergence check of the same unknown passes and its observed order lies within TAU_P of the declared order on
       both sides (core.catalogue_inputs._bound_needs_convergence; with the printing floors, the best-case order of
       the split too), and its level changes fall at every refinement (pde_consistency._bound_of). A level change
       estimates the discretisation error only where the levels converge at the order the estimate takes
       (Richardson's premise; Roache 1998, ch. 5, whose test of the asymptotic range is two-sided): an observed
       order p_obs above p makes the estimate with p larger than the finest error by the factor (r^p_obs - 1) /
       (r^p - 1), which nothing bounds; within TAU_P it is at most 1.43 at p = 2 and 1.37 at p = 3 (r = 2). Where
       the convergence check passes because its finest change lies within the printing floor (no order read), the
       level change, and so the bound, is of the printing's size: a pass by the bound is then a pass on its own
       merits, and the bound is offered. Measured until B1 (17 Nov 2026): a field 1e15 times too large, whose
       convergence check failed at an observed order of 0.28, passed by the bound its own level change gave it.
    3. eta falls at every refinement, and between the two finest levels at an observed order of at least
       max(rho_A, 0) + TAU_P: beyond the growth of the form's own norm, and never by less than TAU_P (where the form's
       norm falls with refinement, rho_A < 0, as it can on levels that are not nested, a fall slower than TAU_P is still
       no fall; math review of 7 Nov 2026, second pass, B2 (i)). The bound holds for every field, a wrong one too, so its
       size alone cannot tell a field approaching the declared solution (u - u_h -> 0, so eta -> 0) from one
       approaching another function, w (||r|| -> ||A (u - w)||, so eta falls only as 1 / ||A|| grows); the fall beyond
       rho_A can. On a broken space ||A|| grows like 1 / h and every eta falls at about 1, a wrong one too (math review
       M4, rho_A 0.99: a broken P2 field with an interior defect 120 and 310 times its discretisation error read eta
       falling at 0.95 and 0.96, within the plain bound; tests/test_a_broken_field_with_an_interior_defect_fails_the_
       weak_form.py); an order within TAU_P of rho_A is no fall, TAU_P being the tolerance every observed order is read
       with. Measured (7 Nov 2026): the planted 20 % source errors of the tests that the plain bound (eta at most the
       level change) passed -- nine judgments on a notched domain of three regions, an L-shape, a square with an arc
       bite and an L-prism -- fall at -0.06 to 0.39 against rho_A + TAU_P = 0.40 to 0.59, and fail.
    4. eta at the finest level is at most the finest level's error as the level change estimates it,
       level_change / (r^p - 1), r = h_(L-1) / h_L and p the declared formal order (Richardson's estimate, Roache 1998,
       ch. 5; the convergence check's GCI without its factor 1.25). The level change itself is about r^p - 1 times
       that error (7 at p = 3; measured 7.9, math review M5), so comparing eta with it would admit a defect several
       times the discretisation error.
    A defect smaller than the discretisation error passes: no check sees it at that resolution (within the factor
    the observed order's band of condition 2 allows).

    One rule: fewer than three levels -> NOT_CHECKABLE; eta undefined at a level -> NOT_CHECKABLE; zero in floating
    point at the finest level -> PASS; the rate rule -> PASS; the bound (all four conditions above) -> PASS; not
    falling at every refinement -> FAIL for every refinement ratio (rate_rule); falling, without the levels' mesh
    sizes -> NOT_CHECKABLE ("NOT CHECKED: no mesh sizes"); anything else -> FAIL.
    """
    vals = [float(x) for x in residuals]
    r = _level_ratio(h)
    est = _finest_error_estimate(level_change, r, formal_order)
    nums = {"residuals": vals, "rate_expected": q, "loads": None if loads is None else [float(x) for x in loads],
            "level_change": level_change, "bound": est, "form_growth": form_growth, "formal_order": formal_order,
            **({"bound_why": bound_why} if level_change is None and bound_why else {})}
    good = [v for v in vals if v == v]
    if len(vals) < MIN_LEVELS:
        return Check("weak_form", subject, NOT_CHECKABLE, f"{len(vals)} level(s); the rate needs at least "
                     f"{MIN_LEVELS}", nums)
    if len(good) < len(vals):
        return Check("weak_form", subject, NOT_CHECKABLE, f"the weak residual could not be computed or is undefined "
                     f"at {len(vals) - len(good)} of {len(vals)} levels", nums)
    rate = finest_pair_order(good, r) if r is not None else None
    nums["rate"] = rate
    if _zero_in_floating_point(good[-1]):
        return Check("weak_form", subject, PASS, f"the normwise backward error of the weak form on its fixed family "
                     f"of test functions is {good[-1]:.1e} at the finest level: zero in floating point", nums)
    derived = q is not None and q == q
    verdict, info = rate_rule(good, q if derived else None, h)
    if derived and verdict == PASS:
        return Check("weak_form", subject, PASS, f"the normwise backward error of the weak form on its fixed family "
                     f"of test functions falls at every refinement, at rate {rate:.2f} over the two finest levels (at "
                     f"least {q:.3g} - TAU_P), to {good[-1]:.2e}", nums)
    # THE BOUND (conditions 1 and 2 are the caller's: level_change is None where they fail): eta falls at every
    # refinement and beyond the form's own growth by TAU_P, a falling norm counting as no growth (condition 3), and
    # ends within the estimate of the finest level's error (condition 4)
    grows = None if form_growth is None or form_growth != form_growth else float(form_growth)
    beyond = None if grows is None else max(grows, 0.0) + TAU_P
    if est is not None and beyond is not None and falls(good, beyond, r) and good[-1] <= est:
        return Check("weak_form", subject, PASS, f"the normwise backward error of the weak form on its fixed family "
                     f"of test functions falls at every refinement, at rate {rate:.2f} over the two finest levels, "
                     f"beyond the growth {grows:.2f} of the form's own norm"
                     + (" (a norm that falls counts as no growth)" if grows < 0.0 else "")
                     + f" by at least TAU_P, and ends "
                     f"at {good[-1]:.2e}, within the bound the discretisation error implies (eta <= ||u - u_h|| / "
                     f"||u_h||, the finest level's error estimated as the field's level change "
                     f"{float(level_change):.2e} / (r^p - 1) = {est:.2e}, p = {float(formal_order):g} declared)",
                     nums)
    said = _bound_said(good, level_change, est, beyond, rate, r, bound_why, grows)
    if not derived:
        if verdict == FAIL:
            # it does not fall at every refinement: no derived rate is met, whatever it is (rate_rule)
            return Check("weak_form", subject, FAIL, f"the normwise backward error of the weak form on its fixed "
                         f"family of test functions {_fall_said(good, rate, info)}, and ends at {good[-1]:.2e}{said}: "
                         f"a field solving the declared equation makes it fall", nums)
        return Check("weak_form", subject, NOT_CHECKABLE, f"the normwise backward error of the weak form ends at "
                     f"{good[-1]:.2e}{said}; its rate is not derived (the declared discretisation does not give it)",
                     nums)
    if verdict == NOT_CHECKABLE:
        return Check("weak_form", subject, NOT_CHECKABLE, f"the normwise backward error of the weak form falls to "
                     f"{good[-1]:.2e}{said}; NOT CHECKED: no mesh sizes ({_NO_SIZES})", nums)
    return Check("weak_form", subject, FAIL, f"the normwise backward error of the weak form on its fixed family of "
                 f"test functions {_fall_said(good, rate, info)}, below {q:.3g} - TAU_P, and ends at "
                 f"{good[-1]:.2e}{said}; a field solving the declared equation makes it fall at least at {q:.3g}",
                 nums)


def _finest_error_estimate(level_change, r, p) -> float | None:
    """level_change / (r^p - 1): the finest level's error that a level change between the two finest levels gives
    (Richardson's estimate; Roache 1998, ch. 5), r = h_(L-1) / h_L > 1 and p > 0 the declared formal order; None when
    one of them is not known."""
    try:
        lc, rr, pp = float(level_change), float(r), float(p)
    except (TypeError, ValueError):
        return None
    if not (lc == lc and rr > 1.0 and pp > 0.0 and math.isfinite(lc) and math.isfinite(rr) and math.isfinite(pp)):
        return None
    return lc / (rr ** pp - 1.0)


def _bound_said(good, level_change, est, beyond, rate, r, bound_why: str = "", grows: float | None = None) -> str:
    """Why the bound did not pass the weak-form check, in the words of its conditions (weak_form); where it is not
    offered, why not (`bound_why`). `grows`: the form's growth rho_A (a falling norm counts as no growth)."""
    if level_change is None:
        return f" (the bound the discretisation error implies is not offered: {bound_why})" if bound_why else ""
    if est is None:
        return (f" (the bound needs the declared formal order and the two finest levels' mesh sizes to estimate the "
                f"finest level's error from the level change {float(level_change):.2e})")
    if good[-1] > est:
        return (f", above the bound {est:.2e} (the field's level change {float(level_change):.2e} / (r^p - 1), the "
                f"finest level's error it estimates)")
    if beyond is None:
        return (f" (below the bound {est:.2e}, which applies only where eta falls beyond the growth of the form's own "
                f"norm, and that growth is not known)")
    return (f" (below the bound {est:.2e}, which applies only where it falls at every refinement and at an observed "
            f"order of at least the growth of the form's own norm"
            + (" (a norm that falls counts as no growth)" if grows is not None and grows < 0.0 else "")
            + f" plus TAU_P, {beyond:.2f}: a field approaching the declared solution makes it fall so)")


def _per_level(x, n: int) -> list:
    """A floor per level: a sequence of n entries (None where a level has none), or one number for every level."""
    if x is None:
        return [None] * n
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [float(x)] * n
    out = list(x)
    if len(out) != n:
        raise ValueError(f"{len(out)} floors for {n} levels")
    return [None if v is None or not (float(v) == float(v)) else float(v) for v in out]


# Why a statistic with floors is NOT_CHECKABLE when some of its admissible splits pass and some fail (rate_rule)
FLOOR_REACH = "the statistic is within its floor's reach at this resolution"


def rate_rule(vals: Sequence[float], q: float | None, h: Sequence[float] | None = None, floors=None,
              order: float | None = None, order_of=None) -> tuple[str, dict]:
    """THE ONE RATE RULE of every statistic judged by its fall (math review of 7 Nov 2026, 6b; Christian's F2 and
    comment 27: the change falls "during each refinement step"): the weak-form residual, the boundary departure, the
    interface statistics, a peer comparison and the convergence check's level changes, n = 1 and n = 2 alike.
    Returns (status, numbers). m_l is the statistic at level l = 1..L (coarse to fine), q its expected rate and
    r = h_(L-1) / h_L the two finest levels' refinement ratio (_level_ratio: from the levels' declared cells, never
    assumed); an order is read between the two finest levels, as ln(a / b) / ln r (vv_standards.observed_order).

    WITHOUT FLOORS: PASS when m falls at every refinement (m_(l+1) < m_l for l = 1..L-1) and its observed order
    ln(m_(L-1) / m_L) / ln r, or the caller's `order` (the convergence check's three-level order, which handles
    unequal ratios), is at least q - TAU_P (vv_standards.falls_at_rate); FAIL when it does not fall at some
    refinement, for every refinement ratio (the levels are declared refinements, so a statistic that does not fall has
    an observed order <= 0 < q - TAU_P whatever the ratio is; measured on a recorded coupled run: a flux mismatch
    growing 10x, 48x, 203x over the levels went unnamed beside files that declare no mesh sizes), and when it falls
    slower.

    WITH FLOORS (`floors`: the derived floor f_l of each level, what the statistic may hold that does not fall with h:
    the iteration allowance of a trace jump or a flux mismatch, the files' printing precision; one number is every
    level's; a level without a floor has f_l = 0). The statistic is m_l = d_l + n_l: a discretisation part d_l, which
    falls at its rate for a correct result, and a part 0 <= n_l <= f_l within the floor, of which nothing else is
    known. THE ADMISSIBLE SPLITS are therefore every d with e_l <= d_l <= m_l, e_l = max(m_l - f_l, 0), and the rule
    decides on all of them at once (math review of 7 Nov 2026, second pass, B1, option (a)):
      PASS when m_L <= f_L (the finest level lies within its own floor), or when EVERY admissible d falls at its rate:
        e_l > m_(l+1) for every l (the smallest d_l above the largest d_(l+1)), and the worst-case order
        ln(e_(L-1) / m_L) / ln r >= q - TAU_P;
      FAIL when NO admissible d does: some e_j >= m_l with l < j (then d_j >= e_j >= m_l >= d_l, and d does not fall
        from level l to level j), or the best-case order ln(min_(l <= L-1) m_l / e_L) / ln r < q - TAU_P (a d that
        falls at every refinement has d_(L-1) <= min_(l <= L-1) m_l, and d_L >= e_L);
      NOT_CHECKABLE otherwise, with the reason FLOOR_REACH: some admissible splits pass and some fail, and finer levels
        decide.
    Both conditions are exact. If e_j < m_l for every l < j, the split d_L = e_L, d_l = max(e_l, d_(l+1) + delta)
    for l = L-1..1 falls at every refinement and is admissible for a small delta > 0 (each d_l <= m_l, since every
    e_j of a finer level j is below m_l); so the first FAIL condition is the only way that no admissible d falls.
    Judging e alone, the rule until this pass, failed correct statistics and passed slow ones near the floor: e falls
    for every correct statistic only when its discretisation part falls by more than the floor at every refinement,
    d_l - d_(l+1) > f_l, and subtracting the floor inflates the observed order (the referee's M9: a correct statistic
    with d = 1.0e-3, 2.0e-5, 2.5e-6 and n = (f, 0, f), f = 1.9e-5, failed; m = 1e-3, 2e-4, 1e-4, falling at order 1
    against a threshold of 1.6, passed at an apparent order of 3.46 with a floor of 9e-5; both are NOT_CHECKABLE now).

    WITHOUT FLOORS THIS IS THE FIRST RULE, EXACTLY. With f_l = 0, e_l = m_l: the PASS condition reads m_l > m_(l+1)
    for every l with ln(m_(L-1) / m_L) / ln r >= q - TAU_P; the first FAIL condition, m_j >= m_l for some l < j, holds
    exactly when m does not fall at some refinement (a sequence that falls at every refinement has m_j < m_l for every
    l < j, and one that does not fall from k to k + 1 has m_(k+1) >= m_k); and on a sequence that falls,
    min_(l <= L-1) m_l = m_(L-1), so the best-case and the worst-case orders are the one observed order and the second
    FAIL condition is the complement of the PASS condition: no NOT_CHECKABLE remains
    (tests/test_the_rate_rule_decides_on_every_split_within_the_floor.py checks this against falls_at_rate and the
    splits against an exhaustive search). The caller's `order` applies without floors only.

    THE ORDER OF TWO VALUES BY THE CALLER'S RULE (`order_of`, a function of the coarser and the finer of the two finest
    values that returns their order or None; batch 10K item 2): where it is given, every order above is read by it in
    place of ln(a / b) / ln r, with and without floors (the worst case order_of(e_(L-1), m_L), the best case
    order_of(min_(l <= L-1) m_l, e_L)). The convergence check passes Celik's three-level order of two successive level
    changes, which handles unequal refinement ratios (_order_from); for equal ratios it is ln(a / b) / ln r.

    NOT_CHECKABLE also, after the FAIL conditions that need no ratio: when the two finest levels' mesh sizes are not
    known (no ratio is assumed), on one level, and when `q` is None (no formal rate: a statistic that falls for no
    admissible split fails for every formal rate the table gives, each being positive). numbers: "above_floor" e (None
    without floors), "order" the worst-case order (the observed order without floors), "order_best", "rises_at" and
    "rises_to" the levels l < j (0-based) of the first FAIL condition, "within_floor", "not_checkable" why, "floored"
    whether some level's floor is positive (the verdicts then speak of the splits)."""
    v = [float(x) for x in vals]
    n = len(v)
    fl = _per_level(floors, n)
    has_floor = any(f is not None for f in fl)
    if has_floor and order is not None:
        raise ValueError("an order the caller measures is that of a statistic without floors (the convergence check's "
                         "three-level order); a statistic with floors is judged on its admissible splits")
    e = [max(x - (f or 0.0), 0.0) for x, f in zip(v, fl)]          # the smallest admissible d_l
    info: dict = {"above_floor": e if has_floor else None, "order": None, "order_best": None, "rises_at": None,
                  "rises_to": None, "within_floor": False, "not_checkable": None,
                  "floored": any(f is not None and f > 0.0 for f in fl)}     # a positive floor at some level
    if v and has_floor and fl[-1] is not None and v[-1] <= fl[-1]:
        info["within_floor"] = True
        return PASS, info
    if n < 2:
        info["not_checkable"] = "it is given on one level"
        return NOT_CHECKABLE, info
    r = _level_ratio(h)
    if order_of is not None:                              # the caller's rule for the order of two values
        worst = order_of(e[-2], v[-1]) if has_floor else order_of(v[-2], v[-1])
        best = order_of(min(v[:-1]), e[-1]) if has_floor else worst
        if has_floor:
            info["order_best"] = best
    elif has_floor:
        worst = observed_order(e[-2], v[-1], r) if r is not None else None
        best = observed_order(min(v[:-1]), e[-1], r) if r is not None else None
        info["order_best"] = best
    else:
        worst = best = order if order is not None else (observed_order(v[-2], v[-1], r) if r is not None else None)
    info["order"] = worst                                 # reported whether or not it decides
    # NO ADMISSIBLE SPLIT FALLS (for every refinement ratio): a level j whose smallest part e_j is not below the
    # statistic at a coarser level l; without floors the first refinement where m does not fall (l = j - 1)
    for j in range(1, n):
        lo = min(range(j), key=v.__getitem__)
        if not e[j] < v[lo]:
            info["rises_at"], info["rises_to"] = lo, j
            return FAIL, info
    if q is None:
        info["not_checkable"] = "no formal rate is known"
        return NOT_CHECKABLE, info
    if worst is None and best is None:
        info["not_checkable"] = ("the caller's rule reads no order from the two finest values" if order_of is not None
                                 else _NO_SIZES if r is None and order is None else
                                 "the statistic is zero at the finest level, so no order can be read")
        return NOT_CHECKABLE, info
    least = q - TAU_P
    if worst is not None and worst >= least and all(e[i] > v[i + 1] for i in range(n - 1)):
        return PASS, info
    if best is not None and best < least:
        return FAIL, info
    info["not_checkable"] = FLOOR_REACH
    return NOT_CHECKABLE, info


def _fall_said(vals: Sequence[float], rate: float | None, info: dict | None = None) -> str:
    """How a statistic over the levels falls, in words (rate_rule): where no admissible split falls, else its rate
    (the best case over the splits, where floors are stated)."""
    v = [float(x) for x in vals]
    inf = info or {}
    above = inf.get("above_floor") if inf.get("floored") else None
    i = inf.get("rises_at")
    if i is not None:
        j = inf.get("rises_to")
        j = i + 1 if j is None else j
        if above:
            return (f"does not fall at every refinement, however it is split into a part within its floor and the "
                    f"rest: its part above the floor at level {j + 1}, {above[j]:.2e}, is not below the whole "
                    f"statistic at level {i + 1}, {v[i]:.2e} (no rate for any refinement ratio)")
        return (f"does not fall at every refinement: {v[i]:.2e} at level {i + 1}, {v[j]:.2e} at level {j + 1} (no rate "
                f"for any refinement ratio)")
    if above:
        best = inf.get("order_best")
        return (f"falls at rate {'undefined' if best is None else f'{best:.2f}'} at most, however it is split into a "
                f"part within its floor and the rest (the smallest whole statistic of the coarser levels against its "
                f"part above the floor at the finest)")
    return f"falls at rate {'undefined' if rate is None else f'{rate:.2f}'}"


def _level_ratio(h) -> float | None:
    """h_(L-1) / h_L of the two finest levels, from the mesh sizes the levels' declared cells give (Side.h); None when
    they are not both known and positive: a rate is then NOT CHECKABLE (no refinement ratio is assumed)."""
    try:
        hh = [None if x is None else float(x) for x in (h or [])]
    except (TypeError, ValueError):
        return None
    if len(hh) < 2 or hh[-1] is None or hh[-2] is None or not (hh[-1] > 0.0 and hh[-2] > 0.0):
        return None
    return hh[-2] / hh[-1]


_NO_SIZES = ("the mesh sizes of the two finest levels are not known (they are read from the cells each level "
             "declares), so no rate can be measured")


def _fall_said_without_rate(vals) -> str:
    """Whether a statistic of which no rate can be measured falls at every refinement: what is measured (a constant
    within its floor does not, and the rate rule then decides on the splits within the floor, not on a fall)."""
    for k in range(len(vals) - 1):
        if not vals[k + 1] < vals[k]:
            return (f"not falling at every refinement (level {k + 1} to {k + 2}: {vals[k]:.2e} to {vals[k + 1]:.2e})")
    return "falling at every refinement"


# ── coupling ─────────────────────────────────────────────────────────────────────────────────────────────


def coupling(subject: str, converged: bool | None, residual: float | None, tol: float, why_not: str = "") -> Check:
    """The coupling check of one level: the partitioned iteration reached the stated tolerance `tol` (it holds no
    iteration budget: it stops on the tolerance, on divergence, or at a limit the agent states), by THE STOP TEST
    (core.coupling_driver.stop_statistic, one definition for the task text, the driver, the builder's G8 and its noise
    floor): per physical field of the data passed between the sides, the exact L2 norm, on the export's declared
    cells, of the change of the interface iterate divided by the norm of the new iterate, the largest over the
    fields, below tol. Whether the converged data satisfy the transmission conditions is the interface check's
    question."""
    nums = {"residual": residual, "tolerance": tol}
    if converged is None:
        # its reason where the caller states one (a history read with no tolerance to judge it against, batch 10Q
        # item 29), else that it could not be read
        return Check("coupling", subject, NOT_CHECKABLE, why_not or "the iteration history could not be read", nums)
    if not converged:
        return Check("coupling", subject, FAIL, "the coupling iteration did not reach its tolerance"
                     + (f": {why_not}" if why_not else ""), nums)
    return Check("coupling", subject, PASS, "the coupling iteration converged" + (f" to {tol:g}" if tol else ""),
                 nums)


# ── the rule a trace or flux statistic is judged by (interface and boundary) ─────────────────────────────

def _at_bound_or_falling(name: str, subject: str, what: str, values: Sequence[float], q: float | None, floors,
                         bound_says: str, h: Sequence[float] | None, rate_why: str = "") -> Check:
    """One rule for a statistic that vanishes for an exact solution and may hold a derived floor (rate_rule): PASS when
    at the finest level it is within that level's own floor (`floors`: per level, or one number for every level), or
    when every split of it into a part within the floor and a discretisation part has that part fall at every
    refinement and at least at its formal rate `q` minus TAU_P over the two finest levels; FAIL when no split does;
    NOT_CHECKABLE when some do and some do not (within its floor's reach at this resolution), and on one level above
    the floor, where no rate can be shown. `rate_why`: why `q` is not known, from the declaration the caller read
    (the key that is missing); said in place of the element's keys where `q` is None."""
    vals = [float(x) for x in values if x is not None and x == x]
    fl = _per_level(floors, len(vals)) if vals else []
    bound = fl[-1] if fl else None                     # the finest level's own floor
    nums = {"values": vals, "bound": bound, "floors": fl, "rate_expected": q}
    if not vals:
        return Check(name, subject, NOT_CHECKABLE, f"{what}: the statistic could not be computed", nums)
    if bound is not None and vals[-1] <= bound:
        return Check(name, subject, PASS, f"{what}: {vals[-1]:.2e} at the finest level, within {bound_says} "
                     f"({bound:.2e})", nums)
    if _zero_in_floating_point(vals[-1]):
        return Check(name, subject, PASS, f"{what}: {vals[-1]:.1e} at the finest level, zero in floating point",
                     nums)
    above = f"above {bound_says} ({bound:.2e})" if bound is not None else f"with no floor stated ({bound_says})"
    if len(vals) < 2:
        return Check(name, subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e}, {above}, on the one level, where no rate "
                     f"can be measured", nums)
    if q is None:
        # the formal rate follows from the element degree the result declares; without one, a statistic above its
        # floor cannot be judged by its rate (as the convergence check cannot judge an order it is not given)
        return Check(name, subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e} at the finest level, {above}; "
                     + (f"its formal rate is not known: {rate_why}" if rate_why else
                        "the element degree is not declared (config.json \"element\" or \"degree\"), so its formal "
                        "rate is not known"), nums)
    verdict, info = rate_rule(vals, q, h, floors=fl)
    rate = info.get("order")
    nums["rate"] = rate
    nums["above_floor"] = info.get("above_floor")
    if info.get("floored"):
        nums["rate_best"] = info.get("order_best")
    if verdict == PASS:
        return Check(name, subject, PASS, f"{what}: {_falls_at_rate_said(rate, info)}, at least {q - TAU_P:g}", nums)
    if verdict == NOT_CHECKABLE:
        if info.get("not_checkable") == FLOOR_REACH:
            return Check(name, subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e}, {above}; NOT CHECKED: "
                         f"{_floor_reach_said(info, q)}", nums)
        return Check(name, subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e}, {above}, "
                     f"{_fall_said_without_rate(vals)}; NOT CHECKED: no mesh sizes ({_NO_SIZES})", nums)
    return Check(name, subject, FAIL, f"{what}: {_fall_said(vals, rate, info)}"
                 + ("" if info.get("rises_at") is not None else f" over the two finest levels, below {q - TAU_P:g}")
                 + f", and {vals[-1]:.2e} {above}", nums)


def _falls_at_rate_said(rate: float, info: dict) -> str:
    """A statistic that passes the rate rule by its fall, in words (rate_rule): with a positive floor, every split
    within it falls, at the worst-case order."""
    if info.get("floored"):
        return (f"falls at every refinement however it is split into a part within its floor and the rest, at rate "
                f"at least {rate:.2f} over the two finest levels (its part above the floor at the coarser level "
                f"against the whole statistic at the finer)")
    return f"falls at every refinement, at rate {rate:.2f} over the two finest levels"


def _floor_reach_said(info: dict, q: float) -> str:
    """Why a statistic with floors is NOT_CHECKABLE (rate_rule's FLOOR_REACH), in words, with its two orders."""
    w, b = info.get("order"), info.get("order_best")
    return (f"{FLOOR_REACH}: split into a part within its floor and the rest, some splits fall at every refinement at "
            f"rate {q:g} - TAU_P and some do not (over the two finest levels the rate is "
            f"{'undefined' if w is None else f'{w:.2f}'} in the worst case and {'undefined' if b is None else f'{b:.2f}'}"
            f" in the best, against {q - TAU_P:g}); finer levels decide")


# ── boundary ─────────────────────────────────────────────────────────────────────────────────────────────

def boundary(subject: str, values: Sequence[float], precision, rate: float | None = None,
             h: Sequence[float] | None = None, weak: bool = False, rate_why: str = "") -> Check:
    """The boundary check of one field over the levels: the field takes its STATED Dirichlet data g on its Dirichlet
    boundary (faces without stated data are not judged: the caller reports them NOT_CHECKABLE).

    `values`: per level, the departure ||u_h - g|| over the field's held boundary facets (integrated by the facets'
    (k+2)-point Gauss rule; on an arc along the arc's normal lines at the chord points, not exactly), relative to ||g||
    there, or, where g is zero, to the field's norm over its domain (a declared normalisation of the zero reference; a
    vector by its length); None where the level could not be read or the departure is undefined. `precision`: per
    level (or one number for every level), what the field's file can carry by its printing alone (eps times the
    boundary values' own norm, plus the change of g when a coordinate is rounded to the same digits), in the same
    relative norm: the floor of a solve that imposes g at its boundary nodes; the finest level is judged against its
    own. `rate`: the field's formal order p (vv_standards.formal_order_of). A field whose boundary values interpolate g
    at points that are not its nodes converges to g like a trace, at rate p; one that imposes g weakly (`weak`:
    symmetric interior penalty, Nitsche) at rate p - 1/2 (the penalty term controls h^(-1/2) ||u_h - g|| on the
    boundary in the energy norm; Arnold, Brezzi, Cockburn & Marini 2002). Both are lower bounds: p is the field's
    formal order min(element, time, regularity), so for a transient field whose boundary values are imposed at every
    step the trace converges at the element's k + 1, at least p. One rule (_at_bound_or_falling, rate_rule).
    `rate_why`: why `rate` is not known (the missing key the caller's declaration names), said when it is None.
    """
    q = None if rate is None else float(rate) - (0.5 if weak else 0.0)
    if any(v is None or not (v == v) for v in values):
        return Check("boundary", subject, NOT_CHECKABLE, "the departure from the stated data is undefined or could "
                     "not be read at a level (its denominator at the zero floor of the field's own domain norm, or "
                     "no boundary node read)", {"values": list(values)})
    return _at_bound_or_falling("boundary", subject, "the field takes its stated boundary values (its departure "
                                "from them, relative to their norm)", values, q, precision,
                                "the precision its file states", h, rate_why=rate_why)


# ── interface ────────────────────────────────────────────────────────────────────────────────────────────

# The two transmission conditions of a partitioned problem (u_A = u_B and q_A + q_B = 0 on the interface;
# Quarteroni & Valli 1999, sec. 1.2), measured on the COMPUTED FIELDS, and, per side, that the interface data the
# side reports (its trace and flux, from which the per-level interface results are written) are its own field's.
# The formal rate of each for a field of degree k (Ciarlet 1978; Brenner & Scott 2008): a trace converges like
# h^(k+1), a flux like h^k. For a smooth solution on quasi-uniform meshes the maximum-norm error of a Lagrange
# field is O(h^(k+1)), with a factor |log h| for k = 1 (Rannacher & Scott 1982, Math. Comp. 38, 437; Schatz &
# Wahlbin 1982 in 3-D), which bounds the error of its trace on any line and of its values at the boundary nodes;
# the gradient, hence the conormal flux, is O(h^k) in the same norm. Between the two finest levels of a halving
# the log factor lowers an observed rate of 2 by at most log2(log(1/h_fine) / log(1/h_coarse)): 0.32 when the
# coarser of the two levels has h = 1/16, below TAU_P from there on (0.42 at h = 1/8). The fluxes are the outward conormal fluxes q = -A(grad u) . n that each side's own field
# gives: whether the exchange converged is the coupling check's question.
INTERFACE_STATISTICS = {
    "trace_jump": ("the two sides' traces agree", 1),                                          # rate k + 1
    "flux_mismatch": ("the outward conormal fluxes of the two sides' own fields cancel", 0),    # rate k
    "reported_trace": ("the trace this side reports is its own field's", 1),                   # rate k + 1
    "reported_flux": ("the flux this side reports is its own field's outward conormal flux", 0),  # rate k
}


# THE TWO STATISTICS AN ITERATION LEAVES PART OF: the passed quantities of a Dirichlet-Neumann exchange
ITERATED = ("trace_jump", "flux_mismatch")


def iteration_allowance(tol: float | None, norms: tuple | None = None, why_none: str = "") -> tuple[float | None, dict]:
    """THE ITERATION ALLOWANCE, stated here once: the part of a transmission statistic the coupling iteration may
    leave, the stated coupling tolerance tol in the stop test's own norm, for the trace jump and the flux mismatch
    alike (ITERATED). The stop test (core.coupling_driver.stop_statistic) ends the iteration when ||g_new - g_old|| /
    ||g_new|| < tol for each block of the passed data, g_old what one side was handed and imposes, g_new what its
    partner returns for it.
    THE TRACE: the Dirichlet side imposes the trace it was handed, the Neumann side returns its own: the gap between
    the two sides' traces IS the stop test's numerator, so ||u_A - u_B|| < tol ||g_new|| <= tol max(||u_A||, ||u_B||).
    THE FLUX (math review of 7 Nov 2026, 6b, worded after its second pass, B3): the Neumann side applies the flux it
    was handed and its consistent recovery returns it, and the Dirichlet side's consistent recovery returns q_D,new,
    so the iteration part of q_A + q_B is q_D,new - q_handed, the stop test's change of the passed flux block, at most
    tol ||q_D,new|| <= tol max(||q_A||, ||q_B||) at convergence; the own-element fluxes -A(grad u) . n that the
    statistic compares (INTERFACE_STATISTICS) add a discretisation part of order h^k, on matching meshes too, which
    the rule judges above the allowance by its rate (rate_rule).
    On a statistic's scale (the pooled norm S of its two quantities, interface_stats) the bound is tol x max(||a||,
    ||b||) / S(a, b) (at most sqrt(2) tol; 1 + O(tol) times tol for two that agree to tol). Its conditions: matching
    meshes, imposition and recovery in the receiving side's own form (the Dirichlet side's nodes hold the handed
    trace; the Neumann side's consistent recovery returns the handed flux), and the fields of the final iteration. On
    non-matching meshes a statistic adds a transfer part that falls with h; the rule judges what lies above this floor
    by its rate on every split within it (rate_rule). `norms`: (||a||, ||b||) of the statistic's two quantities at a
    level, in its weights. (None, why) when no tolerance is stated or the norms are not given; `why_none`: why the
    tolerance is None where the sides state it but it is not determined (catalogue_inputs.declared_coupling_tol)."""
    nums = {"coupling_tol": tol, "norms": None if norms is None else list(norms)}
    if tol is None:
        return None, {**nums, "why": why_none or "no coupling tolerance is stated"}
    if norms is None or len(norms) != 2 or any(n is None or not math.isfinite(float(n)) for n in norms):
        return None, {**nums, "why": "the two quantities' norms at the level were not read"}
    a, b = float(norms[0]), float(norms[1])
    S = math.sqrt(0.5 * (a * a + b * b))
    if not S > 0.0:
        return None, {**nums, "why": "both quantities are zero"}
    return float(tol) * max(a, b) / S, nums


def interface(subject: str, statistic: str, values: Sequence[float], tol: float | None = None,
              degree: int | None = None, n_points: int = 1, h: Sequence[float] | None = None, says: str | None = None,
              level_change: float | None = None, rate: float | None = None,
              allowance=None, allowance_numbers: dict | None = None,
              why_undefined: str | None = None, precision=None, rate_why: str = "",
              precision_says: str = "printing precision") -> Check:
    """The interface check of one statistic over the levels.

    `statistic` (tools/interface_stats.py, one definition; a vector by its length; S the pooled norm of the two
    quantities compared; every norm the exact L2 norm over the whole interface, integrated on the common refinement
    of the two sides' interface cells by the (k+2)-point Gauss rule of each sub-cell, core.interface_refinement; a
    side's file that reports at a point set, the discrete L2 norm with the weights the side declares for its points):
      trace_jump      ||u_A - u_B|| / S(u_A, u_B), the traces of the two sides' own fields;
      flux_mismatch   ||q_A + q_B|| / S(q_A, q_B), the outward conormal fluxes of the two sides' own fields, each
                      from its own element with its own outward normal;
      reported_trace  ||t_s - u_s|| / S(t_s, u_s), the trace side s reports (at the nodes of its interface cells, or
                      at the points of its file) against its own field's trace;
      reported_flux   ||r_s - q_s|| / S(r_s, q_s), the flux side s reports against the outward conormal flux its
                      own field dump gives (provenance: the reported flux is this side's own field's).
    `values`: the statistic per level, coarse to fine; None where it is undefined (`why_undefined` says why).
    `level_change`: the statistic's OWN quantity's relative change between the two finest levels over the interface
    (interface_stats.level_change; the trace's for a trace statistic, the flux's for a flux statistic; the larger of
    the two sides'). `rate`: the formal rate (vv_standards.formal_order_of: the field's order for a trace,
    the flux's for a flux); else `degree` k of a Lagrange element gives k + 1 and k. `allowance`, for the trace jump
    and the flux mismatch of the two sides (ITERATED): the iteration allowance (iteration_allowance, with the two
    traces' or the two fluxes' norms) of each level, or one number for every level, with its numbers; it is not
    applied to a side's reported data, which no iteration leaves. `precision`: per level (or one number for every
    level), what the files the statistic is
    computed from can carry by their printing alone, in the same relative norm (the boundary check's bound: half a
    unit in the last printed digit of each value, amplified by the own elements' shape functions, and by their
    gradients for a flux computed from a field; for values evaluated from nodal ones, with the double-precision
    rounding of that sum, Higham 2002 eq. 3.5); `precision_says` names it in the reason. `tol`, `n_points` are said in
    the numbers; they decide nothing else.

    One rule (rate_rule): the DERIVED FLOOR of a level is its iteration allowance (the trace jump and the flux
    mismatch) and its files' printing precision, added; the statistic is a part within that floor plus a
    discretisation part, split in any admissible way. PASS when at the finest level the statistic is within that
    level's own floor, or when every split has its discretisation part fall at every refinement and at least at its
    formal rate minus TAU_P between the two finest levels (bounded from below only); FAIL when no split does;
    NOT_CHECKABLE when some do and some do not (within its floor's reach at this resolution). On non-matching meshes
    the trace jump is a non-falling coupling part, within the allowance, plus a falling transfer part; the flux
    mismatch of the own-element fluxes has a falling discretisation part on matching meshes too (iteration_allowance).
    Undefined at a level, one level, an iterated statistic whose allowance is undefined (no coupling tolerance stated;
    never read as zero) above its printing precision, or no formal rate with the statistic above the floor:
    NOT_CHECKABLE, the reason naming why (the coupling tolerance's key; why the rate is not known: `rate_why`, from the
    caller's reading of the declaration, else the element's keys). `level_change` is reported only.

    THE SMALL-FLUX LIMIT (math review of 7 Nov 2026, 2a). The flux mismatch is relative to the pooled norm S of the
    two sides' own fluxes. Where the interface flux is small or zero over the interface, both fluxes are of the size
    of their own discretisation errors, ||q_A + q_B|| / S stays of order one under refinement, and a correct result
    fails this rule (the grader's tau_e on m_q likewise): the statistic does not judge such an interface. The campaign
    keeps its interface fluxes away from this limit only by its instance gate.
    """
    if statistic not in INTERFACE_STATISTICS:
        raise ValueError(f"unknown interface statistic {statistic!r}")
    what, plus = INTERFACE_STATISTICS[statistic]
    what = says or what
    q = rate if rate is not None else (None if degree is None else float(degree) + plus)
    raw = list(values)
    lc = None if level_change is None or not (float(level_change) == float(level_change)) else float(level_change)
    n = len(raw)
    als = _per_level(allowance if statistic in ITERATED else None, n)
    prs = _per_level(precision, n)
    nums = {"values": raw, "rate_expected": q, "level_change": lc, "statistic": statistic,
            "points": max(int(n_points or 1), 1), "coupling_tol": tol, "allowance": als[-1] if n else None,
            **({"iteration": allowance_numbers} if allowance_numbers and n and als[-1] is not None else {})}
    if any(x is None or not (x == x) for x in raw):
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: " + (why_undefined or "the statistic is undefined "
                     "at a level"), nums)
    vals = [float(x) for x in raw]
    if not vals:
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: the statistic could not be computed", nums)
    if _zero_in_floating_point(vals[-1]):
        return Check("interface", subject, PASS, f"{what}: {vals[-1]:.1e} at the finest level, zero in floating "
                     f"point", nums)
    nums["precision"] = prs[-1]
    # AN ITERATED STATISTIC WHOSE ITERATION ALLOWANCE IS UNDEFINED IS NOT JUDGED BY ITS RATE (batch 10Q item 20, 13 Nov
    # 2026; Christian Cyron's confirmation, C2): the allowance is undefined where no coupling tolerance is stated
    # (iteration_allowance), and an undefined quantity is never read as 0 (spec 4.3; until then `(a or 0.0)` below made
    # it a zero allowance, and the hand-in audit told a correct coupled result without "coupling_tol" that its trace jump
    # FAILS). Within its printing part alone the statistic is within any floor that adds the allowance, so it passes
    # there; above it, the rule's splits need the allowance, and the statistic is NOT_CHECKABLE, the key named.
    if statistic in ITERATED and any(a is None for a in als):
        if prs[-1] is not None and vals[-1] <= prs[-1]:
            return Check("interface", subject, PASS, f"{what}: {vals[-1]:.2e} at the finest level, within its printing "
                         f"precision ({prs[-1]:.2e}), the part of its derived floor that is stated", nums)
        why = (allowance_numbers or {}).get("why") if allowance_numbers else None
        if tol is None and why in (None, "", "no coupling tolerance is stated"):
            # none stated (a tolerance the sides state but which is not determined is named by its reader's reason)
            why = "no coupling tolerance is stated (config.json \"coupling_tol\")"
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e} at the finest level; the coupling "
                     f"iteration's part of it (its iteration allowance) is not defined at a level"
                     + (f": {why}" if why else "") + "; an undefined allowance is not read as zero, so its rate is not "
                     "judged", nums)
    # THE DERIVED FLOOR of each level: its iteration allowance (the trace jump, the flux mismatch) and its files'
    # printing precision, added; nothing else
    floors = [None if (a is None and b is None) else (a or 0.0) + (b or 0.0) for a, b in zip(als, prs)]
    floor = floors[-1]
    nums["floor"] = floor
    nums["floors"] = floors
    parts = {"iteration allowance": als[-1], precision_says: prs[-1]}
    if floor is not None and vals[-1] <= floor:
        return Check("interface", subject, PASS, f"{what}: {vals[-1]:.2e} at the finest level, within the derived floor "
                     f"{floor:.2e} (" + ", ".join(f"{k} {v:.2e}" for k, v in parts.items() if v is not None) + ")",
                     nums)
    said = "" if floor is None else f", above the derived floor ({floor:.2e})"
    if len(vals) < 2:
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e}{said} on the one level, where "
                     f"no rate can be measured", nums)
    if q is None:
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e} at the finest level{said}; "
                     + (f"its formal rate is not known: {rate_why}" if rate_why else
                        "the discretisation is not declared (config.json \"element\" or \"degree\"), so its formal "
                        "rate is not known"), nums)
    verdict, info = rate_rule(vals, q, h, floors=floors)
    rate_obs = info.get("order")
    nums["rate"] = rate_obs
    nums["above_floor"] = info.get("above_floor")
    if info.get("floored"):
        nums["rate_best"] = info.get("order_best")
    if verdict == PASS:
        return Check("interface", subject, PASS, f"{what}: {_falls_at_rate_said(rate_obs, info)}, at least {q:g} - "
                     f"TAU_P", nums)
    if verdict == NOT_CHECKABLE:
        if info.get("not_checkable") == FLOOR_REACH:
            return Check("interface", subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e} at the finest level{said}; "
                         f"NOT CHECKED: {_floor_reach_said(info, q)}", nums)
        return Check("interface", subject, NOT_CHECKABLE, f"{what}: {vals[-1]:.2e} at the finest level{said}, "
                     f"{_fall_said_without_rate(vals)}; NOT CHECKED: no mesh sizes ({_NO_SIZES})", nums)
    return Check("interface", subject, FAIL, f"{what}: {_fall_said(vals, rate_obs, info)}"
                 + ("" if info.get("rises_at") is not None else f" over the two finest levels, below {q:g} - TAU_P")
                 + f", and {vals[-1]:.2e} at the finest level{said}", nums)


def peer_comparison(subject: str, values: Sequence[float | None], rate: float | None,
                    h: Sequence[float] | None = None) -> Check:
    """Two computed answers to the same problem (a coupled and a monolithic solve): their difference relative to
    their pooled norm per level (interface_stats.peer_relative) must fall at every refinement and at least at the
    formal order minus TAU_P over the two finest levels (both converge to the one solution; the one rate rule,
    rate_rule), or be zero in floating point. One level, an undefined value, or no formal order: NOT_CHECKABLE."""
    nums = {"values": list(values), "rate_expected": rate}
    if any(v is None or not (v == v) for v in values):
        return Check("interface", subject, NOT_CHECKABLE, "the difference is undefined at a level", nums)
    vals = [float(v) for v in values]
    if vals and _zero_in_floating_point(vals[-1]):
        return Check("interface", subject, PASS, "the two answers agree to floating point", nums)
    if len(vals) < 2 or rate is None:
        return Check("interface", subject, NOT_CHECKABLE, "one level, or no formal order: no rate can be judged",
                     nums)
    verdict, info = rate_rule(vals, rate, h)
    obs = info.get("order")
    nums["rate"] = obs
    if verdict == PASS:
        return Check("interface", subject, PASS, f"the difference falls at every refinement, at rate {obs:.2f}, at "
                     f"least {rate:g} - TAU_P", nums)
    if verdict == NOT_CHECKABLE:
        return Check("interface", subject, NOT_CHECKABLE, f"the difference falls to {vals[-1]:.2e}; NOT CHECKED: no "
                     f"mesh sizes ({_NO_SIZES})", nums)
    return Check("interface", subject, FAIL, f"the difference {_fall_said(vals, obs, info)}"
                 + ("" if info.get("rises_at") is not None else f", below {rate:g} - TAU_P"), nums)


# ── hand-in ──────────────────────────────────────────────────────────────────────────────────────────────

def hand_in(subject: str, per_level: Sequence[dict], rate: float | None = None, h: Sequence[float] | None = None,
            rate_why: str = "", remedy: str = "", quantity: str = "trace") -> Check:
    """THE FILES A RESULT HANDS IN ARE ITS OWN FIELD, BY ONE CONSTRUCTION WITH reported_trace (development round 1, 15
    Nov 2026; the review of b9b37cfc, item 1(a): one rule for one side and several, as each side's reported interface
    data are judged against its own field). `per_level`, one record per level, coarse to fine, as core.catalogue_inputs.
    hand_in_checks reads it for one field of one family of files: {"level", "file", "value": the statistic
    ||v - u_h||_W / S(v, u_h) over the file's points (the weights the side declares for them; on the dump's own nodes
    the exact integral over its cells), "floor": the weighted L2 combination of the per-point floors over the same
    pooled norm (what the two files' printing and the two evaluations' rounding can put there), "worst": the largest
    single departure, "points", "adjacent", "route", "across" where a one-layer slab's file is read across the slab's
    thickness, u_h the value the field takes between the slab's faces at the point nearest v}, or {"level", "file",
    "why"} where the level's file cannot be compared or the statistic is undefined.
    THE DECISION IS reported_trace's (consistency.interface, the one rate rule with floors, at the field's formal
    `rate` with the levels' mesh sizes `h`): PASS where the finest level lies within its floor, or where every split into
    a part within the floor and a discretisation part falls at every refinement and at least at the rate minus TAU_P;
    FAIL where no split does; NOT_CHECKABLE where some do and some do not, on one level above the floor, where no rate
    is known (`rate_why`), and where a level's file cannot be compared (each reason said). No pointwise maximum decides:
    the largest single departure is said as information. A FAIL says what is proven: the file's values depart from the
    dump's field by more than the files' printing and a product-form evaluation allow (the floor's premise, a limit of
    the check: a code that evaluates its basis in expanded or global monomials departs by more where its field is small
    against its cell's values), not that the file is some other field. No tolerance of its own.
    `quantity`: "trace" for a file of the field's values (a file of point values, or an interface file's trace), "flux"
    for an interface file's flux against the outward conormal flux of the side's own field (development round 4: the
    interface files a result hands in, by the same construction); the records' "route" "the interface cells' own nodes"
    is the exact integral over the side's interface cells."""
    recs = list(per_level)
    nums = {"files": [r.get("file") for r in recs], "values": [r.get("value") for r in recs],
            "floors": [r.get("floor") for r in recs], "statistic": "hand_in"}
    open_ = [r for r in recs if r.get("why")]
    if open_:
        by: dict = {}
        for r in open_:
            by.setdefault(str(r["why"]), []).append(f"{r.get('file')} (level {r.get('level')})")
        return Check("hand_in", subject, NOT_CHECKABLE,
                     "; ".join(f"{', '.join(files)}: {why}" for why, files in by.items())[:1200], nums)
    if not recs:
        return Check("hand_in", subject, NOT_CHECKABLE, "no file of point values to compare", nums)
    # A ONE-LAYER SLAB'S FILE, read across the slab's thickness (core.catalogue_inputs.thickness_reading): said so
    across = (" across its one-layer slab's thickness, each value against the nearest of the values taken between the "
              "slab's faces at its point" if any(r.get("across") for r in recs) else "")
    pw = [r for r in recs if r.get("pointwise")]
    if pw:
        # THE POINTWISE RULE where the side declares no weights (the math referee, 16 Nov 2026): every value within
        # its own floor at every level implies the weighted statistic within its floor for any non-negative weights,
        # so it passes; a value beyond its floor leaves no weighted statistic to judge: NOT_CHECKABLE naming the key
        key = pw[0].get("weights_key") or "the weights"
        worst = max(pw, key=lambda r: float((r.get("worst") or {}).get("ratio", 0.0)))
        wr = worst.get("worst") or {}
        ratio = float(wr.get("ratio", 0.0))
        # A DECLARED TABLE THAT COULD NOT BE READ AT THE POINTS IS SAID AS SUCH (H1, development round 3, 18 Nov 2026),
        # never as weights that are not declared: the lookup's reason, at its identity
        unread = next((str(r.get("weights_unread")) for r in pw if r.get("weights_unread")), "")
        head = (f"the weights declared for its points could not be read at them ({unread})" if unread else
                f"no weights are declared for its points (\"{key}\")")
        said = (f"{head}; every value of every level lies within its own "
                f"floor{', read' + across if across else ''} (the largest at {ratio:.3g} of its floor, "
                f"{worst.get('file')} level {worst.get('level')}), "
                f"which bounds the weighted statistic for any weights")
        if len(pw) == len(recs) and ratio <= 1.0:
            return Check("hand_in", subject, PASS, said, nums)
        return Check("hand_in", subject, NOT_CHECKABLE,
                     f"{head} and a value departs beyond its own floor{', read' + across if across else ''} "
                     f"({worst.get('file')} level {worst.get('level')}: {ratio:.3g} times its floor), so the weighted "
                     f"statistic cannot be formed: "
                     + (f"list these points in the file \"{key}\" names" if unread else
                        f"declare \"{key}\" for these points") if ratio > 1.0 else
                     f"{head} and not every level could be compared", nums)
    fin = recs[-1]
    by = {"the dump's own nodes": ", the exact integral over the dump's cells",
          "the interface cells' own nodes": ", the exact integral over the side's interface cells"}.get(
        fin.get("route"), ", weighted by the declared weights of those points")
    what = (f"the flux the hand-in {fin.get('file')} gives against the outward conormal flux of the field its level's "
            f"dump holds, from the side's own cell at each of the file's points{across} (||q - q_h|| / S(q, q_h){by})"
            if quantity == "flux" else
            f"the hand-in {fin.get('file')} against the field its level's dump holds, read by its own cells at the "
            f"file's points{across} (||v - u_h|| / S(v, u_h){by})")
    c = interface(subject, "reported_trace", [r.get("value") for r in recs], rate=rate, h=h, says=what,
                  precision=[r.get("floor") for r in recs], rate_why=rate_why,
                  precision_says="the floor of the files' printing and the two evaluations' rounding")
    w = max(recs, key=lambda r: float((r.get("worst") or {}).get("ratio", 0.0)))
    ww = w.get("worst") or {}
    info = ""
    if ww:
        at = ", ".join(f"{float(x):.9g}" for x in ww.get("at", []))
        info = (f"; its largest single departure, as information: {ww['column']} at ({at}) in {w['file']}, the file "
                f"{float(ww['file_value']):.9e}, the field {float(ww['field_value']):.9e} (departure "
                f"{float(ww['departure']):.3e}, {float(ww['ratio']):.3g} times that value's own floor "
                f"{float(ww['floor']):.3e})")
    adj = sum(int(r.get("adjacent") or 0) for r in recs)
    if adj:
        info += (f"; {adj} value(s) read by a cell next to the one that holds the point, each within its location floor "
                 f"of their shared face")
    nums.update(c.numbers)
    nums["statistic"] = "hand_in"
    reason = c.reason + info
    if c.status == FAIL:
        nums["remedy"] = remedy or nums.get("remedy")
        reason += (("; so its fluxes do not approach the outward conormal flux of the dump's field at the flux's formal "
                    "rate" if quantity == "flux" else
                    "; so its values do not approach the dump's field at the field's formal rate")
                   + ", beyond the floor the files' printing and a product-form evaluation allow. A limit of the check: the floor "
                   "takes the code's own evaluation as a product form's (each basis value to relative accuracy); a code "
                   "that evaluates its basis in expanded or global monomials (scikit-fem's ElementHex2 and "
                   "ElementTriMorley, measured) departs by more where its field is small against its cell's values, "
                   "and a code whose point search reads a point by a neighbouring cell beyond its location floor "
                   "departs there")
    return Check("hand_in", subject, c.status, reason, nums)


# ── the verified label ───────────────────────────────────────────────────────────────────────────────────


def _solve_part(convergence, levels=None) -> tuple:
    """({level: c_k}, why) of the slab check (slab): c_k the solve error a PASSING convergence check of the same field
    bounds at level k, its level change ADJACENT to level k in the norm it measures it (the judged quantity's
    "level_changes", interface_stats.level_change: ||u_(k+1) - u_k|| / S(u_k, u_(k+1)) for a coarser level, ||u_L -
    u_(L-1)|| / S at the finest); `levels` the levels of that check, coarse to fine. The level change itself, not
    Richardson's estimate of the finest error from it (d / (r^p - 1)), which is smaller than what the check can hide
    and as a floor could fail a field the check accepted (the mathematical review of batch 12, 2c (ii)). ({}, why) where
    no convergence check of the field passed."""
    if convergence is None:
        return {}, "no convergence check of this field ran"
    if convergence.status != PASS:
        return {}, f"its convergence check {'FAILS' if convergence.status == FAIL else 'did not run'}"
    rows = [q for q in (convergence.numbers or {}).get("quantities") or [] if q.get("judged")]
    per = [[float(x) if x is not None else 0.0 for x in (q.get("level_changes") or [])] for q in rows]
    per = [p_ for p_ in per if p_]
    lv = list(levels or [])
    if not per or not lv:
        # passed with no change to read (a field zero in floating point, or a change within the printing floor): no
        # solve part beyond the printing
        return {k: 0.0 for k in lv}, ""
    n = max(len(p_) for p_ in per)
    adj = [max(p_[i] for p_ in per if i < len(p_)) for i in range(n)]       # the largest over the judged quantities
    return {k: adj[min(i, n - 1)] for i, k in enumerate(lv)}, ""


def slab(subject: str, per_level: Sequence[dict], convergence: "Check | None" = None, levels=None) -> Check:
    """THE FACES OF A ONE-LAYER SLAB CARRY ONE FIELD (A1, development round 2, 17 Nov 2026; the floor as the Christian
    reviewer's verdict on batch 12, item 4, requires it, and as the mathematical review of batch 12, 2c, corrects it). A
    side whose declared problem is 2-D and whose dump is a one-layer slab is read by every check at its bottom face
    (core.catalogue_inputs.slab_reading); where its opposite face is on disk, that face's values must agree with the
    bottom face's at every level: plane strain is a field that does not vary through the thickness. `per_level`, one
    record per level (core.catalogue_inputs._slab_level): {"level", "value": v_k = ||top - bottom||_W / S(top, bottom),
    both faces read on the bottom face's cells, "floor": f_k, what the two faces' printing and the evaluation's rounding
    can put there (the hand-in check's floor on a dump's own nodes), "worst": the largest single departure, "dropped":
    the columns the plane field does not have (each vector's z-component) with their largest magnitude}, or {"level",
    "why"}. `convergence`: the convergence check of the same field, over `levels` (core.catalogue_inputs.side_checks
    computes it first).

    THE FLOOR, f_k + 2 c_k, AND ITS ASSUMPTION. The prescribed slab holds u_z = 0 at every node, so the discrete
    problem's two faces carry equal values (its solution is the plane-strain solution extended constant through the
    thickness), and a difference between them is either the solve's own error or a field that varies through the slab
    (a face held or loaded otherwise). Write the computed field of level l as u_l = u_l^h + e_l, u_l^h the discrete
    problem's exact solution and e_l the solve's error. The convergence check of the field measures its level changes
    d_l = ||u_(l+1) - u_l|| and PASSES only where they fall at every refinement and at the declared order (rate_rule):
    the premise B1 uses, the levels in the asymptotic range. ASSUMED, NOT PROVEN: the solve errors of two adjacent
    levels neither repeat each other nor cancel the discretisation change. Under it a solve error larger than the
    change it enters would have kept the changes from falling at the declared order, so the solve error of level k is
    at most the level change adjacent to it, c_k (_solve_part: d_k / S for a coarser level, d_(L-1) / S at the finest,
    in the norm the convergence check measures it). A passing convergence check does not prove it: a solve error that
    repeats between two levels (the same algebraic mode left at the same size by the same relative stop test) is
    invisible to every level difference at any size, and one that cancels the discretisation change only raises the
    observed order, which the one-sided rule accepts. The convergence check reads the bottom face only, and the face
    difference is e_top - e_bottom: with the faces' solve errors of one size (both come from one solve), the solve part
    of the floor is 2 c_k. The constant is the level change, not Richardson's estimate of the finest error from it.
    THE LIMIT: a field that varies through the slab by less than the floor is not seen at this resolution, as a defect
    smaller than the discretisation error is not seen by the weak-form check; at the level changes of the campaign's
    ladders (c of about 5e-3 to 2e-2) a variation of up to about 1 to 4 % of the field passes.

    One rule: PASS where every level lies within f_k + 2 c_k (c_k = 0 where the convergence check did not pass); FAIL
    where a level lies beyond f_k + 2 c_k and the convergence check passed: "its opposite face departs from the bottom
    face by <v> at level <k>, beyond what the printing (<f>) and the solve error its passing convergence check bounds
    (<2 c_k>) allow: the slab's faces do not carry one plane field (a face held or loaded otherwise, or a solve whose
    error exceeds the change its levels show)"; NOT_CHECKABLE where a level lies beyond f_k and no convergence check of
    the field passed: "beyond the printing floor, and with no passing convergence check of this field, nothing bounds
    the solve's own error, so this check cannot tell it from a field that varies through the slab"; NOT_CHECKABLE where
    a level's opposite face cannot be paired with its bottom face. No tolerance of its own."""
    recs = list(per_level)
    lvls = list(levels) if levels is not None else [r.get("level") for r in recs]
    c_of, c_why = _solve_part(convergence, lvls)
    passed = bool(c_of) or (convergence is not None and convergence.status == PASS)
    nums = {"levels": [r.get("level") for r in recs], "values": [r.get("value") for r in recs],
            "floors": [r.get("floor") for r in recs],
            "solve_part": [2.0 * c_of.get(r.get("level"), 0.0) if passed else None for r in recs], "statistic": "slab",
            **({"solve_part_why": c_why} if c_why else {})}
    dropped: dict = {}
    for r in recs:
        for k, v in (r.get("dropped") or {}).items():
            dropped[k] = max(float(v), dropped.get(k, 0.0))
    said = ("; the plane field's columns are read, " + ", ".join(f"{k} (largest |{k}| {v:.3g})" for k, v in
                                                                  sorted(dropped.items())) + " left out"
            if dropped else "")
    src = next((str(r.get("from")) for r in recs if r.get("from")), "")
    head = f"the dump is {src}" if src else "the dump is a one-layer slab read at its bottom face"
    open_ = [r for r in recs if r.get("why")]
    if open_:
        return Check("slab", subject, NOT_CHECKABLE, f"{head}; " + "; ".join(
            f"level {r.get('level')}: {r['why']}" for r in open_)[:900] + said, nums)
    if not recs:
        return Check("slab", subject, NOT_APPLICABLE, "no level is a one-layer slab with its opposite face on disk", nums)

    def _part(r):
        return 2.0 * c_of.get(r.get("level"), 0.0) if passed else 0.0

    def _ratio(r):
        lim = float(r["floor"]) + _part(r)
        return float(r["value"]) / lim if lim > 0.0 else (float("inf") if float(r["value"]) > 0.0 else 0.0)
    beyond = [r for r in recs if float(r["value"]) > float(r["floor"]) + _part(r)]
    if not beyond:
        worst = max(recs, key=_ratio)
        return Check("slab", subject, PASS, (
            f"{head}; its opposite face departs from the bottom face by at most {float(worst['value']):.2e} (level "
            f"{worst['level']}), within what the printing ({float(worst['floor']):.2e})"
            + (f" and the solve error its passing convergence check bounds ({_part(worst):.2e})" if passed else "")
            + " allow; a field that varies through the slab by less than this floor is not seen at this resolution, "
              "as a defect smaller than the discretisation error is not seen by the weak-form check" + said), nums)
    r = max(beyond, key=_ratio)
    w = r.get("worst") or {}
    at = ", ".join(f"{float(v):.6g}" for v in (w.get("at") or []))
    where = (f" (the largest single departure in {w.get('column', '?')} at ({at}): {w.get('top', float('nan')):.6g} on "
             f"the opposite face, {w.get('bottom', float('nan')):.6g} on the bottom face)")
    if passed:
        return Check("slab", subject, FAIL, (
            f"{head}; its opposite face departs from the bottom face by {float(r['value']):.2e} at level {r['level']}, "
            f"beyond what the printing ({float(r['floor']):.2e}) and the solve error its passing convergence check "
            f"bounds ({_part(r):.2e}) allow: the slab's faces do not carry one plane field (a face held or loaded "
            f"otherwise, or a solve whose error exceeds the change its levels show)" + where + said), nums)
    return Check("slab", subject, NOT_CHECKABLE, (
        f"{head}; its opposite face departs from the bottom face by {float(r['value']):.2e} at level {r['level']}, "
        f"beyond the printing floor ({float(r['floor']):.2e}), and with no passing convergence check of this field "
        f"({c_why}), nothing bounds the solve's own error, so this check cannot tell it from a field that varies "
        f"through the slab" + where + said), nums)


def run_log_reason(side: str, logs: Sequence[str], held: Sequence[str], declared: str, how: str,
                   names: dict | None = None) -> str:
    """WHY THE RUN-LOG CHECK OF SIDE `side` FAILS, in one text (the run-log finding of each such log says the same of
    its own lines): its logs `logs` hold the own lines of the codes `held` and none of `declared`'s, the code the side
    is declared for as `how` says, so its result is not this side's. `names` {code key: the code's name}."""
    said = [str((names or {}).get(c, c)) + "'s" for c in held]
    return (f"the logs of side {side} ({', '.join(str(x) for x in logs)}) hold "
            + (" and ".join(said) if said else "another code's") + " own lines and none of "
            f"{(names or {}).get(declared, declared)}'s; {how}, and a result of another code is not this side's")


def run_log(subject: str, side: str, logs: dict, declared: str, how: str, names: dict | None = None) -> Check:
    """The run-log check of one side (n = 1 and n >= 2 alike): whether its run logs are those of the code it is
    declared for.

    `logs`: {log name: [the keys of the codes whose own lines it holds]} of every run log of the side that was read
    (result_audit.codes_held, each code's own lines; [] for a log that holds no code's); `declared`: the key of the
    code the side is declared for ('' where none is), `how` how it is declared (result_audit.side_declared_code: the
    code the side was prepared for in the session, else the code its config.json or its served contract names; never
    read from a log); `names` {code key: the code's name}.
    Applicable where a log of the side holds any code's own lines; NOT_APPLICABLE otherwise (a log that holds no code's
    lines is the run-log findings' to name). FAIL where a log holds another code's own lines and none of the declared
    code's (run_log_reason): a result of another code is not this side's. Otherwise PASS: every log that holds a code's
    lines holds the declared code's, or the side declares no code, so no log is another code's."""
    nm = (lambda c: str((names or {}).get(c, c)))
    held = {str(q): list(c) for q, c in (logs or {}).items() if c}
    if not held:
        return Check("run_log", subject, NOT_APPLICABLE, f"no run log read for side {side} holds a code's own lines")
    other = [q for q, c in held.items() if declared and declared not in c]
    if other:
        codes = list(dict.fromkeys(x for q in other for x in held[q]))
        return Check("run_log", subject, FAIL, run_log_reason(side, other, codes, declared, how, names),
                     {"logs": other, "held": codes, "declared": declared})
    codes = list(dict.fromkeys(x for c in held.values() for x in c))
    return Check("run_log", subject, PASS, (
        f"the logs of side {side} ({', '.join(held)}) hold " + " and ".join(nm(x) + "'s" for x in codes)
        + " own lines" + (f"; {how}" if declared else
                          f"; no code is declared for side {side}, so none of them is another code's")),
        {"logs": list(held), "held": codes, "declared": declared})


def label(checks: Sequence[Check], n_levels: int, review_on_record: bool, fields: Sequence[str],
          coupled: bool) -> tuple[bool, list[str]]:
    """(verified, reasons it is not) for a result on `n_levels` levels whose judged `fields` are named (one entry
    per field of every side), with the outcomes of every catalogue check that was run on it.

    Verified if and only if: n_levels >= 3; every check that ran is PASS or NOT_APPLICABLE; for every field the
    convergence check and the weak-form check PASSED (the weak-form check confirms the declared equation; a field
    without one cannot be confirmed) and the boundary check ran; when `coupled`, at least one coupling and one
    interface check ran; and an approving review of the setup is on record. The label adds no check of its own.
    """
    why = []
    if n_levels < MIN_LEVELS:
        why.append(f"it rests on {n_levels} level(s); the convergence and weak-form checks need at least {MIN_LEVELS}")
    for c in checks:
        if c.status in (FAIL, NOT_CHECKABLE):
            why.append(f"{c.name} check, {c.subject}: {c.status} -- {c.reason}")
    for f in fields:
        for name in ("convergence", "weak_form"):
            mine = [c for c in checks if c.name == name and c.subject == f]
            if not mine:
                why.append(f"{name} check, {f}: not run")
            elif not all(c.status == PASS for c in mine):
                if not any(w.startswith(f"{name} check, {f}:") for w in why):
                    why.append(f"{name} check, {f}: {mine[0].status} -- {mine[0].reason}")
        if not any(c.name == "boundary" and c.subject == f for c in checks):
            why.append(f"boundary check, {f}: not run")
    if coupled:
        for name in ("coupling", "interface"):
            if not any(c.name == name for c in checks):
                why.append(f"{name} check: not run on this coupled result")
    if not review_on_record:
        why.append("no approving review of this setup is on record")
    return (not why), why
