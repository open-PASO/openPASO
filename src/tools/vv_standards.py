"""The verification definitions every openPASO check uses, in one place.

Each definition names the standard it follows. A check that needs one of these
quantities imports it from here, so no check can drift into its own variant.

* Observed order of accuracy from the two finest levels of a refinement study
  with ratio r (Roache 1998, Verification and Validation in Computational
  Science and Engineering, ch. 5; Oberkampf & Roy 2010, Verification and
  Validation in Scientific Computing, sec. 5.4 and 8.4; ASME V&V 20-2009):

      p_obs = ln(e_{n-1} / e_n) / ln r

* Self-convergence order from three levels when no exact solution is known
  (Roache 1998, sec. 5.4; Celik et al. 2008, J. Fluids Eng. 130, 078001):

      p_obs = ln(|u_{n-2} - u_{n-1}| / |u_{n-1} - u_n|) / ln r

  with the differences measured in the RMS norm on points all levels share.

* One tolerance TAU_P, ONE-SIDED, the same in every check that compares an
  observed order or rate with a formal one p: it passes when p_obs >= p - TAU_P.
  The error of a correct discretisation has no term of lower order than h^p,
  so in the asymptotic range its observed order tends to a value of at least
  p; a higher order (superconvergence, a vanishing leading coefficient) is no
  defect, a lower one is.

* THE ONE RATE RULE of every quantity judged by its fall (a residual, an
  interface mismatch, a boundary departure, the difference of two peers, the
  level changes of a convergence study): it falls at every refinement (each
  level's value strictly below the one before) and its observed order between
  the two finest levels is at least q - TAU_P, q the rate the discretisation
  theory gives it (falls_at_rate; falls, the same test against any stated
  order).

* The RMS (discrete L2) norm over a set of points; for a vector field, of the
  Euclidean length of the vector at each point, which no rotation of the axes
  changes.

* Formal orders for Lagrange elements of degree k on smooth solutions: the
  field converges like h^(k+1) in L2 and at points, its gradient like h^k.

* How well a vector u solves a linear system A u = b: the normwise backward
  error (Rigal & Gaches 1967, J. ACM 14, 543; Higham 2002, Accuracy and
  Stability of Numerical Algorithms, 2nd ed., Thm 7.1), in the 2-NORM, the norm
  in which solvers test their residual:

      eta = ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2),

  the smallest relative perturbation of A and b of which u is the exact
  solution. A solve stopped by its relative-residual test ||b - A u||_2 <=
  tol ||b||_2 leaves eta <= tol, because the denominator is at least ||b||_2: it
  is judged against the solver tolerance the run DECLARES, and nothing else,
  and only where the declaration names that test, config.json "solver_test":
  "relative_residual_2norm" (the unpreconditioned relative 2-norm residual of
  the system on the dofs no condition holds, with the held values moved to its
  right-hand side, from a zero guess there; a test on a system that keeps the
  held dofs as rows is another test); otherwise eta is reported, not judged (a
  preconditioned residual, or one relative to the first residual of a nonzero
  initial guess, bounds eta only by kappa(B) tol).

* The two residuals of the transmission conditions of a partitioned problem
  (u_A = u_B and q_A + q_B = 0 on the interface, with q the flux through each
  side's OUTWARD normal; Quarteroni & Valli 1999, Domain Decomposition Methods
  for Partial Differential Equations, sec. 1.2), each measured in the RMS norm
  over the interface points, per field (a vector by its length) and relative to
  the pooled RMS S of the two sides' values:

      trace jump     RMS_G(u_A - u_B) / S(u_A, u_B)
      flux mismatch  RMS_G(q_A + q_B) / S(q_A, q_B)

  defined in ONE module, tools/interface_stats.py, which every interface
  statistic of openPASO uses; the two functions below are that module's.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

# The one tolerance of an observed order or rate below its formal value: p_obs >= p - TAU_P passes. A fixed
# choice for every problem, set before the runs (not derived from any result); the grader uses the same number.
TAU_P = 0.4

# Every prescribed refinement in this tool halves the mesh size.
REFINEMENT_RATIO = 2.0



def observed_order(e_coarse: float, e_fine: float,
                   r: float = REFINEMENT_RATIO) -> float | None:
    """ln(e_coarse / e_fine) / ln r, or None when either value is not a positive finite number."""
    try:
        a, b = float(e_coarse), float(e_fine)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(a) and math.isfinite(b)) or a <= 0.0 or b <= 0.0 or r <= 1.0:
        return None
    return math.log(a / b) / math.log(r)


def finest_pair_order(values: Sequence[float],
                      r: float = REFINEMENT_RATIO) -> float | None:
    """Observed order from the two finest entries of a coarse-to-fine sequence."""
    vals = list(values)
    if len(vals) < 2:
        return None
    return observed_order(vals[-2], vals[-1], r)


def self_convergence_order(diff_coarse: float, diff_fine: float,
                           r: float = REFINEMENT_RATIO) -> float | None:
    """Three-level order from |u_{n-2} - u_{n-1}| and |u_{n-1} - u_n| (Roache 1998)."""
    return observed_order(diff_coarse, diff_fine, r)


def falls(values: Sequence[float], at_least: float, r: float = REFINEMENT_RATIO,
          order: float | None = None) -> bool:
    """True when `values` (coarse to fine) fall at every refinement, each strictly below the one before, and their
    observed order between the two finest levels is at least `at_least`: `order` where the caller measures it (the
    convergence check's three-level order), else finest_pair_order(values, r)."""
    vals = [float(v) for v in values]
    if len(vals) < 2 or not all(b < a for a, b in zip(vals, vals[1:])):
        return False
    rate = finest_pair_order(vals, r) if order is None else float(order)
    return rate is not None and rate >= at_least


def falls_at_rate(values: Sequence[float], q: float, tau: float = TAU_P,
                  r: float = REFINEMENT_RATIO, order: float | None = None) -> bool:
    """THE ONE RATE RULE: True when `values` fall at every refinement and their finest-pair order is at least q - tau
    (falls)."""
    return falls(values, q - tau, r, order)


def formal_order(degree: int, quantity: str = "value") -> int:
    """Formal order of a Lagrange element of `degree` k: k + 1 for the field, k for its gradient."""
    k = int(degree)
    if k < 1:
        raise ValueError("a Lagrange element has degree 1 or more")
    if quantity == "value":
        return k + 1
    if quantity == "gradient":
        return k
    raise ValueError("quantity is 'value' or 'gradient'")


# ── THE FORMAL ORDER OF A DECLARED DISCRETISATION ─────────────────────────────────────────────────────────────
#
# The order p with which the error of the field falls in L2 and at points, ||u - u_h|| = O(h^p), for smooth
# solutions on quasi-uniform meshes, and the order of its flux (the conormal flux, a first derivative):
#
#   P_k / Q_k Lagrange, continuous          field k + 1, flux k     (Ciarlet 1978; Brenner & Scott 2008, ch. 4)
#   SIPG, discontinuous P_k / Q_k            field k + 1, flux k     (Arnold, Brezzi, Cockburn & Marini 2002)
#   Taylor-Hood P2/P1 (Q2/Q1)                velocity 3, pressure 2  (Brezzi & Fortin 1991; Girault & Raviart 1986)
#   Morley (biharmonic, nonconforming P2)    field 2 and its broken gradient 2 in L2, its broken second derivatives 1
#                                            (Lascaux & Lesaint 1975; Ciarlet 1978, 6.2)
#   EAS hexahedron of 8 nodes (Q1 + EAS)     field 2, flux 1, pressure (cellwise P0) 1 (Simo & Rifai 1990; Reddy & Simo 1995)
#   Lagrange cells by node count             HEX8/QUAD4/TRI3/TET4 degree 1; HEX27/HEX20/QUAD9/QUAD8/TRI6/TET10 2
#
# THE ONE RULE: p = min(element order, time order, regularity order). A stated regularity r (config.json "regularity":
# the solution lies in H^r, r = 1 + s with s > 0, e.g. from a corner) limits the orders the element would give; none is
# stated for a smooth solution. With the dual problem sharing the solution's corner singularity (the same domain and
# conditions), the error in H^1 is O(h^s) and, by Aubin-Nitsche duality, the error in L2 is O(h^(s + min(s, 1)))
# (Aubin 1967; Nitsche 1968; Ciarlet 1978, sec. 3.2; for corner singularities Grisvard 1985, Elliptic Problems in
# Nonsmooth Domains, and Strang & Fix 1973, ch. 8). So THE FIELD'S L2 ORDER is min(k + 1, r, 2 (r - 1)) (follow-up 2
# of 9 Nov 2026; until then min(k + 1, r), which for r < 2 claims more than the duality gives: 1.59 instead of 1.19 at
# the FSI outlet), and ITS FLUX and THE PRESSURE OF A MIXED PROBLEM r - 1, the H^1 order (batch 10K item 3, decision
# 12.8.18): the pressure is of the order of the velocity's (the displacement's) derivative, as the Taylor-Hood and EAS
# rows above give it one order less; at a corner where the velocity behaves like r^lambda the pressure behaves like
# r^(lambda - 1) (Williams 1952, J. Appl. Mech. 19, 526; Dauge 1989, SIAM J. Math. Anal. 20, 74). A stated regularity
# 1 + lambda thus gives the velocity 2 lambda and the pressure lambda (the FSI channel's outlet, a no-slip wall meeting
# a traction-free outlet at a right angle: lambda the root of lambda = cos(lambda pi / 2), 0.594612: 1.1892 and
# 0.5946). A stated r <= 1 gives no positive order (a solution of the weak form lies in H^1): no rate is judged.
#
# In time, the order of the declared integrator: Crank-Nicolson (theta = 1/2), BDF2, the generalised-alpha and the
# average-acceleration Newmark schemes 2; backward (implicit) Euler, theta != 1/2: 1; the recursive
# update of a Prony-series viscoelastic stress over a step with the strain linear in it (FEBio's quasi-static
# viscoelastic material; Simo & Hughes 1998, Computational Inelasticity, sec. 10.3): 2. A transient field whose time
# step is refined with the mesh (dt = c h) converges at p = min(p_space, p_time) (Thomee 2006, Galerkin Finite
# Element Methods for Parabolic Problems, ch. 1 and 7); with a time step that does not shrink with h the time error
# does not fall under refinement and no order of the h-study is formal (None). AN EXPLICIT SCHEME (forward Euler) HAS
# NO FORMAL ORDER UNDER dt PROPORTIONAL TO h (None in the table): for a parabolic equation it is stable only for
# dt <= C h^2 (Thomee 2006, ch. 7), so the refinement dt = c h is unstable on fine enough meshes and no order follows.
TIME_SCHEME_ORDER = {"crank_nicolson": 2, "crank-nicolson": 2, "cn": 2, "theta_half": 2, "bdf2": 2,
                     "generalized_alpha": 2, "generalised_alpha": 2, "newmark_average_acceleration": 2,
                     "viscoelastic_quasistatic": 2,
                     "backward_euler": 1, "implicit_euler": 1, "bdf1": 1,
                     "forward_euler": None, "explicit_euler": None}         # explicit: no formal order at dt = c h


def element_orders(element: str | None = None, degree: int | None = None) -> dict | None:
    """{"field": p, "flux": the order of its first derivatives (p - 1 for a Lagrange field; 2 for Morley's broken
    gradient), "pressure": p of a pressure-like field (mixed pairs)} of a
    declared element: an id as the task's or a config.json "element" names it (P1_tri, Q2_quad, Q2_hex, TH_tri,
    MORLEY_tri, SIPG_P2_tri, HEX8_EAS_slab, QUAD4_thermo, HEX8_slab, ...), else a Lagrange `degree`; None when
    neither says."""
    import re as _re
    e = str(element or "").strip().upper().replace("-", "_")
    if e:
        if e.startswith("TH") or "TAYLOR" in e:
            return {"field": 3, "flux": 2, "pressure": 2}
        if "MORLEY" in e:
            return {"field": 2, "flux": 2, "pressure": 2}         # the broken gradient: O(h^2) in L2 (table above)
        if "EAS" in e:
            return {"field": 2, "flux": 1, "pressure": 1}
        m = _re.search(r"SIPG_?[PQ]?(\d)", e)
        if m:
            k = int(m.group(1))
            return {"field": k + 1, "flux": k, "pressure": k + 1}
        m = _re.match(r"(HEX|QUAD|TRI|TET|TETRA|WEDGE)(\d+)", e)
        if m:
            k = {("HEX", 8): 1, ("HEX", 20): 2, ("HEX", 27): 2, ("QUAD", 4): 1, ("QUAD", 8): 2, ("QUAD", 9): 2,
                 ("TRI", 3): 1, ("TRI", 6): 2, ("TET", 4): 1, ("TET", 10): 2, ("TETRA", 4): 1, ("TETRA", 10): 2,
                 ("WEDGE", 6): 1, ("WEDGE", 15): 2, ("WEDGE", 18): 2}.get((m.group(1), int(m.group(2))))
            if k:
                return {"field": k + 1, "flux": k, "pressure": k + 1}
        m = _re.match(r"[PQ](\d)", e)
        if m:
            return _lagrange_orders(int(m.group(1)))
    if degree is not None and not isinstance(degree, bool) and int(degree) >= 0:
        return _lagrange_orders(int(degree))
    return None


def _lagrange_orders(k: int) -> dict:
    """The orders of a Lagrange field of degree k: its L2 error O(h^(k+1)), its gradient's O(h^k) (Ciarlet 1978;
    Brenner & Scott 2008, Thm 4.4.20). Degree 0, a field constant on each cell: O(h) (the same estimate with k = 0),
    and no gradient inside a cell, so its flux has no order (None)."""
    return {"field": k + 1, "flux": k if k >= 1 else None, "pressure": k + 1}


# ── THE CELLS A DECLARED ELEMENT'S FIELD IS WRITTEN ON (batch 10M item 2, 12 Nov 2026; math review, third pass, D1) ──
#
# A field is written at the nodes of its cells, and its value between them is its polynomial on each cell, of the
# Lagrange degree the cells declare (a 3-node triangle, a 4-node quadrilateral, a 4-node tetrahedron and an 8-node
# hexahedron degree 1; a 6-node triangle, a 9-node quadrilateral, a 10-node tetrahedron and a 27-node hexahedron
# degree 2: interface_stats.cell_type; one value per cell degree 0). The element a side declares fixes that degree, and
# with it the formal orders the convergence and weak-form checks judge it at (element_orders): a declaration whose
# degree is not its cells' would judge the field at another element's order (a Q2 field declared Q1: 2 instead of 3).
# What the cells cannot show is said, never assumed: Morley's field is a P2 polynomial on each triangle, but that its
# degrees of freedom are Morley's (nonconforming) the cells do not show; the enhanced strain of an EAS element is
# condensed inside each cell; an interior-penalty field's degree is shown, its discontinuity is not part of it; and
# the pressure of a Taylor-Hood or EAS pair written at the velocity's (displacement's) nodes lies on cells of a higher
# degree than its own, so the cells show only that its degree is at most theirs.
def element_degrees(element: str | None = None, degree: int | None = None) -> dict | None:
    """{"field": k, "pressure": k_p, "pressure_at_most": bool, "unseen": {"field": str, "pressure": str}} of a declared
    element (an id as element_orders reads it, else a Lagrange `degree`): k the Lagrange degree of the field's
    polynomial on each of its cells (the degree its cells declare), k_p the pressure's of a mixed pair, which a dump
    writes on the same cells (`pressure_at_most`: on the velocity's cells, of a higher degree, so they show only that
    k_p is at most theirs; else the pressure's degree is theirs), and "unseen" what of the element its cells cannot
    show, per role ("" where they show it all). None where neither says (as element_orders)."""
    import re as _re
    e = str(element or "").strip().upper().replace("-", "_")
    if e:
        if e.startswith("TH") or "TAYLOR" in e:
            return {"field": 2, "pressure": 1, "pressure_at_most": True,
                    "unseen": {"field": "", "pressure": "the pressure's own degree, 1 (P1), is not shown: it is "
                               "written at the velocity's nodes, on cells of degree 2"}}
        if "MORLEY" in e:
            return {"field": 2, "pressure": 2, "pressure_at_most": False,
                    "unseen": {"field": "the cells show the degree of Morley's local space P2; that the field is "
                               "Morley's nonconforming one (its degrees of freedom the vertex values and the edges' "
                               "normal derivatives) and not a conforming field of that degree, they do not show",
                               "pressure": ""}}
        if "EAS" in e:
            return {"field": 1, "pressure": 0, "pressure_at_most": True,
                    "unseen": {"field": "the cells show the displacement's degree 1; the enhanced strain modes, "
                               "condensed inside each cell, they do not show",
                               "pressure": "the pressure's own degree, 0 (constant on each cell), is not shown: it "
                               "is written at the displacement's nodes"}}
        m = _re.search(r"SIPG_?[PQ]?(\d)", e)
        if m:
            return {"field": int(m.group(1)), "pressure": int(m.group(1)), "pressure_at_most": False,
                    "unseen": {"field": "the cells show the field's degree on each cell; that it is the interior-"
                               "penalty field, discontinuous across the cells' faces, its degree does not show",
                               "pressure": ""}}
        orders = element_orders(e)
        if orders is None:
            return None
        k = int(orders["field"]) - 1
        return {"field": k, "pressure": k, "pressure_at_most": False, "unseen": {"field": "", "pressure": ""}}
    if degree is not None and not isinstance(degree, bool) and int(degree) >= 0:
        return {"field": int(degree), "pressure": int(degree), "pressure_at_most": False,
                "unseen": {"field": "", "pressure": ""}}
    return None


def formal_order_of(element: str | None = None, degree: int | None = None, role: str = "field",
                    time_scheme: str | None = None, transient: bool = False,
                    dt_with_h: bool | None = None, regularity=None) -> tuple[float | None, str]:
    """(p, how) of a field's (`role` "field" or "pressure") or its flux's (`role` "flux") error under mesh
    refinement for the declared discretisation: p = min(element order, time order, regularity order) (the rule
    above): the element's order in space, for a transient field the time integrator's with the time step refined
    with the mesh, and the order a stated `regularity` r allows (None: a smooth solution): the field's min(r,
    2 (r - 1)) in L2, the flux's and the pressure's r - 1. (None, why) when the declaration does not determine it."""
    orders = element_orders(element, degree)
    if orders is None:
        return None, ("no element is declared (config.json \"element\", e.g. Q2_quad, or \"degree\", a Lagrange "
                      "degree)" if not str(element or "").strip() else
                      f"the declared element {element!r} has no formal order in the table")
    p = orders["flux" if role == "flux" else ("pressure" if role == "pressure" else "field")]
    if p is None:
        return None, "a degree-0 field (one value per cell) has no gradient inside its cells, so its flux has no order"
    p = float(p)
    how = f"the element {element or f'of degree {degree}'}: {p:g} in space"
    if regularity not in (None, ""):
        try:
            reg = float(regularity)
        except (TypeError, ValueError):
            return None, f"the stated regularity {regularity!r} is not a number"
        if not reg > 1.0:
            return None, (f"the stated regularity {reg:g} gives no positive order: a solution of the weak form lies "
                          f"in H^1, so its regularity is 1 + s with s > 0")
        r = reg - 1.0 if role in ("flux", "pressure") else min(reg, 2.0 * (reg - 1.0))
        if r < p:
            p = r
            how += f", the stated regularity {reg:g}: {r:g}"
    if not transient:
        return p, how
    sch = str(time_scheme or "").strip().lower().replace(" ", "_")
    if sch not in TIME_SCHEME_ORDER:
        # THE TABLE'S WORDS, DECLARED OR NOT (D11, development round 2, 17 Nov 2026): a scheme outside the table was
        # told only that it has no order in it, and the words that have one were named only where none was declared
        return None, (f"the field is transient and its time integrator is not declared (config.json "
                      f"\"time_scheme\": one of {', '.join(sorted(set(TIME_SCHEME_ORDER)))})" if not sch else
                      f"the declared time integrator {time_scheme!r} has no order in the table (config.json "
                      f"\"time_scheme\": one of {', '.join(sorted(set(TIME_SCHEME_ORDER)))})")
    if not dt_with_h:
        return None, ("the field is transient and its time step is not declared to shrink with the mesh "
                      "(config.json \"dt_over_h\"), so the time error does not fall under refinement")
    if TIME_SCHEME_ORDER[sch] is None:
        return None, (f"the declared time integrator {time_scheme!r} is explicit: for a parabolic equation it is "
                      f"stable only for dt <= C h^2, so with dt proportional to h it has no formal order")
    pt = float(TIME_SCHEME_ORDER[sch])
    return min(p, pt), how + f", {pt:g} in time ({sch}), dt proportional to h: min = {min(p, pt):g}"


def rms(values: Iterable) -> float:
    """RMS over points; a row of several numbers is one vector and counts by its length."""
    total, n = 0.0, 0
    for v in values:
        if isinstance(v, (list, tuple)):
            total += sum(float(c) ** 2 for c in v)
        else:
            try:
                comps = [float(c) for c in v]                   # numpy rows
                total += sum(c * c for c in comps)
            except TypeError:
                total += float(v) ** 2
        n += 1
    if n == 0:
        raise ValueError("no points")
    return math.sqrt(total / n)


def normwise_backward_error(residual_2: float, a_2: float, u_2: float,
                            b_2: float) -> float | None:
    """eta = ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2) from the four 2-norms
    (Rigal & Gaches 1967; Higham 2002, Thm 7.1). None when there is neither a field nor a
    load (the denominator is zero), so nothing can be said."""
    den = float(a_2) * float(u_2) + float(b_2)
    if not (den > 0.0 and math.isfinite(den)):
        return None
    return float(residual_2) / den


def matrix_norm_2(A) -> float:
    """||A||_2 of a (sparse) matrix: its largest singular value, by the Lanczos bidiagonalisation of
    scipy.sparse.linalg.svds (one triplet), else by the dense SVD for a small matrix."""
    import numpy as np
    n = min(A.shape)
    if n == 0:
        return 0.0
    if n <= 400 or not hasattr(A, "tocsr"):
        M = A.toarray() if hasattr(A, "toarray") else np.asarray(A, float)
        return float(np.linalg.norm(M, 2))
    from scipy.sparse.linalg import svds
    return float(svds(A.astype(float), k=1, return_singular_vectors=False)[0])


# THE SOLVER TEST from which eta <= solver_tol follows (math review of 7 Nov 2026, 2b): ||b - A u||_2 <= tol ||b||_2,
# the unpreconditioned relative 2-norm residual of the system on the dofs no condition holds, with the held values
# moved to its right-hand side, from a zero guess there (a test on a system that keeps the held dofs as rows is
# another test). This is its one definition: core.coupling_driver, core.residual_check and core.residual_gate import
# it from here.
SOLVER_TEST = "relative_residual_2norm"


def declared_solve_bound(solver_tol, solver_test=None) -> tuple[float | None, str]:
    """(the bound a normwise backward error is judged against, what it is) for the solver tolerance a run declares:
    a positive solver_tol is the bound only where the run also declares its solver's test to be SOLVER_TEST
    (config.json "solver_test": "relative_residual_2norm", which leaves eta <= tol); with any other test, or none, the
    backward error is REPORTED, not judged; solver_tol 0 declares a direct solve, whose backward error is reported, not
    judged (no a-priori bound holds for it without the factorisation's growth factor); (None, why) as well when
    nothing is declared."""
    if solver_tol is None or solver_tol == "":
        return None, "no solver tolerance is declared (solver_tol)"
    t = float(solver_tol)
    if not t > 0.0:
        return None, "a direct solve is declared (solver_tol 0): its backward error is reported, not judged"
    if str(solver_test or "").strip().lower() != SOLVER_TEST:
        return None, (f"the solver tolerance the run declares ({t:g}) is not declared to be of the test "
                      f"||b - A u||_2 <= tol ||b||_2, the unpreconditioned relative 2-norm residual of the system on "
                      f"the dofs no condition holds, with the held values moved to its right-hand side, from a zero "
                      f"guess there (config.json \"solver_test\": \"{SOLVER_TEST}\"; a test on a system that keeps "
                      f"the held dofs as rows is another test), the one from which a backward error at most tol "
                      f"follows: it is reported, not judged")
    return t, f"the solver tolerance the run declares ({t:g}, of the test {SOLVER_TEST})"
