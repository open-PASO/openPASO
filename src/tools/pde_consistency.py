"""Does the delivered field actually satisfy the equation the task stated?

WHY THIS EXISTS. Measured over 464 single-code runs, among
those with a complete level set the SELF-convergence order — computed
from the agent's own numbers, no reference — has a median of 1.96 (bare) and
1.99 (openPASO). The discretisations converge cleanly. So an order near zero
against an independent reference is almost never the finite element method
failing to converge; it is a field converging beautifully TO THE WRONG
FUNCTION (7% of all runs), or a field whose overall size is wrong by orders
of magnitude (11-30% of runs).

A refinement study cannot see either one, and neither can the agent's own
verdict: MESH_INDEPENDENCE = NOT_CONVERGED catches about three quarters of the
wrong runs but also fires on HALF the correct ones, so on its own it is close to
uninformative.

WHAT THIS CHECKS, AND WHY IT LEAKS NO REFERENCE SOLUTION. For any smooth test
function v that vanishes on the boundary, a field u solving

    L u = -div(K grad u) = f          with u prescribed on the boundary

satisfies the weak identity

    integral of u * (L* v)  ==  integral of f * v

where L* is the adjoint, and L* = L for symmetric constant K. Every ingredient
is PUBLIC: the operator and the source come from the task text, and the values
come from the agent's own run. No exact solution is used, none is
revealed, and nothing here can be run backwards to obtain one — a single
scalar identity per test function cannot reconstruct a field.

HOW IT IS MEASURED (the standard choices, each derived where it is made below):

  * each level's field is read on its OWN declared cells by their shape functions and integrated with a rule
    that refines with the level (level_quadrature); a level without declared cells, or a point set that does not
    change between levels, is not judged;
  * a fixed family of test functions omega^q p_m of both parities, omega the R-function of the declared geometry
    (Rvachev; a box, a disk, a union of boxes; any other polygon or polyhedron, declared or the boundary of the
    coarsest level's cells: the approximate distance field of its boundary, boundary_omega; vanishing exactly on
    the declared boundary, one rule for every domain), with exact symbolic
    derivatives (_omega_of, _W_of, _family);
  * the normwise backward error of the weak form on that family, ||a - l|| / (||a|| ||u_h|| + ||l||)
    (_backward_error_rows);
  * one decision rule for every variant, the catalogue's (core.consistency.weak_form): the backward error falls at
    every refinement and at least at its rate derived from the declared discretisation (_expected_rate) minus the
    shared tolerance TAU_P, or lies within the bound the discretisation error implies; no declared order, no check.

A wrong operator, a wrong source, or a source evaluated in the wrong coordinate frame leaves a
residual that refinement cannot remove; a field solving the stated equation leaves one that
falls at its derived rate.

THE VERDICTS say what is measured (Christian's F15a, 7 Nov 2026; in Lax's sense consistency is a property of a scheme
applied to the exact solution, not of a computed field): RESIDUAL_FALLS, RESIDUAL_DOES_NOT_FALL, NOT_APPLICABLE (the
catalogue's PASS, FAIL and NOT_CHECKABLE), and SOLVES_ITS_SYSTEM for the discrete rebuild (check_levels_discrete).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

try:
    from .vv_standards import (REFINEMENT_RATIO, TAU_P, falls_at_rate,
                               finest_pair_order, normwise_backward_error)
except ImportError:                       # loaded as a top-level module, src/tools on sys.path
    from vv_standards import (REFINEMENT_RATIO, TAU_P, falls_at_rate,
                              finest_pair_order, normwise_backward_error)


# THE VERDICTS (see the module text): what each says is what was measured
RESIDUAL_FALLS = "RESIDUAL FALLS"                                # the weak-form check passed (core.consistency.PASS)
RESIDUAL_DOES_NOT_FALL = "RESIDUAL DOES NOT FALL AT ITS RATE"   # it failed (core.consistency.FAIL)
SOLVES_ITS_SYSTEM = "SOLVES ITS DISCRETE SYSTEM"                 # check_levels_discrete: backward error <= solver_tol


def verdict_passed(verdict) -> bool:
    """Whether a verdict of this engine confirms the field: its residual falls (the weak form), or it solves its
    rebuilt discrete system to the declared solver tolerance (check_levels_discrete)."""
    return str(verdict) in (RESIDUAL_FALLS, SOLVES_ITS_SYSTEM)


def verdict_failed(verdict) -> bool:
    """Whether a verdict of this engine condemns the field: its residual does not fall at its rate."""
    return str(verdict) == RESIDUAL_DOES_NOT_FALL


@dataclass
class LevelResult:
    level: int
    n_points: int
    residual: float
    detail: str = ""
    umax: float = 0.0           # the field's largest magnitude at this level
    scale: float = float("nan")     # the discrete check: A u as a multiple of the load (least squares)
    left: float = float("nan")      # ... and what is left of the load after that factor
    bound: float = float("nan")     # ||l|| over the test-function family (reported)
    h: float = float("nan")         # mesh size of this level (interface_stats.mesh_size of its declared cells)
    q: float = float("nan")         # formal rate of its relative residual (see _decide)
    kind: str = ""                  # how its field was reconstructed and integrated
    norm_a: float = float("nan")    # ||A||, the norm of the level's form (its step operator's for a time step)
    exact: bool = False             # the exact solution satisfies the form with declared data alone (_equation_forms)


@dataclass
class ConsistencyResult:
    levels: list = field(default_factory=list)
    rate: float | None = None
    verdict: str = "UNKNOWN"
    explanation: str = ""
    rate_expected: float | None = None   # the derived rate of the backward error (_expected_rate)
    rate_parts: dict = field(default_factory=dict)
    bound: float | None = None           # the level change the bound eta <= ||u - u_h|| / ||u_h|| reads (_bound_of)
    bound_why: str = ""                  # why there is no bound
    formal_order: float | None = None    # the formal order the field declares (check_equation's q_max)

    def as_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "explanation": self.explanation,
            "observed_rate": self.rate,
            "levels": [{"level": r.level, "points": r.n_points,
                        "relative_weak_residual": r.residual,
                        **({"mesh_size": r.h} if r.h == r.h else {}),
                        **({"integrated_as": r.kind} if r.kind else {}),
                        "detail": r.detail} for r in self.levels],
        }


# TEST FUNCTIONS OF BOTH PARITIES (G1-B1). One weight even about each mid-line of the domain is blind to every error
# odd about it ((e, L* W) = 0 for an odd error e; measured: 5 % of an odd function added to the exact field read like
# the exact field), so the weight multiplies all products of {1, xi_d}, which carry every parity (2-D: 1, xi, eta,
# xi eta; 3-D: the eight products). The weight is the R-function omega of the declared domain (_omega_of, below).
import functools


def _as_tensor(coeff, dim: int) -> list:
    if isinstance(coeff, (int, float)):
        return [[float(coeff) if i == j else 0.0 for j in range(dim)]
                for i in range(dim)]
    rows = [[float(c) for c in row] for row in coeff]
    if len(rows) != dim or any(len(r) != dim for r in rows):
        raise ValueError(f"coefficient tensor is not {dim}x{dim}")
    for i in range(dim):
        for j in range(i + 1, dim):
            if abs(rows[i][j] - rows[j][i]) > REL_FLOOR * max(abs(rows[i][j]), abs(rows[j][i])):
                raise ValueError(
                    "the coefficient tensor is not symmetric; this check "
                    "assumes a self-adjoint operator, so a non-symmetric K "
                    "needs the true adjoint and is refused rather than "
                    "answered wrongly")
    return rows


def _eval_source(expr: str, pts, dim: int):
    """Evaluate the task's source expression at the points, in PYTHON syntax."""
    import numpy as np
    names = ["x", "y", "z"][:dim]
    env = {n: np.asarray([p[d] for p in pts], dtype=float)
           for d, n in enumerate(names)}
    env.update({"np": np, "pi": math.pi, "sin": np.sin, "cos": np.cos,
                "exp": np.exp, "log": np.log, "sqrt": np.sqrt,
                "tan": np.tan, "tanh": np.tanh, "sinh": np.sinh,
                "cosh": np.cosh, "abs": np.abs, "Abs": np.abs})
    from core.safe_expr import evaluate                      # read and evaluated, never run (security rule 2)
    out = evaluate(expr, env)
    return np.asarray(out, dtype=float) * np.ones_like(env[names[0]])


# ── THE LEVEL'S OWN FIELD, INTEGRATED WITH A RULE THAT REFINES WITH THE LEVEL (G1-A1) ──────
#
# The identity used to be integrated with a midpoint rule on whatever points were handed in.
# On the fixed 44 x 44 grid of evaluation points the quadrature error is a floor of about
# (pi H)^2 / 6 = 8.5e-4 that no refinement of the mesh can lower, so exact solutions failed the
# check (measured on six instances: flat 8.4e-4 to 8.5e-4, 5.8e-3, 4.7e-2). A quadrature
# must refine with the discretisation it judges.
#
# So each level's field is read on its OWN DECLARED cells (core.declared_cells: its cells file or the cells its
# result file carries), by their Lagrange shape functions of degree k = 1, 2, isoparametric (tools.interface_stats.
# shape, VTK node order), and integrated with a rule exact to degree 5 on every cell (3^d Gauss points on
# quadrilaterals and hexahedra, the 7-point rule on triangles (Strang & Fix 1973 / Dunavant 1985), the 27-point conical
# product rule on tetrahedra (Stroud 1971)), which makes the quadrature error of (field x smooth test function) far
# below the residual it measures. Nothing is reconstructed from nodes without declared cells (no Delaunay simplices,
# no tensor grid read from coordinates, no cell-centre stencils): such a level is not judged.
#
# The formal rate of the relative residual is q = k + 1 on cells of degree k (see _decide). The levels are ordered by
# their mesh size h, Celik's (|domain| / N)^(1/d) of the declared cells (interface_stats.mesh_size, one definition
# for every rate the catalogue measures), and the refinement ratio of the finest pair is measured, not assumed. A
# level set whose points do not change with the level is NOT_APPLICABLE: no rule integrates a fixed point set more
# accurately at the next level.
#
# THE COORDINATE IDENTITY OF THE ENGINE: interface_stats.coord_rel of the digits the caller's files print (the entry
# points take `digits`; without them, the full-precision identity). Two copies of one coordinate agree to it, a node
# is ON a face to it, and the cells cover the domain to it (_MEASURE_TOL, the same number).
from tools.interface_stats import REL_FLOOR, coord_rel as _coord_rel_engine, coord_tol as _coord_tol  # noqa: E402
from tools import boundary_omega as _BO  # noqa: E402
_IDENTITY = [_coord_rel_engine(None)]


def _crel() -> float:
    """The coordinate identity of the call in progress (the entry point's `digits`)."""
    return _IDENTITY[-1]


def _digits_of_identity():
    """The print digits of the call in progress (the entry point's `digits`), None for the full-precision identity."""
    return _DIGITS[-1]


_DIGITS = [None]


class _digits_of:
    """with _digits_of(digits): the engine's coordinate identity for the files printed with `digits`."""

    def __init__(self, digits):
        self.c = _coord_rel_engine(digits)
        self.d = digits
        self.bo = _BO.identity(digits)               # the domain readers of boundary_omega at the same identity

    def __enter__(self):
        _IDENTITY.append(self.c)
        _DIGITS.append(self.d)
        self.bo.__enter__()

    def __exit__(self, *exc):
        self.bo.__exit__(*exc)
        _DIGITS.pop()
        _IDENTITY.pop()
        return False

_GAUSS3_01 = ((0.5 - 0.5 * 0.7745966692414834, 5 / 18), (0.5, 8 / 18),
              (0.5 + 0.5 * 0.7745966692414834, 5 / 18))          # 3-point Gauss on [0, 1]


def _tet_rule():
    """27-point conical product rule on the unit tetrahedron (Stroud 1971, Approximate
    Calculation of Multiple Integrals, sec. 8.7): Gauss-Jacobi points in the collapsed
    coordinates, positive weights summing to 1/6, exact for every polynomial of degree <= 5."""
    import numpy as np
    from scipy.special import roots_jacobi, roots_legendre
    xs, ws = roots_jacobi(3, 2.0, 0.0)
    xt, wt = roots_jacobi(3, 1.0, 0.0)
    xw, ww = roots_legendre(3)
    pts, wts = [], []
    for a, wa in zip((1 + xs) / 2, ws / 8.0):
        for b, wb in zip((1 + xt) / 2, wt / 4.0):
            for c, wc in zip((1 + xw) / 2, ww / 2.0):
                pts.append((a, b * (1 - a), c * (1 - a) * (1 - b)))
                wts.append(wa * wb * wc)
    return np.asarray(pts), np.asarray(wts)


def _reference_rule(shape: str):
    """(points, weights) on the reference cell of `shape`, exact to degree 5."""
    import itertools

    import numpy as np
    if shape == "triangle":                          # reference (0,0), (1,0), (0,1); area 1/2
        P = np.asarray([(l1, l2) for l1, l2, _ in _TRI7])
        return P, np.asarray([w for _, _, w in _TRI7]) * 0.5
    if shape == "tetra":
        return _tet_rule()
    dim = 2 if shape == "quad" else 3                # reference [0, 1]^d
    pts, wts = [], []
    for combo in itertools.product(_GAUSS3_01, repeat=dim):
        pts.append(tuple(a for a, _ in combo))
        wts.append(math.prod(w for _, w in combo))
    return np.asarray(pts), np.asarray(wts)


# the reference shape of each declared cell type (tools.interface_stats.REFERENCE_NODES), for its integration rule
_SHAPE_OF = {(2, 3): "triangle", (2, 6): "triangle", (2, 4): "quad", (2, 9): "quad", (3, 4): "tetra", (3, 10): "tetra",
             (3, 8): "hexahedron", (3, 27): "hexahedron"}


def _box_measure(box) -> float:
    return math.prod(float(hi) - float(lo) for lo, hi in box)


def _domain_ident(domain) -> tuple:
    """(the coordinate identity as a distance, the extent) of a declared domain: interface_stats.coord_tol of the call's
    print digits, the domain's extent and its largest |coordinate| (the one definition); (None, None) for none."""
    import numpy as np
    kind = domain[0]
    if kind in ("box", "regions"):
        boxes = [domain[1]] if kind == "box" else list(domain[1])
        lo = np.min([[float(b[0]) for b in bx] for bx in boxes], axis=0)
        hi = np.max([[float(b[1]) for b in bx] for bx in boxes], axis=0)
    elif kind == "disk":
        c, R = np.asarray(domain[1], float), float(domain[2])
        lo, hi = c - R, c + R
    elif kind in ("polygon", "polyhedron"):
        bb = _omega_of(domain)[2]
        lo, hi = np.array([float(b[0]) for b in bb]), np.array([float(b[1]) for b in bb])
    else:
        return None, None
    ext = float(np.max(hi - lo)) or 1.0
    return _coord_tol(_digits_of_identity(), ext, np.vstack([lo, hi])), ext


def _boundary_l1(domain) -> float | None:
    """sum_F |F| ||n_F||_1 over the boundary faces F of a declared domain (n_F the unit outward normal): for a box and a
    union of boxes the outer boundary's measure (axis-aligned faces, ||n||_1 = 1; a face two boxes share is inside the
    union and counts for neither); for a polygon each straight edge's |dx| + |dy| and each arc's integral of |n_x| +
    |n_y| (by its angle, exactly); for a polyhedron each triangle's |a_x| + |a_y| + |a_z|, a its area vector; for a disk
    8 R. None for another domain."""
    import numpy as np
    kind = domain[0]
    if kind in ("box", "regions"):
        boxes = [list(domain[1])] if kind == "box" else [list(b) for b in domain[1]]
        boxes = [[(float(lo), float(hi)) for lo, hi in b] for b in boxes]
        dd = len(boxes[0])

        def face(b, k):
            return float(np.prod([hi - lo for a, (lo, hi) in enumerate(b) if a != k])) if dd > 1 else 1.0
        tot = sum(2.0 * face(b, k) for b in boxes for k in range(dd))
        for i in range(len(boxes)):
            for j in range(len(boxes)):
                if i == j:
                    continue
                for k in range(dd):
                    if boxes[i][k][1] == boxes[j][k][0]:           # box i's upper face on box j's lower face
                        shared = 1.0
                        for a in range(dd):
                            if a != k:
                                shared *= max(0.0, min(boxes[i][a][1], boxes[j][a][1])
                                              - max(boxes[i][a][0], boxes[j][a][0]))
                        tot -= 2.0 * shared                         # inside the union: neither box's boundary
        return tot
    if kind == "disk":
        return 8.0 * float(domain[2])
    if kind == "polygon":
        tot = 0.0
        for loop in domain[1]:
            for e in loop:
                (x0, y0), (x1, y1) = e[0], e[1]
                if len(e) == 2:
                    tot += abs(x1 - x0) + abs(y1 - y0)
                else:                                              # an arc about e[2] through the angle e[3]
                    (cx, cy), th = e[2], float(e[3])
                    R = math.hypot(x0 - cx, y0 - cy)
                    a0 = math.atan2(y0 - cy, x0 - cx)
                    t = np.linspace(a0, a0 + th, 2049)
                    g = np.abs(np.cos(t)) + np.abs(np.sin(t))
                    tot += abs(float(np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(t)))) * R     # the trapezoid rule
        return tot
    if kind == "polyhedron":
        V, T, _sh = _BO._shells(domain)
        a = 0.5 * np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        return float(np.abs(a).sum())
    return None


def _MEASURE_TOL(d: int, domain=None) -> float:
    """Relative tolerance on covering the domain, DERIVED (the mathematical review of batch 12, section 3): a tiling's
    total measure changes only through its boundary nodes, and each printed coordinate moves by at most half the
    coordinate identity tol (_domain_ident), so to first order |Delta M| <= (tol / 2) sum_F |F| ||n_F||_1
    (_boundary_l1); relative to |Omega|. For a box with sides a_i that is tol sum_i 1 / a_i (until then 2 d tol /
    extent, which holds for a cube only, twice the derived value there and smaller than it for an elongated box). A
    disk: (tol / 2) 8 R / (pi R^2). Without a declared domain the identity's relative size, as before."""
    tol, ext = _domain_ident(domain) if domain is not None else (None, None)
    if tol is None:
        return 2 * d * _crel()
    if domain[0] == "disk":
        R = float(domain[2])
        return 0.5 * tol * 8.0 * R / (math.pi * R * R)
    L1 = _boundary_l1(domain)
    M = _domain_measure(domain)
    if L1 is None or not M:
        return 2 * d * tol / ext
    return 0.5 * tol * L1 / float(M)


def _order_and_refinement(quads: dict):
    """Levels sorted coarse to fine by h, plus a NOT_APPLICABLE reason when two levels carry the
    same points (a fixed point set) or when a finer level does not refine."""
    import numpy as np
    good = {lvl: qd for lvl, qd in quads.items() if isinstance(qd, dict)}
    order = sorted(good, key=lambda lvl: (-good[lvl]["h"], lvl))
    for a, b in zip(order, order[1:]):
        Pa, Pb = good[a]["P"], good[b]["P"]
        if good[a]["n"] == good[b]["n"] and len(Pa) == len(Pb) and \
                np.allclose(np.sort(Pa, axis=0), np.sort(Pb, axis=0), rtol=0,
                            atol=_coord_tol(_digits_of_identity(), float(np.ptp(Pa, axis=0).max() or 1.0), Pa)):
            return order, (f"levels {a} and {b} carry the same points: the point set does not "
                           f"change with the level, so no refinement study of the identity can be "
                           f"made from it. Give each level's own mesh nodes (or the solver's own "
                           f"output) rather than a fixed set of evaluation points")
        if good[b]["h"] >= good[a]["h"]:
            return order, (f"level {b} does not refine level {a} (h = {good[b]['h']:.4g} against "
                           f"{good[a]['h']:.4g})")
    return order, ""


def _is_declared(val) -> bool:
    """A level's declared cells given as (cells, degree)."""
    return isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], int) and not isinstance(val[1], bool)


def _declared(cl, d):
    """A level's declared cells as (cells, degree): given so, or a mesh file's [(meshio type, connectivity)]
    (core.declared_cells.from_meshio); None when there are none."""
    if not cl:
        return None
    if _is_declared(cl):
        return cl
    from core.declared_cells import from_meshio
    try:
        return from_meshio(cl, d)
    except ValueError:
        return None


def check_levels(levels: dict, source_expr: str, coefficient,
                 box: list, reaction: float = 0.0, cells: dict | None = None,
                 q_max: float | None = None, digits=None) -> ConsistencyResult:
    """Does the field satisfy -div(K grad u) + c u = f on `box`, level by level?

    `levels` maps a level number to a list of (coords..., u) rows: the level's own mesh nodes
    and the field's values there. `cells` maps a level to (points, its declared cells (cells, degree) or a mesh
    file's [(cell type, connectivity)], values), which are integrated on those cells; a level without declared cells
    is not judged (its field is read by its own elements only).

    `reaction` is the constant c. `q_max` the formal order the field declares (check_equation: without it the check
    is not checkable). The operator stays self-adjoint, so the adjoint of each test
    function gains exactly + c v. Without it a reacting field is judged against another
    equation: measured on two correct coupled runs, side A (c = 10) read 1.79e-02 -> 5.18e-03
    -> 1.63e-03 with the term and a flat 3.5e-01 without it.
    """
    import numpy as np
    d = len(box)
    data = {lvl: (np.asarray(rows, float)[:, :d], np.asarray(rows, float)[:, d:d + 1], None)
            for lvl, rows in levels.items()}
    for lvl, val in (cells or {}).items():
        if _is_declared(val):                          # the declared cells of a level given as rows
            if lvl in data:
                data[lvl] = (data[lvl][0], data[lvl][1], val)
            continue
        pts, cl, vals = val
        data[lvl] = (np.asarray(pts, float)[:, :d], np.asarray(vals, float).reshape(len(pts), -1)[:, :1],
                     _declared(cl, d))
    spec = {"kind": "scalar", "k": coefficient, "reaction": float(reaction or 0.0), "source": source_expr,
            "col": {"u": 0}}
    return check_equation(data, spec, ("box", tuple(tuple(map(float, b)) for b in box)), q_max=q_max,
                          digits=digits)[0]

# The 7-point, degree-5 rule on the reference triangle (barycentric l1, l2; weights sum to 1).
_TRI7 = ((1 / 3, 1 / 3, 0.225),
         (0.059715871789770, 0.470142064105115, 0.132394152788506),
         (0.470142064105115, 0.059715871789770, 0.132394152788506),
         (0.470142064105115, 0.470142064105115, 0.132394152788506),
         (0.797426985353087, 0.101286507323456, 0.125939180544827),
         (0.101286507323456, 0.797426985353087, 0.125939180544827),
         (0.101286507323456, 0.101286507323456, 0.125939180544827))


# ── THE DISCRETE RESIDUAL, ON THE SIDE'S OWN NODES ───────────────────────────
#
# WHY. The weak identity above integrates against a smooth test function, so it reads the
# FALL of a residual that is O(h^2) for every right field; a wrong field is told apart only
# once three levels show it flat. A field that IS the solution of its own discrete system is
# told apart at once: rebuild the system on the nodes the side dumped and apply it to the
# dumped values, and at every node inside the box the residual is round-off. Measured on a
# coupled round with a 2x2 conductivity, on the sides' own dumps: the right sides read
# 7e-12 .. 2e-9 of the load at every level (deal.II on its bilinear cells, NGSolve on its
# nodes' triangles, which here are netgen's own), the same fields judged with the scalar
# K[0][0] read 0.45 .. 1.0, and a side that had solved with K[0][0] read 0.59 .. 0.65.
#
# WHAT IS MEASURED. The normwise backward error of the dumped field u in the rebuilt system,
# over the rows of the nodes strictly inside the box,
#
#     eta = ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2)   (the solvers' norm)
#
# (Rigal & Gaches 1967; Higham 2002, Accuracy and Stability of Numerical Algorithms, Thm 7.1):
# the smallest relative perturbation of A and b of which u is the exact solution. It is the
# standard measure of how well a vector solves a linear system, it needs no load to be nonzero
# (a field driven by its boundary data alone has b = 0 inside and still a finite eta), and the
# zero field reads exactly 1 whenever there is a load.
#
# WHAT CONFIRMS. eta at most the solver tolerance the run DECLARES (config.json "solver_tol"), at every level, where the
# run also declares that tolerance to be of the test ||b - A u||_2 <= tol ||b||_2, the unpreconditioned relative 2-norm
# residual of the system on the dofs no condition holds, with the held values moved to its right-hand side, from a zero
# guess there (config.json "solver_test": "relative_residual_2norm"; a test on a system that keeps the held dofs as rows
# is another test): that test leaves eta <= tol (vv_standards.declared_solve_bound); with another test, or none, eta is
# reported, not judged. solver_tol 0 declares a direct solve,
# whose backward error is reported, not judged (no a-priori bound holds without the factorisation's growth factor).
# Without a declared tolerance the backward error is reported and not judged: openPASO holds no solver tolerance of
# its own (NORM_v1: no number but TAU_P and the quantities a run states).




def _k_matrix(coefficient):
    """A coefficient as a 2x2 matrix: k times the identity for one number."""
    import numpy as np
    if isinstance(coefficient, (int, float)):
        return float(coefficient) * np.eye(2)
    K = np.asarray(coefficient, dtype=float)
    if K.size != 4:
        raise ValueError("the coefficient is neither one number nor a 2x2 matrix")
    return K.reshape(2, 2)


def _assemble(X, cells, degree, K, c, source_expr):
    """(A, b) of -div(K grad u) + c u = f on the DECLARED cells (VTK order) of Lagrange `degree`: A_ij the integral of
    (K grad phi_j) . grad phi_i + c phi_j phi_i by each cell's degree-5 rule and its own shape functions
    (tools.interface_stats.shape); b = M f(nodes), the source's nodal interpolant through the cells' consistent mass
    matrix M, the load the served participants assemble (as before the declared cells)."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from tools.interface_stats import cell_type
    groups: dict = {}
    for cl in cells:
        groups.setdefault(cell_type(X.shape[1], len(cl), degree), []).append(cl)
    rows, cols, vals, mvals = [], [], [], []
    for key, cs in groups.items():
        conn = np.asarray(cs, int)
        P, w, _V, _G, (conn, N, dNx) = _quad_cells_grad(X, conn, np.zeros((len(X), 1)), key)
        nc, nq = conn.shape[0], N.shape[0]
        wq = w.reshape(nc, nq)
        KG = np.einsum("ij,cqaj->cqai", K, dNx)                            # K grad phi_a
        Me = np.einsum("cq,qa,qb->cab", wq, N, N)
        Ae = np.einsum("cq,cqai,cqbi->cab", wq, dNx, KG) + c * Me
        na = conn.shape[1]
        rows.append(np.repeat(conn, na, axis=1).ravel())
        cols.append(np.tile(conn, (1, na)).ravel())
        vals.append(Ae.reshape(nc, -1).ravel())
        mvals.append(Me.reshape(nc, -1).ravel())
    ij = (np.concatenate(rows), np.concatenate(cols))
    A = coo_matrix((np.concatenate(vals), ij), shape=(len(X), len(X))).tocsr()
    M = coo_matrix((np.concatenate(mvals), ij), shape=(len(X), len(X))).tocsr()
    f = np.asarray(_eval_source(source_expr, X.tolist(), X.shape[1]), dtype=float).reshape(len(X))
    return A, M @ f


def check_levels_discrete(raw_levels: dict, source_expr: str, coefficient, box: list,
                          reaction: float = 0.0, solver_tol: float | None = None, cells: dict | None = None,
                          digits=None, solver_test: str | None = None) -> ConsistencyResult:
    """Does each level's dumped field solve the discrete system of -div(K grad u) + c u = f rebuilt on its own
    DECLARED cells (`cells` {level: (cells in VTK order, degree)}; core.declared_cells)? `raw_levels` maps a level to
    (x, y, u) rows at the side's mesh nodes (the dump's rows the cells index); `coefficient` is one number or a 2x2
    matrix, used as given. The residual is taken at the nodes strictly inside the box (at the coordinate identity of
    the files' `digits`) -- free whatever the boundary conditions. The residual of a level is the normwise backward
    error (see WHAT CONFIRMS above): SOLVES_ITS_SYSTEM when every level is at most `solver_tol`, a positive tolerance
    the run declares together with its test `solver_test` "relative_residual_2norm" (vv_standards.declared_solve_bound:
    only that test leaves eta <= tol); otherwise -- another test or none, a direct solve (solver_tol 0), or no declared
    tolerance -- NOT_APPLICABLE with the backward errors and the load factor measured (reported, not judged). A level
    without declared cells is not rebuilt."""
    import numpy as np
    from tools.vv_standards import matrix_norm_2
    K = _k_matrix(coefficient)
    c = float(reaction or 0.0)
    (x0, x1), (y0, y1) = box
    tol = _coord_tol(digits, max(x1 - x0, y1 - y0), [[x0, y0], [x1, y1]])
    res = ConsistencyResult()
    for lvl in sorted(raw_levels):
        a = np.asarray(raw_levels[lvl], dtype=float)
        if a.ndim != 2 or a.shape[1] < 3 or not np.isfinite(a[:, :3]).all():
            res.levels.append(LevelResult(lvl, len(a), float("nan"), "no finite rows of x, y and the field"))
            continue
        decl = (cells or {}).get(lvl)
        if not decl:
            res.levels.append(LevelResult(lvl, len(a), float("nan"), "the level declares no cells "
                                          "(cells_level<k>.json beside its dump): no system is rebuilt"))
            continue
        P, u = a[:, :2], a[:, 2]
        inner = (P[:, 0] > x0 + tol) & (P[:, 0] < x1 - tol) & (P[:, 1] > y0 + tol) & (P[:, 1] < y1 - tol)
        if not inner.any():
            res.levels.append(LevelResult(lvl, len(P), float("nan"), "no node lies inside the box"))
            continue
        try:
            A, b = _assemble(P, decl[0], decl[1], K, c, source_expr)
        except Exception as exc:                                # noqa: BLE001 -- not rebuildable
            res.levels.append(LevelResult(lvl, len(P), float("nan"), f"no system could be rebuilt on its declared "
                                          f"cells ({type(exc).__name__}: {str(exc)[:120]})"))
            continue
        Ai = A[inner]
        Au, bi = (Ai @ u), b[inner]
        normA = matrix_norm_2(Ai)                                # ||A||_2 over the inner rows
        eta = normwise_backward_error(float(np.linalg.norm(bi - Au)), normA,
                                      float(np.linalg.norm(u)), float(np.linalg.norm(bi)))
        if eta is None:
            res.levels.append(LevelResult(lvl, len(P), float("nan"), "zero field and zero load inside the box"))
            continue
        denom = normA * float(np.linalg.norm(u)) + float(np.linalg.norm(bi))
        bb = float(bi @ bi)
        s_ = float(Au @ bi) / bb if bb > 0 else float("nan")       # A u as a multiple of the load
        res.levels.append(LevelResult(lvl, len(P), eta, f"its own cells of degree {decl[1]}",
                                      umax=float(np.abs(u).max()), scale=s_,
                                      left=(float(np.linalg.norm(Au - s_ * bi)) / denom if bb > 0 else float("nan"))))
    good = [r for r in res.levels if math.isfinite(r.residual)]
    seq = ", ".join(f"{r.residual:.1e}" for r in good)
    factors = ", ".join(f"{r.scale:.3g}" for r in good)
    from tools.vv_standards import declared_solve_bound
    bound, bound_says = declared_solve_bound(solver_tol, solver_test)
    judged = bound is not None
    if judged and good and len(good) == len(res.levels) and all(r.residual <= bound for r in good):
        res.verdict = SOLVES_ITS_SYSTEM
        res.explanation = (
            f"rebuilt on its own declared cells with the full coefficient and the source, the discrete system of "
            f"this equation is solved by the field to a backward error of {seq} at the nodes inside the box, level "
            f"by level -- at most {bound:g}, the solver tolerance the run declares of its test: the field is that "
            f"system's solution. That says nothing about the values it holds on its boundary and interface, which "
            f"the interface and outer-boundary checks judge.")
    else:
        res.verdict = "NOT_APPLICABLE"
        res.explanation = (
            (f"rebuilt on its own declared cells with the full coefficient and the source, the discrete system of "
             f"this equation leaves a backward error of {seq} at the nodes inside the box, level by level (A u there "
             f"is {factors} times the load). "
             + (f"Below {bound:g}, the solver tolerance the run declares, at every level would confirm "
                f"that the field solves this system; above it, " if judged else
                ("No solver tolerance is declared (config.json \"solver_tol\"), so it is reported, not judged; "
                 if solver_tol in (None, "") else bound_says[:1].upper() + bound_says[1:] + "; "))
             + "the field may solve another discretisation of the same equation (another load rule or quadrature), "
               "so this check does not judge it -- the weak identity over three levels does." if good else
             "no level could be rebuilt: "
             + "; ".join(r.detail for r in res.levels if r.detail)[:300]))
    return res


# ONE DECISION RULE FOR EVERY VARIANT (scalar, elastic, thermo-elastic, and the coupling tools' per-level call): the
# catalogue's (core.consistency.weak_form).
#
# What theory says the residual does. For a test function v whose value and slope vanish on the boundary,
# a(u_h, v) - l(v) = (u_h - u, L* v) for the exact solution u, so |a(u_h, v) - l(v)| <= ||u_h - u||_0 ||L* v||_0. A
# field read by the solver's own declared cells of degree k is O(h^(k+1)) from u in L2, so the residual of a field
# that solves the stated equation falls at least at its derived rate (_expected_rate): the one rate rule of
# core.consistency.rate_rule, with its one tolerance TAU_P.
#
#   fewer than three levels, or R undefined     -> NOT_APPLICABLE (the catalogue's NOT_CHECKABLE)
#   the catalogue's PASS                         -> RESIDUAL_FALLS
#   its FAIL                                     -> RESIDUAL_DOES_NOT_FALL

_LOOK_FIRST = (
    "Look at the source term first -- a sign, a missing term, or an expression evaluated in "
    "element-local instead of global coordinates -- then the coefficient, then an element-local "
    "assembly defect (quadrature, a wrong map). This check does not see the boundary conditions.")


def _expected_rate(a: LevelResult, b: LevelResult) -> tuple:
    """(q, parts): THE DERIVED RATE of the normwise backward error between two levels a (coarser) and b (finer), from
    the declared discretisation alone (7 Nov 2026, decision 12.3).

    eta = ||r|| / (||A|| ||u_h|| + ||l||). The residual: for the exact solution u, r = l - A u_h = A (u - u_h) plus, for
    one step of a time scheme, its truncation error tau (the exact solution satisfies the declared scheme's step only
    up to tau = O(dt^p_t), p_t the scheme's order: 1 for backward Euler, 2 for Crank-Nicolson) and the previous step's
    error through the load; integrated by parts against the fixed smooth family, |a(u - u_h; v)| <= ||u - u_h||_0
    ||L* v||_0. So ||r|| falls at least like the field's L2 error on its own cells of degree k, h^(k+1), and not faster
    than the declared discretisation's order p = min(space, time, regularity) (vv_standards.formal_order_of; a time
    step refined with the mesh, dt proportional to h): ||r|| = O(h^q_r), q_r = min(k + 1, p) (each level's lv.q).
    A form that takes the BROKEN gradient of a field whose declared cells share no node (a discontinuous space, e.g.
    SIPG) integrates by parts with a jump term, sum over the faces of [u_h] (K grad v . n), bounded by
    ||[u_h]||_faces ||K grad v||_faces = O(h^(k+1/2)) O(h^(-1/2)) = O(h^k) (Arnold, Brezzi, Cockburn & Marini 2002):
    there q_r = min(k, p).
    A FORM NONLINEAR IN THE FIELD'S GRADIENT (the finite-strain forms, _finite_strain_form): r = A(u) - A(u_h) is the
    form's tangent at u applied to u - u_h, bounded as above, plus a remainder of the order of ||grad(u - u_h)||^2,
    O(h^(2k)), which is O(h^(k+1)) or smaller for every k >= 1: the same q_r.
    TWO ASSUMPTIONS OF A TRANSIENT FIELD (math review of 7 Nov 2026, 4d): (i) its discrete error is smooth in time:
    the step's mass term rho_c (e^N - e^(N-1)) / dt is of the order of the error e itself only when e changes smoothly
    from step to step (true for compatible initial data; with incompatible initial data Crank-Nicolson's error
    oscillates from step to step and q_r is not reached); (ii) only the last step is judged, the step's equation at t_N
    (catalogue_inputs: the earlier steps enter only its load, step N - 1 for a theta step and the whole history for
    the viscoelastic recursion), so an error of an earlier step is seen only through what it leaves at the last.
    The denominator: ||u_h|| converges to ||u||, and ||l|| = ||A u|| + O(||r||) <= ||A|| ||u||, so it scales like ||A||,
    THE NORM OF THE LEVEL'S FORM (its step operator's for a time step): bounded for a steady equation, M / dt + theta K
    for a theta step, whose mass term grows like 1 / dt (measured on FC1: ||A|| 0.138, 0.256, 0.495 at dt = 1/32,
    1/64, 1/128); on a broken space the broken gradient of a cell-wise function is not bounded by its L2 norm (the
    inverse inequality), so ||A|| grows like 1 / h there too (measured on DU2's SIPG P2 field: rate 0.995). Its growth
    between the two levels, rho_A = ln(||A_b|| / ||A_a||) / ln(h_a / h_b), is read from the two levels' own forms (the
    declared operator, coefficients, time step and cells; no value of the field enters). Hence q = q_r + rho_A.
    WHAT IT TELLS APART: a field marched with another scheme than the declared one leaves the declared step's residual
    at the other scheme's order. Backward Euler checked as Crank-Nicolson: the CN step's residual at the BE field is
    (rho_c / 2) dt (u^N - 2 u^(N-1) + u^(N-2)) / dt^2 = O(dt), so eta falls at 1 + rho_A ~ 2 while q = 2 + rho_A ~ 3
    (measured on FC1 with each level's own dt: BE 9.2e-4, 2.7e-4, 7.1e-5, rate 1.92; the CN field 1.2e-4, 4.5e-6,
    1.5e-7, rate 4.87). (None, parts) when the two levels' norms or sizes are not known."""
    qs = [x.q for x in (a, b) if x.q == x.q]
    qr = min(qs) if qs else None
    parts = {"field_order": qr}
    if qr is None:
        return None, parts
    if not (a.h == a.h and b.h == b.h and a.h > 0 and b.h > 0 and b.h < a.h):
        return qr, parts                       # no refinement ratio: the rate cannot be judged (weak_form says so)
    if not (a.norm_a == a.norm_a and b.norm_a == b.norm_a and a.norm_a > 0 and b.norm_a > 0):
        return None, {**parts, "why": "the norm of a level's form could not be computed"}
    rho = math.log(b.norm_a / a.norm_a) / math.log(a.h / b.h)
    parts.update(form_norm_rate=rho, form_norms=[a.norm_a, b.norm_a])
    return qr + rho, parts


def _decide(res: ConsistencyResult, q: float | None = None,
            r: float | None = None) -> ConsistencyResult:
    """Turn per-level residuals into a verdict by the catalogue's one rule (core.consistency.weak_form): the normwise
    backward error of the weak form on the fixed family falls at every refinement and at least at its derived rate q
    minus TAU_P over the two finest levels (_expected_rate), or lies within the bound the discretisation error implies
    (res.bound the field's level change, where the bound is established for the form, Form.bound_established; the
    form's growth rho_A and the declared formal order res.formal_order). `q` and `r` default to what the two finest levels carry; no rate is
    taken from anywhere else. RESIDUAL_FALLS (PASS), RESIDUAL_DOES_NOT_FALL (FAIL), NOT_APPLICABLE (the catalogue's
    NOT_CHECKABLE: fewer than three levels, or R undefined or not computable at a level)."""
    good = [lv for lv in res.levels if lv.residual == lv.residual]      # NaN out, +inf kept
    seq = " -> ".join(f"{lv.residual:.3e}" for lv in good)
    if len(good) >= 2:
        a, b = good[-2], good[-1]
        if q is None:
            q, res.rate_parts = _expected_rate(a, b)
        if r is None:
            # the levels' own mesh sizes (their declared cells); unknown sizes leave the rate unmeasured, as the
            # catalogue's rule says (core.consistency.weak_form: NOT CHECKABLE), never an assumed ratio
            r = a.h / b.h if (a.h == a.h and b.h == b.h and a.h > 0 and b.h > 0) else None
    res.rate_expected = q
    q = float("nan") if q is None else q             # only where fewer than two levels are judged: not checkable
    res.rate = finest_pair_order([lv.residual for lv in good], r) if (len(good) >= 2 and r is not None) else None
    from core.consistency import FAIL as _FAIL, PASS as _PASS, weak_form as _one_rule
    c = _one_rule("field", [lv.residual for lv in res.levels], [lv.bound for lv in res.levels],
                  h=[lv.h if lv.h == lv.h else None for lv in res.levels], q=q, level_change=res.bound,
                  bound_why=res.bound_why, form_growth=res.rate_parts.get("form_norm_rate"),
                  formal_order=res.formal_order)
    if c.status == _PASS:
        res.verdict = RESIDUAL_FALLS
        res.explanation = (
            f"{c.reason} ({seq}). This is "
            f"necessary, not sufficient, for the field to solve the equation you state; it says nothing about the "
            f"values on its boundary and interface, which the boundary and interface checks judge.")
        return res
    if c.status != _FAIL:
        res.verdict = "NOT_APPLICABLE"
        res.explanation = (c.reason + (f" ({seq})" if seq else "") + ". "
                           + "; ".join(lv.detail for lv in res.levels if lv.detail and lv.residual != lv.residual)[:300])
        return res
    res.verdict = RESIDUAL_DOES_NOT_FALL
    res.explanation = (
        f"{c.reason} ({seq}): the field does not behave like a solution of the stated equation. A field solving a "
        f"different equation levels off at the size of the difference or rises toward it. " + _LOOK_FIRST)
    return res


def check_levels_thermoelastic(levels: dict, source_x: str, source_y: str,
                               lam: float, mu: float, beta: float,
                               box: list, q_max: float | None = None, cells: dict | None = None,
                               digits=None) -> ConsistencyResult:
    """Does a DISPLACEMENT field satisfy -div(sigma_mech(u)) = f - beta grad T?

    `levels` maps a level number to rows of (x, y, T, ux, uy): the delivered
    temperature rides along because the momentum equation of a thermo-elastic
    problem carries it. With sigma = 2 mu eps(u) + lambda tr(eps) I - beta T I,
    equilibrium div(sigma) + f = 0 reads -div(sigma_mech(u)) = f - beta grad T,
    and against a v whose value and slope vanish on every face

        integral u . (L* v)  =  integral f . v  +  beta * integral T div v ,

    the thermal term integrated by parts once (v = 0 on the boundary). Every test
    function of the family (each phi_m in both momentum directions) is tested and the
    WORST decides the level, as in the isothermal check; beta = 0 reproduces it.

    WHY THIS EXISTS. The temperature of a thermo-elastic side was judged
    against its own heat equation while the displacement of the same side
    was judged against nothing: a run whose config stated NO body force
    (source_ux = source_uy = 0) solved a different problem, its displacement
    came out 400 times too small on both sides and converged cleanly, its
    temperature was right, and every self-consistency check passed. This is
    the check that separates a displacement solving the STATED momentum
    equation from one solving another -- a dropped body force in the deck, a
    missing thermal term, a wrong lambda or mu -- from the agent's own files
    and its own config, with no reference.
    """
    import numpy as np
    data = {lvl: (np.asarray(rows, float)[:, :2], np.asarray(rows, float)[:, 2:5], _declared((cells or {}).get(lvl), 2))
            for lvl, rows in levels.items()}
    spec = {"kind": "elasticity", "lam": float(lam), "mu": float(mu), "beta": float(beta), "f": [source_x, source_y],
            "col": {"T": 0, "u": [1, 2]}}
    return check_equation(data, spec, ("box", tuple(tuple(map(float, b)) for b in box)), q_max=q_max,
                          digits=digits)[0]

def check_levels_elastic(levels: dict, source_x: str, source_y: str,
                         lam: float, mu: float, box: list,
                         cells: dict | None = None, q_max: float | None = None, digits=None) -> ConsistencyResult:
    """Does a DISPLACEMENT field satisfy -div(sigma(u)) = f on this box?

    `levels` maps a level number to rows of (x, y, ux, uy). Every test function of
    the family is tested in both momentum equations and the WORST decides the level,
    so a component that is right cannot cover for one that is not.

    Calibrated (with the single symmetric test function this family extends) on a
    manufactured case not zero on the boundary (u = (sin(pi x) sin(pi y) + x,
    (sin(pi x) sin(pi y))/2 + y/2), lambda and mu of order 1e3): the exact field falls
    64.8x over levels 16 to 128, a 3 % error in one component stays flat.
    """
    import numpy as np
    data = {lvl: (np.asarray(rows, float)[:, :2], np.asarray(rows, float)[:, 2:4], None)
            for lvl, rows in levels.items()}
    for lvl, val in (cells or {}).items():
        if _is_declared(val):                          # the declared cells of a level given as rows
            if lvl in data:
                data[lvl] = (data[lvl][0], data[lvl][1], val)
            continue
        pts, cl, vals = val
        data[lvl] = (np.asarray(pts, float)[:, :2], np.asarray(vals, float).reshape(len(pts), -1)[:, :2],
                     _declared(cl, 2))
    spec = {"kind": "elasticity", "lam": float(lam), "mu": float(mu), "f": [source_x, source_y],
            "col": {"u": [0, 1]}}
    return check_equation(data, spec, ("box", tuple(tuple(map(float, b)) for b in box)), q_max=q_max,
                          digits=digits)[0]

# ══ THE WEAK FORM OF EVERY DECLARED EQUATION (one engine) ═══════════════════════════════════════════════════════
#
# WHAT IS MEASURED. For a field u_h of a declared equation, on a FIXED family of test functions v_m that vanish with
# their slope on the boundary of the field's own domain: THE NORMWISE BACKWARD ERROR OF THE WEAK FORM (Rigal & Gaches
# 1967; Higham 2002, Thm 7.1; vv_standards.normwise_backward_error, the one definition the discrete solve check uses),
#
#     eta = ||a(u_h; .) - l|| / (||a|| ||u_h|| + ||l||)        (_backward_error_rows)
#
# with the form a linear in the field (its coefficients frozen at u_h for a nonlinear equation), its matrix A on the
# field's nodal values on its declared cells (a(u; v_m) = (A U)_m), ||.|| over the family the root-mean-square over its
# test functions, ||u_h|| the exact L2 norm of the field's finite-element function (interface_stats), ||a|| the norm of
# A between
# the two. One definition, no case: with zero load the operator term alone carries the scale, the zero field reads 1.
# Wording: "the normwise backward error of the weak form on a fixed family of test functions; necessary, not
# sufficient". The family norm depends on the family (its basis): eta is a property of the field AND the family.

# THE WEAK FORMS (first order: the field's values and gradients on its own declared cells, integrated cell by cell):
#   scalar          (K grad u, grad v) + (b . grad u + c u, v) [+ (rho_c du/dt, v)] = (f, v); K a number, a matrix,
#                   an expression in x, y, z, or one number per region of the domain
#   nonlinear       (a(u) grad u, grad v) = (f, v), a(u) an expression in u
#   elasticity      (sigma(u) - beta T I, eps(v)) = (f, v), in 2-D and 3-D
#   near-incompr.   (2 mu eps(u), eps(v)) = (f, v) on SOLENOIDAL v = curl(W phi): the lambda div u term (the
#                   pressure) vanishes against div v = 0, so no pressure is needed and lambda -> infinity is harmless
#   Stokes, N.-S.   (mu grad u, grad v) [- (u (x) u, grad v)] = (f, v) on solenoidal v (the convective term
#                   integrated by parts once, div u = 0, v = 0 on the boundary; the convecting u_h frozen); and the
#                   continuity equation (div u, q) = 0; a pressure field by the momentum
#                   equation on the non-solenoidal family, (mu grad u, grad v) - (p, div v) [...] = (f, v)
#   biharmonic      (u, D lap^2 v) = (f, v) (the field's values only; v and its slope vanish on the boundary, so
#                   the clamped exact solution satisfies it; Morley's nonconforming field included)
#   viscoelastic    (sigma_e(g0 u(t) + g1 H(t)), eps(v)) = (f(t), v), H(t) = int_0^t exp(-(t-s)/t1) du/ds ds from
#                   the field's time steps, linear in time over each step
#   transient       the declared theta scheme at the last step: (rho_c (u^N - u^(N-1)) / dt, v)
#                   + theta a(u^N; v) + (1 - theta) a(u^(N-1); v) = theta (f^N, v) + (1 - theta) (f^(N-1), v)
#
# THE TEST FUNCTIONS: omega^q phi_m (see _omega_of and _W_of below: one R-function weight of the declared geometry
# for every domain), phi_m all products of {1, xi_d}; a vector equation takes v = omega^q phi_m e_d per direction, a
# solenoidal one v = curl(omega^q phi_m) (2-D) or curl(omega^q phi_m e_d) (3-D).
#
# THE RATE. For a field u_h and the exact u, a(u_h; v) - l(v) = a(u_h; v) - a(u; v) = (u_h - u, L* v) after
# integrating by parts (u_h - u in H^1 on its own cells, v and its slope zero on the boundary; for a nonlinear form,
# to first order in u_h - u), so |a - l| <= ||u_h - u||_0 ||L* v||_0: eta falls at least like the L2 error of the
# field on its own declared cells of degree k, h^(k+1) (one less where the form takes the broken gradient of a
# broken space), and not faster than the declared discretisation's own order (a transient field: min(space, time)),
# plus the growth of the norm of the level's form: the rate _expected_rate derives. Nothing is reconstructed from
# nodal values: a level without declared cells is not judged. The pass rule is the catalogue's
# (core.consistency.weak_form): eta falls at every refinement and at least at that rate minus TAU_P between the two
# finest levels, or lies within the bound the discretisation error implies where it is established for the form
# (Form.bound_established: an exact form, smooth coefficients, the field's values only or a conforming space).


def _sym():
    import sympy as sp
    return sp


# THE TEST FUNCTIONS (decision E4 revised, 5 Nov 2026): v_m = omega^q p_m, ONE RULE FOR EVERY DOMAIN.
#
# omega is one smooth function of the DECLARED geometry that is positive inside the domain and vanishes exactly on
# its boundary, composed from the boundary's pieces by Rvachev's R-functions (Rvachev 1982; Shapiro 2007,
# "Semi-analytic geometry with R-functions", Acta Numerica 2007): a half-space x_d - a >= 0 is its signed distance; the
# R-conjunction and R-disjunction of the system R_0^m with m = 1,
#     a AND b = (a + b - sqrt(a^2 + b^2)) sqrt(a^2 + b^2),    a OR b = (a + b + sqrt(a^2 + b^2)) sqrt(a^2 + b^2),
# are positive exactly where both (either) are, zero on the boundary of the intersection (union), analytic away from
# the points where both arguments vanish, and there (a corner) homogeneous of degree 2, so C^1. So
#   a box               omega = AND over its faces of (x_d - lo_d) and (hi_d - x_d)            (2-D and 3-D)
#   a disk              omega = (R^2 - |x - c|^2) / (2 R)
#   a union of boxes    omega = OR over the maximal boxes of the union (each tile grown along every axis order while
#   (regions; a notch,  it stays inside the union), which overlap across every internal face, so omega vanishes on
#   a side bounded by   the union's outer boundary only and never on a face between two tiles
#   its interface)
#   any other polygon   omega = the approximate distance field of its boundary (boundary_omega, which derives what the
#   or polyhedron       family needs of it: zero with unit gradient on the boundary, smooth up to it, homogeneous of
#                       degree one about its corners; hence its power below)
# p_m are all products of {1, xi_d} (both parities), xi_d the coordinate centred and scaled on the domain's bounding
# box.
# THE POWER q, ONE RULE FOR EVERY DOMAIN AND DEGREE. v vanishes on the boundary with as many derivatives as the form's
# integration by parts needs, q_ibp (_R_POWER):
#   q = 2  second-order equations (scalar, elasticity, the pressure's momentum equation, continuity)
#   q = 3  a solenoidal test function v = curl(omega^3 p_m) (Stokes, Navier-Stokes, near-incompressible)
#   q = 4  the biharmonic equation in its ultra-weak form (u, D lap^2 v)
# and the integration error at omega's corner set, where two boundary pieces meet (a vertex in 2-D, an edge in 3-D),
# is of strictly higher order than the rate p the field is judged at. The integrand the form evaluates takes k
# derivatives of v (_EVALUATED_DERIVATIVES: k = 1 for v and grad v, 2 for grad curl, 4 for lap^2 v), and omega is
# homogeneous of degree alpha about its corner set (_CORNER_DEGREE: alpha = 2 for the R_0^1 primitives, a box and a
# union of boxes, whose AND and OR are of degree 2 where both arguments vanish; alpha = 1 for the approximate distance
# field of any other polygon or polyhedron, a normalised distance; the disk has no corner set), so the integrand goes
# like r^(q alpha - k) there, and the cells within a few cells of the set carry an integration error of order
# h^(2 + q alpha - k) over it (2-D and 3-D alike), whatever the rule's degree and however finely the cells touching
# the set are subdivided. Of higher order than h^p:  q alpha > k + p - 2, and
#     q = max(q_ibp, floor((k + p - 2) / alpha) + 1),
# p the formal order the field DECLARES (q_max of check_equation, vv_standards.formal_order_of from its element, time
# scheme and regularity), at most the highest rate this check judges (_MAX_JUDGED_RATE = 3: its reconstructions are of
# degree at most two); never a rate read from the field's own levels, so the family is fixed before any level is read
# and the same at every level; without a declared order the check is not checkable on any domain, with that reason.
# For the box, the disk and the regions the power is q_ibp for every kind at every such rate; for a polygon or
# polyhedron it is (2, 2, 3, 5) at p = 2 and (3, 3, 4, 6) at p = 3. (Measured on an L-shape, the
# biharmonic identity's integration error with the exact solution, over the four test functions, on 8, 16, 32, 64
# cells per unit: with omega^4 1.7e-2, 5.7e-3, 1.5e-3, 4.0e-4, like h^2; with omega^5 2.4e-3, 2.0e-4, 2.6e-5, 3.3e-6,
# like h^3, and still like h^3 with the cells touching a vertex halved eight times, 7.9e-6 and 1.1e-6 on 32 and 64.)
# (The box keeps R_0^1: measured with R_0, of degree one at a corner, a right Q1 solution on 5 x 4, 10 x 8, 20 x 16
# cells read 2.1e-3, 1.7e-3, 5.8e-4, rate 1.57; with R_0^1, 8.9e-3, 2.5e-3, 6.2e-4, rate 2.01. On a 1 x 0.8 box from
# 5 x 4 to 80 x 64 cells, R_0 read rates 1.3, 1.9, 2.0, 2.0, and the distance field of that box, also of degree one at
# its corners, 1.9, 2.0, 2.0, 2.0: a deficit of R_0 on coarse levels, not of a corner of degree one.)
# Every derivative is symbolic (sympy) and evaluated exactly at the quadrature points. The family is the same at
# every level and its support is global.
_R_POWER = {"scalar": 2, "vector": 2, "solenoidal": 3, "bilaplace": 4}
_EVALUATED_DERIVATIVES = {"scalar": 1, "vector": 1, "solenoidal": 2, "bilaplace": 4}
_CORNER_DEGREE = {"box": 2, "regions": 2, "polygon": 1, "polyhedron": 1, "disk": None}


_MAX_JUDGED_RATE = float(max(k for k in __import__("tools.interface_stats", fromlist=["x"])._DEGREE.values()
                                if k is not None) + 1)


def _power_at(domain: tuple, kind: str, p: float) -> int:
    alpha = _CORNER_DEGREE[domain[0]]
    if not alpha:
        return _R_POWER[kind]
    return max(_R_POWER[kind], math.floor((_EVALUATED_DERIVATIVES[kind] + min(p, _MAX_JUDGED_RATE) - 2.0) / alpha) + 1)


def _family_reads_the_order(domain: tuple) -> bool:
    """True when some family kind takes another power at another rate the check judges (see above)."""
    return any(_power_at(domain, k, 0.0) != _power_at(domain, k, _MAX_JUDGED_RATE) for k in _R_POWER)


def _power(domain: tuple, kind: str, p: float | None = None) -> int:
    """q = max(q_ibp, floor((k + p - 2) / alpha) + 1) of a family kind on a domain, p the formal order the field
    declares (see above); p None only where the family does not read it."""
    if p is None:
        if _family_reads_the_order(domain):
            raise ValueError("the test functions of this domain are defined from the field's declared formal order")
        return _power_at(domain, kind, _MAX_JUDGED_RATE)
    return _power_at(domain, kind, float(p))


def _r_and(a, b):
    sp = _sym()
    r = sp.sqrt(a ** 2 + b ** 2)
    return (a + b - r) * r


def _r_or(a, b):
    sp = _sym()
    r = sp.sqrt(a ** 2 + b ** 2)
    return (a + b + r) * r


def _maximal_boxes(boxes) -> list:
    """The maximal boxes of a union of boxes: the union's grid cells (between every box's coordinates) grown from
    each cell along each axis order while the grown box stays inside the union. Their union is the union, and every
    face between two cells of the union lies inside one of them."""
    import itertools
    d = len(boxes[0])
    cuts = [sorted({float(b[k][j]) for b in boxes for j in (0, 1)}) for k in range(d)]

    def inside(idx):                                      # grid cell idx (one index per axis) inside the union?
        mid = [0.5 * (cuts[k][idx[k]] + cuts[k][idx[k] + 1]) for k in range(d)]
        return any(all(b[k][0] <= mid[k] <= b[k][1] for k in range(d)) for b in boxes)

    def all_inside(lo, hi):
        return all(inside(c) for c in itertools.product(*[range(lo[k], hi[k]) for k in range(d)]))

    cells = [c for c in itertools.product(*[range(len(cuts[k]) - 1) for k in range(d)]) if inside(c)]
    found = set()
    for c in cells:
        for order in itertools.permutations(range(d)):
            lo, hi = list(c), [i + 1 for i in c]
            for k in order:
                while lo[k] > 0 and all_inside([lo[j] - (j == k) for j in range(d)], hi):
                    lo[k] -= 1
                while hi[k] < len(cuts[k]) - 1 and all_inside(lo, [hi[j] + (j == k) for j in range(d)]):
                    hi[k] += 1
            found.add((tuple(lo), tuple(hi)))
    out = []
    for lo, hi in sorted(found):
        out.append(tuple((cuts[k][lo[k]], cuts[k][hi[k]]) for k in range(d)))
    # a box inside another adds nothing
    return [b for b in out if not any(o != b and all(o[k][0] <= b[k][0] and b[k][1] <= o[k][1] for k in range(d))
                                      for o in out)]


@functools.lru_cache(maxsize=64)
def _omega_of(domain: tuple):
    """(coordinate symbols, omega, bounding box) of a declared domain (see above; a "polygon" or "polyhedron": the
    approximate distance field of its boundary, boundary_omega)."""
    sp = _sym()
    if domain[0] in ("polygon", "polyhedron"):
        return _BO.omega_of_boundary(domain)
    if domain[0] == "disk":
        (cx, cy), R = domain[1], domain[2]
        xs = sp.symbols("x y")
        cx, cy, R = sp.nsimplify(cx), sp.nsimplify(cy), sp.nsimplify(R)
        om = (R ** 2 - (xs[0] - cx) ** 2 - (xs[1] - cy) ** 2) / (2 * R)
        return xs, om, ((cx - R, cx + R), (cy - R, cy + R))
    bxs = [domain[1]] if domain[0] == "box" else _maximal_boxes(list(domain[1]))
    d = len(bxs[0])
    xs = sp.symbols("x y z")[:d]
    om = None
    for box in bxs:
        g = None
        for k, (lo, hi) in enumerate(box):
            lo, hi = sp.nsimplify(lo), sp.nsimplify(hi)
            for f in (xs[k] - lo, hi - xs[k]):
                g = f if g is None else _r_and(g, f)
        om = g if om is None else _r_or(om, g)
    bb = tuple((min(b[k][0] for b in bxs), max(b[k][1] for b in bxs)) for k in range(d))
    return xs, om, bb


def _lambdify(domain: tuple, xs, exprs):
    """The expressions as one numpy function of the coordinates (a polygon's or polyhedron's omega through
    boundary_omega.numeric_function, which evaluates its S and the derivatives of S)."""
    if domain[0] in ("polygon", "polyhedron"):
        return _BO.numeric_function(domain, xs, exprs)
    from core.safe_expr import sympy_function               # evaluated by walking, never exec'd (security rule 2)
    return sympy_function(xs, exprs, "numpy", cse=True)


@functools.lru_cache(maxsize=64)
def _omega_numeric(domain: tuple):
    xs, om, _bb = _omega_of(domain)
    return _lambdify(domain, xs, om)


@functools.lru_cache(maxsize=64)
def _W_of(domain: tuple, kind: str = "scalar", p: float | None = None):
    """(coordinate symbols, [(omega^q, [(label, p_m)])]) of a declared domain, p the field's declared formal order
    (_power): one weight for every domain."""
    import itertools
    sp = _sym()
    xs, om, bb = _omega_of(domain)
    dim = len(xs)
    xis = [2 * (xs[k] - (sp.nsimplify(bb[k][0]) + sp.nsimplify(bb[k][1])) / 2)
           / (sp.nsimplify(bb[k][1]) - sp.nsimplify(bb[k][0])) for k in range(dim)]
    names = ("xi", "eta", "zeta")[:dim]
    phis = []
    for r in range(dim + 1):
        for subset in itertools.combinations(range(dim), r):
            phi = sp.Integer(1)
            for k in subset:
                phi = phi * xis[k]
            phis.append((f"omega^{_power(domain, kind, p)}" + "".join("*" + names[k] for k in subset), phi))
    return xs, [(om ** _power(domain, kind, p), phis)]


def _region_masks(domain: tuple, P):
    """One weight for every domain (omega vanishes on the declared boundary): every quadrature point carries it."""
    import numpy as np
    return [np.ones(len(P), bool)]


@functools.lru_cache(maxsize=128)
def _family(domain: tuple, kind: str, p: float | None = None):
    """[(label, region index, f(*coords) -> (v, grad v[, extra]))] for a family `kind`, p the field's declared formal
    order (_power):
      "scalar"      v (n,), grad v (n, d)
      "vector"      v = W phi e_d: v (n, d), grad v (n, d, d) [component, derivative]
      "solenoidal"  v = curl(W phi) (2-D) / curl(W phi e_k) (3-D): v (n, d), grad v (n, d, d)
      "bilaplace"   v (n,), lap^2 v (n,)"""
    sp = _sym()
    xs, boxes = _W_of(domain, kind, p)
    dim = len(xs)
    out = []
    for j, (W, phis) in enumerate(boxes):
        for label, phi in phis:
            psi = W * phi
            if kind == "scalar":
                exprs = [psi] + [sp.diff(psi, x) for x in xs]
                out.append((label, j, "scalar", _lambdify(domain, xs, exprs)))
            elif kind == "bilaplace":
                # each repeated derivative without sympy's rewriting of its result (simplify=False skips
                # factor_terms(signsimp(.)), which sympy applies to a derivative of order two and more): the same
                # function, in another algebraic form, so its values agree to round-off; the rewriting took 98 % of a
                # biharmonic judgement (485 to 493 s on SK2, batch 10 item 9)
                lap = sum(sp.diff(psi, x, 2, simplify=False) for x in xs)
                bil = sum(sp.diff(lap, x, 2, simplify=False) for x in xs)
                out.append((label, j, "bilaplace", _lambdify(domain, xs, [psi, bil])))
            elif kind == "vector":
                for d in range(dim):
                    v = [psi if c == d else sp.Integer(0) for c in range(dim)]
                    exprs = v + [sp.diff(v[c], x) for c in range(dim) for x in xs]
                    out.append((f"{label} e_{'xyz'[d]}", j, "vector", _lambdify(domain, xs, exprs)))
            elif kind == "solenoidal":
                if dim == 2:
                    curls = [[sp.diff(psi, xs[1]), -sp.diff(psi, xs[0])]]
                    tags = [""]
                else:
                    curls, tags = [], []
                    for k in range(3):
                        A = [psi if c == k else sp.Integer(0) for c in range(3)]
                        curls.append([sp.diff(A[2], xs[1]) - sp.diff(A[1], xs[2]),
                                      sp.diff(A[0], xs[2]) - sp.diff(A[2], xs[0]),
                                      sp.diff(A[1], xs[0]) - sp.diff(A[0], xs[1])])
                        tags.append(f" e_{'xyz'[k]}")
                for v, tag in zip(curls, tags):
                    exprs = v + [sp.diff(v[c], x) for c in range(dim) for x in xs]
                    out.append((f"curl({label}{tag})", j, "vector", _lambdify(domain, xs, exprs)))
            else:
                raise ValueError(kind)
    return out


def _eval_family(fam, P, masks):
    """[(label, v, grad v)] at the quadrature points P, zero outside each W's region."""
    import numpy as np
    n, d = P.shape
    coords = [P[:, k] for k in range(d)]
    out = []
    for label, j, shape, fn in fam:
        vals = [np.broadcast_to(np.asarray(a, float), (n,)) for a in fn(*coords)]
        m = masks[j] if j < len(masks) else np.ones(n, bool)
        if shape == "scalar":
            v = vals[0] * m
            g = np.stack(vals[1:1 + d], 1) * m[:, None]
        elif shape == "bilaplace":
            v, g = vals[0] * m, vals[1] * m
        else:
            v = np.stack(vals[:d], 1) * m[:, None]
            g = np.stack(vals[d:], 1).reshape(n, d, d) * m[:, None, None]
        out.append((label, v, g))
    return out


def _eval_expr(expr, P, t: float | None = None, u=None):
    """An expression in x, y[, z][, t][, u] at the points P (n, d) (Python syntax; ^ read as **)."""
    import numpy as np
    d = P.shape[1]
    env = {n: P[:, k] for k, n in enumerate("xyz"[:d])}
    env.update({"np": np, "pi": math.pi, "sin": np.sin, "cos": np.cos, "exp": np.exp, "log": np.log,
                "sqrt": np.sqrt, "tan": np.tan, "tanh": np.tanh, "sinh": np.sinh, "cosh": np.cosh, "abs": np.abs,
                "Abs": np.abs, "e": math.e})
    if t is not None:
        env["t"] = float(t)
    if u is not None:
        env["u"] = u
    from core.safe_expr import evaluate                      # read and evaluated, never run (security rule 2)
    out = evaluate(str(expr).replace("^", "**"), env)
    return np.asarray(out, dtype=float) * np.ones(len(P))


def _vec_source(spec, P, t=None):
    import numpy as np
    d = P.shape[1]
    names = spec.get("f") or []
    if len(names) < d:
        raise ValueError(f"the body force needs {d} components, {len(names)} are stated")
    return np.stack([_eval_expr(names[c], P, t) for c in range(d)], 1)


def _K_at(K, P, t=None):
    """The coefficient at the points: (n, d, d) (a number k is k I, an expression k(x) I, a matrix as it is)."""
    import numpy as np
    n, d = P.shape
    if isinstance(K, str):
        k = _eval_expr(K, P, t)
        return k[:, None, None] * np.eye(d)[None]
    A = np.asarray(K, float)
    if A.ndim == 0:
        return float(A) * np.broadcast_to(np.eye(d), (n, d, d))
    if A.shape != (d, d):
        raise ValueError(f"the coefficient is a {A.shape} matrix in {d} dimensions")
    return np.broadcast_to(A, (n, d, d))


# THE ONE READER OF A SIDE'S DECLARED DATA AT POINTS (7 Nov 2026). Every coefficient and source a side declares is
# read here, for the weak form, the conormal flux and the flux density's norm alike (core.catalogue_inputs passes the
# side's declaration): the value at a point is what the side declares THERE -- the value its region holding the point
# states (decl["regions"], each {"box": ((lo, hi), ...), <datum>: value, ...}), else the side's own (decl[<datum>]).
# A value is a number, a list (a vector datum, or a matrix for k), or an expression in x, y[, z][, t][, u].
def _region_index(regions, W):
    """The region of each point of W (n, d): the first declared box that holds it, at the coordinate identity; -1 for
    none."""
    import numpy as np
    n, d = W.shape
    idx = np.full(n, -1, int)
    e = _domain_ident(("regions", [r["box"] for r in regions]))[0] if regions else None   # the regions' one identity
    for i, r in enumerate(regions or []):
        m = idx < 0
        for k, (lo, hi) in enumerate(r["box"]):
            m &= (W[:, k] >= lo - e) & (W[:, k] <= hi + e)
        idx[m] = i
    return idx


def stated(decl: dict, name: str) -> bool:
    """Whether the side states the datum `name` (itself or in any of its regions)."""
    return decl.get(name) is not None or any(r.get(name) is not None for r in decl.get("regions") or [])


def datum_at(decl: dict, name: str, P, where=None, t=None, u=None, kind: str = "scalar"):
    """The declared datum `name` at the points P (n, d), as the side declares it there (above); `where` (n, d): the
    points that decide the region (a point inside the cell that holds each point, so that a point on a region's edge
    takes its own cell's region; default P). `kind` "scalar" -> (n,), "tensor" -> (n, d, d) (k), "vector" -> (n, m).
    ValueError naming the datum where a point lies in a region that states none and the side states none, or in no
    declared region."""
    import numpy as np
    P = np.asarray(P, float)
    n, d = P.shape
    regions = decl.get("regions") or []
    W = P if where is None else np.asarray(where, float)

    def one(v, sel):
        Q = P[sel]
        if kind == "tensor":
            return _K_at(v, Q, t)
        if isinstance(v, str):
            return _eval_expr(v, Q, t, None if u is None else np.asarray(u)[sel])
        a = np.asarray(v, float)
        if kind == "vector":
            return np.broadcast_to(a.reshape(1, -1), (int(sel.sum()), a.size)).copy()
        return np.full(int(sel.sum()), float(a))
    if regions:
        idx = _region_index(regions, W)
        if np.any(idx < 0):
            raise ValueError(f"a point lies in no declared region (reading {name})")
        out = None
        for i in sorted(set(idx.tolist())):
            sel = idx == i
            v = regions[i].get(name, decl.get(name))
            if v is None:
                raise ValueError(f"region {i} states no {name}, and the side states none")
            val = one(v, sel)
            if out is None:
                out = np.zeros((n,) + val.shape[1:])
            out[sel] = val
        return out
    v = decl.get(name)
    if v is None:
        raise ValueError(f"the side states no {name}")
    return one(v, np.ones(n, bool))


def _stress(G, lam, mu):
    """sigma = 2 mu eps + lam tr(eps) I from displacement gradients G (n, d, d) [component, derivative]; lam and mu
    numbers or per-point arrays (n,)."""
    import numpy as np
    eps = 0.5 * (G + np.transpose(G, (0, 2, 1)))
    d = G.shape[1]
    lam = np.asarray(lam, float).reshape(-1, 1, 1) if np.ndim(lam) else float(lam)
    mu = np.asarray(mu, float).reshape(-1, 1, 1) if np.ndim(mu) else float(mu)
    return 2.0 * mu * eps + lam * np.trace(eps, axis1=1, axis2=2)[:, None, None] * np.eye(d)[None]


class Form(NamedTuple):
    """One equation's weak form a(u; v) = l(v) on one level's quadrature (_equation_forms): its name, the unknown's
    columns, the test-function family, the integrand term(Vu, Gu, v, g) of a(u; v), LINEAR in the unknown's values
    and gradients, the integrand load(v, g) of l(v), and `reads`: the COMPUTED values the form reads beside the
    declared data (a coefficient frozen at the computed field, another computed field, the previous time step, the
    field's time history), each named; () where it reads declared data alone. `coefficients`: the declared data its
    term reads (the operator's coefficients, which the adjoint L* v carries). `derivatives`: how many derivatives of
    the field its term integrates (0: the field's values only, the biharmonic form (u, D lap^2 v) and the pressure's
    -(p, div v); 1: its gradient). `tangent`, `nonlinear`: below."""
    name: str
    unknown: list
    family: str
    term: Callable
    load: Callable
    reads: tuple = ()
    coefficients: tuple = ()
    derivatives: int = 1
    # A FORM NONLINEAR IN THE FIELD (the finite-strain forms, D6): `term` gives a(u_h; v) itself, and `tangent` its
    # derivative at the computed field, LINEAR in a change of the unknown's values and gradients: the operator whose
    # norm ||a|| the backward error takes (the linearisation at the computed solution, as for a nonlinear system)
    tangent: Callable | None = None
    nonlinear: bool = False

    @property
    def exact(self) -> bool:
        """THE PROPERTY (F7a, 7 Nov 2026): the exact solution of the declared problem satisfies this form with the
        declared data alone, a(u; v) = l(v): its coefficients and its load are declared data (functions of x and t,
        per region where the side states regions) and its unknown is the field itself. A form that reads a computed
        value (`reads`) is not exact: the exact solution satisfies it only up to that value's own error (one step of a
        time scheme, which reads the previous step, also up to the scheme's truncation error). The bound of
        core.consistency.weak_form applies only to an exact form; no equation is named in this rule."""
        return not self.reads

    def bound_established(self, spec: dict, broken: bool, degree: float | None = None) -> tuple:
        """(True, "") or (False, why): WHERE THE BOUND eta <= ||u - u_h|| / ||u_h|| + O(h^(2k+2)) IS ESTABLISHED for
        this form (core.consistency.weak_form; decision (b) of 7 Nov 2026): the form is exact; its coefficients are
        smooth over the domain (_smooth_data), so that L* v is smooth and a(u - P u; v) = (u - P u, L* v - P L* v) is
        of order h^(2k+2); and the form takes the field's values only, or the field lies in a conforming space (its
        declared cells share nodes; `broken` False), where integrating by parts leaves no face term. A broken space
        with a form that takes the field's broken gradient gets no bound (its face terms sum_F int_F [P u] K grad v .
        n are of the order of the bound itself): there only the rate decides.
        A FORM NONLINEAR IN THE FIELD'S GRADIENT (the finite-strain forms): a(u; v) - a(u_h; v) is its tangent at the
        exact solution applied to u - u_h, which the argument above bounds, plus a remainder of the order of
        ||grad(u - u_h)||^2, O(h^(2k)) for a field of degree k (`degree`); the bound then holds asymptotically,
        eta <= ||u - u_h|| / ||u_h|| (1 + O(h^k)) + O(h^(2k)), only where the remainder is of higher order than the
        bound itself, O(h^(k+1)): for k >= 2. For k = 1 the remainder is of the bound's own order, and the rate alone
        decides."""
        if self.nonlinear and not (degree is not None and degree >= 2):
            return False, ("the bound eta <= ||u - u_h|| / ||u_h|| is established for a form nonlinear in the field's "
                           "gradient only where the remainder of its linearisation, of the order of the gradient's "
                           "error squared, h^(2k), is of higher order than the bound, h^(k+1): for a field of degree "
                           f"k >= 2, and this field's degree is {'not known' if degree is None else f'{degree:g}'}; "
                           "the rate alone decides")
        if not self.exact:
            return False, ("the bound eta <= ||u - u_h|| / ||u_h|| needs a form the exact solution satisfies with the "
                           "declared data alone (Form.exact), and this form reads a computed value: "
                           + "; ".join(self.reads))
        smooth, why = _smooth_data(spec, self.coefficients)
        if not smooth:
            return False, (f"the bound eta <= ||u - u_h|| / ||u_h|| is established only for coefficients smooth over the "
                           f"domain, and {why}: the rate alone decides")
        if broken and self.derivatives > 0:
            return False, ("the bound eta <= ||u - u_h|| / ||u_h|| is not established on a broken space (the field's "
                           "declared cells share no node) for a form that takes the field's broken gradient: its face "
                           "terms are of the order of the bound itself, so the rate alone decides")
        return True, ""


# THE FUNCTIONS a coefficient expression may be built from and stay smooth everywhere: entire, so real-analytic on R^d
_ENTIRE = ("exp", "sin", "cos", "sinh", "cosh")


def _smooth_value(v) -> tuple:
    """(True, "") or (False, why): one declared value of a coefficient is smooth over the domain -- a number or a list
    of numbers (constant), or one expression built from the coordinates and numbers by sums, products, non-negative
    integer powers and the entire functions exp, sin, cos, sinh, cosh (real-analytic everywhere: a sufficient
    condition). Another expression (a quotient by a function of the coordinates, a root, a logarithm, abs, a step or
    piecewise function, or one that cannot be read) is not established smooth."""
    if isinstance(v, bool):
        return False, f"its value {v!r} is no number"
    if isinstance(v, (int, float)):
        return True, ""
    if isinstance(v, (list, tuple)):
        for c in v:
            ok, why = _smooth_value(c)
            if not ok:
                return ok, why
        return True, ""
    try:
        import sympy as sp
        from core.safe_expr import to_sympy                  # read, never run (security rule 2)
        e = to_sympy(str(v).replace("^", "**"))
    except Exception:                                        # noqa: BLE001
        return False, f"its expression {str(v)[:60]!r} cannot be read"
    for node in sp.preorder_traversal(e):
        if node.is_number or node.is_Symbol or isinstance(node, (sp.Add, sp.Mul)):
            continue
        if isinstance(node, sp.Pow):
            if (node.exp.is_Integer and node.exp >= 0) or (node.base.is_number and node.base.is_positive):
                continue
            return False, (f"its expression {str(v)[:60]!r} raises a function of the coordinates to a negative or "
                           f"fractional power, which is not established smooth")
        if isinstance(node, sp.Function) and node.func.__name__ in _ENTIRE:
            continue
        return False, (f"its expression {str(v)[:60]!r} contains {getattr(node.func, '__name__', type(node).__name__)}, "
                       f"which is not established smooth")
    return True, ""


def _same_value(a, b) -> bool:
    """Whether two declared values of one coefficient are the same function (numbers equal; lists entry by entry;
    expressions whose difference sympy simplifies to 0, exactly)."""
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(_same_value(x, y) for x, y in zip(a, b)))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return float(a) == float(b)
    try:
        from core.nonzero_certificate import is_zero         # an interval certificate first; the same answer
        from core.safe_expr import to_sympy                  # read, never run (security rule 2)
        return is_zero(to_sympy(str(a).replace("^", "**")) - to_sympy(str(b).replace("^", "**")))
    except Exception:                                        # noqa: BLE001
        return False


def _smooth_data(spec: dict, names) -> tuple:
    """(True, "") or (False, why): the coefficients `names` the side declares are smooth over its domain. A coefficient
    stated per region with more than one value (a region that states none takes the side's own) jumps across the
    regions' boundaries; one value over the domain is smooth when _smooth_value says so; one not stated takes the
    form's constant default."""
    regions = spec.get("regions") or []
    for nm in names:
        top = spec.get(nm)
        vals = ([r.get(nm, top) for r in regions] if regions else [top])
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        first = vals[0]
        if any(not _same_value(first, v) for v in vals[1:]):
            return False, f"its coefficient {nm} differs between the regions it is stated in (a jump)"
        ok, why = _smooth_value(first)
        if not ok:
            return False, f"its coefficient {nm}: {why}"
    return True, ""


def _equation_forms(spec: dict, qd: dict, domain: tuple) -> list:
    """[Form] of the field the spec declares on one level's quadrature `qd` {"P", "W", "V" (nq, m), "G" (nq, m, d)}:
    each equation's form a(u; v), LINEAR in the unknown's values Vu (nq, c) and gradients Gu (nq, c, d) with its
    coefficients frozen at the computed field (a(u_h) of nonlinear diffusion, the convecting velocity u_h of
    Navier-Stokes), so that a(u_h; v) = term(u_h's values, gradients) exactly; its load l(v), the data (the source, and
    the terms of other fields or of the previous time step, which the equation is not solved for); and what it reads
    beside the declared data (Form.reads, whence Form.exact). Every coefficient and source is read at the points by
    datum_at: per region where the side states regions."""
    import numpy as np
    P, V, G = qd["P"], qd["V"], qd["G"]
    n, d = P.shape
    col = spec["col"]
    kind = spec["kind"]

    def cols(name):
        c = col[name]
        return [c] if isinstance(c, int) else list(c)

    def D(name, kind_="scalar", t=None, u=None):
        return datum_at(spec, name, P, t=t, u=u, kind=kind_)

    def has(name):
        return stated(spec, name)

    def force(t=None):
        """The body force (n, d): the declared components f0.. (per region), or the legacy list spec["f"]."""
        if has("f0"):
            return np.stack([D(f"f{c}", t=t) for c in range(d)], 1)
        return _vec_source(spec, P, t)

    out = []
    if kind in ("scalar", "transient_scalar"):
        tN = float(spec["t"]) if kind == "transient_scalar" else None
        b = D("b", "vector", t=tN) if has("b") else None
        c = D("reaction", t=tN) if has("reaction") else 0.0
        K = D("k", "tensor", t=tN) if has("k") else _K_at(1.0, P)

        def space(Vu, Gu, v, g, wgt=1.0, K=K, b=b, c=c):
            q = np.einsum("nij,nj->ni", K, Gu[:, 0, :])
            low = (np.einsum("ni,ni->n", Gu[:, 0, :], b) if b is not None else 0.0) + c * Vu[:, 0]
            return wgt * (np.einsum("ni,ni->n", q, g) + low * v)
        if kind == "scalar":
            f = D("source")
            out.append(Form("the equation", cols("u"), "scalar", space, lambda v, g: f * v,
                            coefficients=("k", "b", "reaction")))
        else:
            th, dt = float(spec["theta"]), float(spec["dt"])
            fN, fP = D("source", t=tN), D("source", t=tN - dt)
            rhoc = D("rhoc", t=tN) if has("rhoc") else 1.0
            KP = D("k", "tensor", t=tN - dt) if has("k") else K
            bP = D("b", "vector", t=tN - dt) if has("b") else None
            cP = D("reaction", t=tN - dt) if has("reaction") else 0.0
            pc = cols("u_prev")
            VP, GP = V[:, pc], G[:, pc, :]

            def term(Vu, Gu, v, g):
                return space(Vu, Gu, v, g, th) + rhoc / dt * Vu[:, 0] * v

            def load(v, g):
                return ((th * fN + (1.0 - th) * fP) * v - space(VP, GP, v, g, 1.0 - th, KP, bP, cP)
                        + rhoc / dt * VP[:, 0] * v)
            out.append(Form(f"the {spec.get('scheme', 'theta')} step to t = {tN:g}", cols("u"), "scalar", term, load,
                            ("the previous time step (its load)",), coefficients=("k", "b", "reaction", "rhoc")))
    elif kind == "nonlinear_diffusion":
        f = D("source")
        a_u = D("a_u", u=V[:, cols("u")[0]])
        out.append(Form("the equation", cols("u"), "scalar",
                        lambda Vu, Gu, v, g: a_u * np.einsum("ni,ni->n", Gu[:, 0, :], g), lambda v, g: f * v,
                        ("the coefficient a(u) frozen at the computed field",), coefficients=("a_u",)))
    elif kind == "biharmonic":
        f = D("source")
        Dm = D("D")
        out.append(Form("the equation", cols("u"), "bilaplace", lambda Vu, Gu, v, bil: Dm * Vu[:, 0] * bil,
                        lambda v, bil: f * v, coefficients=("D",), derivatives=0))
    elif kind in ("elasticity", "viscoelastic") and spec.get("kinematics") == "finite_strain":
        out.append(_finite_strain_form(kind, spec, qd, cols("u"), D("lam"), D("mu"), force(spec.get("t"))))
    elif kind in ("elasticity", "near_incompressible", "viscoelastic"):
        lam, mu = D("lam"), D("mu")
        unk = cols("u_eff") if kind == "viscoelastic" else cols("u")
        f = force(spec.get("t"))
        beta = D("beta") if has("beta") else 0.0
        T = V[:, cols("T")[0]] if np.any(np.asarray(beta) != 0.0) and "T" in col else None

        if kind == "near_incompressible":
            def term(Vu, Gu, v, g):
                return np.einsum("nij,nij->n", np.asarray(mu).reshape(-1, 1, 1) * (Gu + np.transpose(Gu, (0, 2, 1))),
                                 g)
            fam = "solenoidal"
        else:
            def term(Vu, Gu, v, g):
                return np.einsum("nij,nij->n", _stress(Gu, lam, mu), g)
            fam = "vector"

        def load(v, g):
            out_ = np.einsum("ni,ni->n", f, v)
            if T is not None:
                out_ = out_ + beta * T * np.trace(g, axis1=1, axis2=2)
            return out_
        reads = (() if T is None else ("the computed temperature (its thermal load)",)) + (
            ("the field's time history (its effective displacement, formed from the computed steps by a "
             "time-discrete rule)",) if kind == "viscoelastic" else ())
        out.append(Form("the momentum equation", unk, fam, term, load, reads,
                        coefficients=("mu",) if kind == "near_incompressible" else ("lam", "mu")))
    elif kind in ("stokes", "navier_stokes"):
        nu = D("viscosity")
        Uh = V[:, cols("u")]
        f = force()
        conv = kind == "navier_stokes"

        def term(Vu, Gu, v, g):
            out_ = np.asarray(nu).reshape(-1) * np.einsum("nij,nij->n", Gu, g)
            if conv:
                out_ = out_ - np.einsum("ni,nj,nij->n", Uh, Vu, g)        # (u_h (x) u, grad v), u_h frozen
            return out_
        out.append(Form("the momentum equation", cols("u"), "solenoidal", term,
                        lambda v, g: np.einsum("ni,ni->n", f, v),
                        ("the convecting velocity frozen at the computed field",) if conv else (),
                        coefficients=("viscosity",)))
        out.append(Form("the continuity equation", cols("u"), "scalar",
                        lambda Vu, Gu, q, gq: np.trace(Gu, axis1=1, axis2=2) * q, lambda q, gq: 0.0 * q))
    elif kind == "pressure_momentum":
        nu = np.asarray(D("viscosity")).reshape(-1)
        uc = cols("u")
        Uh, Gh = V[:, uc], G[:, uc, :]
        f = force()
        conv, sym = spec.get("convective"), spec.get("symmetric_gradient")

        def load(v, g):
            if sym:
                visc = 2.0 * nu * np.einsum("nij,nij->n", 0.5 * (Gh + np.transpose(Gh, (0, 2, 1))), g)
            else:
                visc = nu * np.einsum("nij,nij->n", Gh, g)
            out_ = np.einsum("ni,ni->n", f, v) - visc
            if conv:
                out_ = out_ - np.einsum("nj,nij,ni->n", Uh, Gh, v)
            return out_
        out.append(Form("the momentum equation with the pressure", cols("p"), "vector",
                        lambda Vu, Gu, v, g: -Vu[:, 0] * np.trace(g, axis1=1, axis2=2), load,
                        ("the computed velocity (its load)",), coefficients=("viscosity",), derivatives=0))
    else:
        raise ValueError(f"no weak form for the equation kind {kind!r}")
    return out


def _svk(G, lam, mu):
    """(F, S) of St. Venant-Kirchhoff from displacement gradients G (n, d, d) [component, derivative]: F = I + G, the
    Green-Lagrange strain E = (F^T F - I) / 2 = (G + G^T + G^T G) / 2, the second Piola-Kirchhoff stress
    S = lam tr(E) I + 2 mu E (in plane strain E33 = 0, so a 2-D gradient is the whole of E); lam and mu numbers or
    per-point arrays (n,)."""
    import numpy as np
    d = G.shape[1]
    E = 0.5 * (G + np.transpose(G, (0, 2, 1)) + np.einsum("nki,nkj->nij", G, G))
    lam = np.asarray(lam, float).reshape(-1, 1, 1) if np.ndim(lam) else float(lam)
    mu = np.asarray(mu, float).reshape(-1, 1, 1) if np.ndim(mu) else float(mu)
    return np.eye(d)[None] + G, 2.0 * mu * E + lam * np.trace(E, axis1=1, axis2=2)[:, None, None] * np.eye(d)[None]


def _svk_dS(F, dG, lam, mu):
    """The change of St. Venant-Kirchhoff's S for a change dG of the displacement gradient at F (_svk):
    dS = lam tr(dE) I + 2 mu dE, dE = (F^T dG + dG^T F) / 2."""
    import numpy as np
    d = F.shape[1]
    dE = 0.5 * (np.einsum("nki,nkj->nij", F, dG) + np.einsum("nki,nkj->nij", dG, F))
    lam = np.asarray(lam, float).reshape(-1, 1, 1) if np.ndim(lam) else float(lam)
    mu = np.asarray(mu, float).reshape(-1, 1, 1) if np.ndim(mu) else float(mu)
    return 2.0 * mu * dE + lam * np.trace(dE, axis1=1, axis2=2)[:, None, None] * np.eye(d)[None]


def _finite_strain_form(kind: str, spec: dict, qd: dict, unk: list, lam, mu, f) -> "Form":
    """THE FINITE-STRAIN FORMS (decision D6, 7 Nov 2026; config.json "kinematics": "finite_strain"): the momentum
    balance in the reference configuration, a(u; v) = int P : grad v, P = F S (the first Piola-Kirchhoff stress),
    l(v) = int f . v (the declared body force, a dead load per reference volume), with St. Venant-Kirchhoff's S
    (_svk) and the declared lam and mu: the model whose small-strain limit is the declared linear elasticity, and the
    one FEBio's "isotropic elastic" material solves.
      "elasticity" (static): S = S_e(E(u_h)). Its coefficients and load are declared data and its unknown is the
        field itself: EXACT (the exact solution of the declared finite-strain problem satisfies it).
      "viscoelastic": the declared Prony recursion acting on S (Simo & Hughes 1998, sec. 10.3, the stress linear in
        each step; FEBio's viscoelastic material on that elastic part): S_N = g0 S_e(E_N) + g1 sum_n w_n (S_e(E_n) -
        S_e(E_(n-1))), w_n = t1 (exp(-(t_N - t_n) / t1) - exp(-(t_N - t_(n-1)) / t1)) / dt, the same weights the
        small-strain recursion gives the displacement (catalogue_inputs), now on the elastic stress of each computed
        step. It reads the field's time history: NOT EXACT, so the rate alone decides.
    Both are NONLINEAR in the field's gradient: a(u_h; v) is computed as it is, and the norm of the form is that of
    its tangent at u_h, dP = dG S + F dS (dS of _svk_dS; for the recursion the step's weight g0 + g1 w_N on dS)."""
    import numpy as np
    if kind == "viscoelastic":
        unk = list(spec["col"]["u_steps"][-1])                # the unknown is the last step's field
    Gh = qd["G"][:, unk, :]
    F, S = _svk(Gh, lam, mu)
    reads, weight = (), 1.0
    if kind == "viscoelastic":
        steps = spec["col"]["u_steps"]
        w = list(spec["w_steps"])
        g0, g1 = float(spec["g0"]), float(spec["g1"])
        Se = [_svk(qd["G"][:, c, :], lam, mu)[1] for c in steps]
        S = g0 * Se[-1] + g1 * sum(wn * (Se[n + 1] - Se[n]) for n, wn in enumerate(w))
        weight = g0 + g1 * w[-1]
        reads = ("the field's time history (the elastic second Piola-Kirchhoff stresses of its computed steps)",)

    def term(Vu, Gu, v, g, S=S):
        if kind == "elasticity":
            Fu, S = _svk(Gu, lam, mu)
        else:
            Fu = np.eye(Gu.shape[1])[None] + Gu
        return np.einsum("nij,nij->n", np.einsum("nik,nkj->nij", Fu, S), g)

    def tangent(Vu, dG, v, g):
        dP = np.einsum("nik,nkj->nij", dG, S) + weight * np.einsum("nik,nkj->nij", F, _svk_dS(F, dG, lam, mu))
        return np.einsum("nij,nij->n", dP, g)

    return Form("the momentum equation (finite strain, St. Venant-Kirchhoff)", unk, "vector", term,
                lambda v, g: np.einsum("ni,ni->n", f, v), reads, coefficients=("lam", "mu"), tangent=tangent,
                nonlinear=True)


def _form_matrix(term, uc, qd, v, g):
    """The row of the form's matrix for one test function: the coefficients of the unknown's NODAL values (n_nodes,
    c) in a(.; v), by linearity: the integrand's coefficients of the values and gradients at the quadrature points,
    scattered through the reconstruction's own map (qd["map"])."""
    import numpy as np
    w = qd["W"]
    nq, d = qd["P"].shape
    c = len(uc)
    alpha = np.zeros((nq, c))
    beta = np.zeros((nq, c, d))
    for k in range(c):
        e = np.zeros((nq, c))
        e[:, k] = 1.0
        alpha[:, k] = w * term(e, np.zeros((nq, c, d)), v, g)
        for j in range(d):
            E = np.zeros((nq, c, d))
            E[:, k, j] = 1.0
            beta[:, k, j] = w * term(np.zeros((nq, c)), E, v, g)
    nn = qd["n_nodes"]
    row = np.zeros((nn, c))
    for kind_, *m in qd["map"]:
        if kind_ == "cells":
            conn, N, dNx, sl = m                          # (nc, na), (nq_ref, na), (nc, nq_ref, na, d), slice
            a_ = alpha[sl].reshape(conn.shape[0], N.shape[0], c)
            b_ = beta[sl].reshape(conn.shape[0], N.shape[0], c, d)
            contrib = np.einsum("cqk,qa->cak", a_, N) + np.einsum("cqkj,cqaj->cak", b_, dNx)
            np.add.at(row, conn.ravel(), contrib.reshape(-1, c))
        else:                                             # a grid: values at the nodes, gradients by stencils
            Ds = m[0]
            row += alpha
            for j, Dj in enumerate(Ds):
                row += np.asarray(Dj.T @ beta[:, :, j])
    return row


def _backward_error_rows(spec, qd, domain, p: float | None = None) -> list:
    """[(name, eta, ||l||, detail)] of one level: per equation, THE NORMWISE BACKWARD ERROR of the weak form on the
    fixed family (vv_standards.normwise_backward_error, the one definition of the discrete solve check too),
        eta = ||a(u_h; .) - l|| / (||a|| ||u_h|| + ||l||),
    ||.|| over the family the root-mean-square over its test functions (equal weights), ||u_h|| the exact L2 norm of
    the unknown's finite-element function on its declared cells (interface_stats.norm with their mass matrix M,
    normalised by the domain's measure |O|), and ||a|| the norm of the form's matrix A (a(u; v_m) = (A U)_m) between
    the two: sqrt(lambda_max(A (M / |O|)^-1 A^T) / family size), per component of a vector unknown (M acting on each).
    The zero field reads 1."""
    import numpy as np
    from tools.interface_stats import norm
    from tools.vv_standards import normwise_backward_error
    P = qd["P"]
    masks = _region_masks(domain, P)
    Un, Mn = qd["U_nodes"], qd["M_nodes"]
    out = []
    lu = []                                                            # Mn / |O| factorized once, at its first use
    for form in _equation_forms(spec, qd, domain):
        name, uc, fam, term, load = form[:5]
        exact = form.exact
        a, l, rows, labels = [], [], [], []
        for label, v, g in _eval_family(_family(domain, fam, p), P, masks):
            a.append(float(np.sum(qd["W"] * term(qd["V"][:, uc], qd["G"][:, uc, :], v, g))))
            l.append(float(np.sum(qd["W"] * np.broadcast_to(load(v, g), (len(P),)))))
            rows.append(_form_matrix(form.tangent or term, uc, qd, v, g).ravel())
            labels.append(label)
        a, l = np.asarray(a), np.asarray(l)
        M = len(a)
        A = np.asarray(rows)                                           # (M, n_nodes * c), node-major columns
        # ||A|| from the M x M matrix S = sum_c A_c (Mn / |O|)^-1 A_c^T (A_c the columns of component c): its largest
        # eigenvalue is sigma_max(A L^-T)^2 for Mn / |O| = L L^T, without forming the inverse. Mn is symmetric
        # positive definite on the nodes of the cells (a node in no cell carries no part of the field: its row and
        # column of Mn and A are zero); its sparse LU in symmetric mode with the minimum-degree ordering of Mn + Mn^T
        # (on a 33^3 node Q1 lattice 7 s and half the fill of the default column ordering's 26 s)
        if not lu:
            from scipy.sparse.linalg import splu
            on = np.flatnonzero(Mn.diagonal() > 0)
            Mo = (Mn / float(Mn.sum())).tocsr()[on][:, on].tocsc()
            lu.append((on, splu(Mo, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                                options={"SymmetricMode": True})))
        on, fac = lu[0]
        nc = len(uc)
        S = np.zeros((M, M))
        for c in range(nc):
            Ac = A[:, c::nc][:, on]
            S += Ac @ fac.solve(np.ascontiguousarray(Ac.T))
        try:
            lam = float(np.linalg.eigvalsh(0.5 * (S + S.T))[-1]) if M else 0.0
        except (np.linalg.LinAlgError, ValueError):
            lam = float("nan")                                         # a form frozen at an overflowing field
        normA = (math.sqrt(max(lam, 0.0)) / math.sqrt(M) if lam == lam else float("nan")) if M else 0.0
        if not (np.isfinite(a).all() and np.isfinite(l).all()):
            # the norm of the form is the operator's (computed above, whatever the field's integrals did)
            out.append((name, float("inf"), float("inf"), f"{name}: an integral of the field overflowed",
                        float(normA) if math.isfinite(normA) else float("nan"), exact, list(uc), form.derivatives > 0,
                        tuple(form.reads), form))
            continue
        U = Un[:, uc]
        eta = normwise_backward_error(norm(a - l), normA, norm(U, mass=Mn), norm(l))
        m = int(np.argmax(np.abs(a - l)))
        out.append((name, float("nan") if eta is None else float(eta), norm(l),
                    f"{name}: largest for v = {labels[m]}: a(u, v) = {a[m]:.6e}, l(v) = {l[m]:.6e} (over {M} test "
                    f"functions; ||a|| {normA:.3e}, ||u_h|| {norm(U, mass=Mn):.3e}, ||l|| {norm(l):.3e})",
                    float(normA), exact, list(uc), form.derivatives > 0, tuple(form.reads), form))
    return out


def _quad_cells_grad(X, conn, U, key):
    """Quadrature points, weights, values and gradients of a Lagrange field on declared cells `conn` of type `key`
    (tools.interface_stats.cell_type; nodes in VTK order; node coordinates X (n, d), nodal values U (n, m)),
    isoparametric, the degree-5 rules of the reference shape: (P, w, V (nq, m), G (nq, m, d), the map (conn, N, dNx)
    of nodal values to them)."""
    import numpy as np
    from tools.interface_stats import shape
    R, wr = _reference_rule(_SHAPE_OF[key])
    N, dN = shape(key, R)                             # (nq, nn), (nq, nn, d)
    conn = np.asarray(conn, int)
    Xc = X[conn]
    J = np.einsum("qak,cad->cqdk", dN, Xc)            # dx_d / dxi_k
    det = np.linalg.det(J)
    if np.any(np.abs(det).min(axis=1) <= 0):
        raise ValueError("a declared cell is degenerate (its node list is not in VTK order or its nodes coincide)")
    Uc = U[conn]
    P = np.einsum("qa,cad->cqd", N, Xc)
    Jinv = np.linalg.inv(J)                          # dxi_k / dx_d
    dNx = np.einsum("qak,cqkd->cqad", dN, Jinv)
    V = np.einsum("qa,cam->cqm", N, Uc)
    G = np.einsum("cqad,cam->cqmd", dNx, Uc)
    d = X.shape[1]
    return (P.reshape(-1, d), (np.abs(det) * wr[None, :]).reshape(-1), V.reshape(-1, Uc.shape[2]),
            G.reshape(-1, Uc.shape[2], d), (conn, N, dNx))


def _domain_measure(domain) -> float | None:
    if domain[0] == "box":
        return _box_measure(domain[1])
    if domain[0] == "regions":
        return sum(_box_measure(b) for b in domain[1])
    if domain[0] in ("polygon", "polyhedron"):
        return _BO.measure(domain)
    return None


def _inside_domain(domain, P):
    """Inside the declared domain, or on its boundary to its coordinate identity (_domain_ident, the one definition)."""
    import numpy as np
    tol, _ext = _domain_ident(domain)
    if domain[0] in ("polygon", "polyhedron"):             # inside, or on the boundary to the identity
        with np.errstate(divide="ignore", invalid="ignore"):
            om = np.asarray(_omega_numeric(domain)(*np.asarray(P, float).T), float)
        return _BO.inside(domain, P) | (np.nan_to_num(om, nan=0.0) <= tol)
    if domain[0] == "disk":
        (cx, cy), R = domain[1], domain[2]
        return np.hypot(P[:, 0] - cx, P[:, 1] - cy) <= R + tol
    boxes = [domain[1]] if domain[0] == "box" else list(domain[1])
    m = np.zeros(len(P), bool)
    for box in boxes:
        mm = np.ones(len(P), bool)
        for k, (lo, hi) in enumerate(box):
            mm &= (P[:, k] >= lo - tol) & (P[:, k] <= hi + tol)
        m |= mm
    return m


def level_quadrature(X, U, domain, cells=None, own_degree=None) -> dict | str:
    """One level's field on its DECLARED cells (`cells` = (cells in VTK order, degree), or a mesh file's
    [(cell type, connectivity)]), integrated with its gradients by its own elements' shape functions, rate k + 1 for
    cells of degree k. Returns {"P", "W", "V", "G", "kind", "n", "h", "q", "map" (the linear map of nodal values to V
    and G), "U_nodes", "M_nodes" (the mass matrix of the cells, interface_stats.mass_matrix), "n_nodes"} or the
    reason it cannot (a level without declared cells is not judged: nothing is inferred from its nodes)."""
    import numpy as np
    from tools.interface_stats import cell_type, mass_matrix, mesh_size
    X = np.asarray(X, float)
    U = np.asarray(U, float).reshape(len(X), -1)
    d = X.shape[1]
    if not (np.isfinite(X).all() and np.isfinite(U).all()):
        return "the field's dump holds non-finite values"
    decl = _declared(cells, d)
    if decl is None:
        return ("the level declares no cells (cells_level<k>.json beside its dump, or a result file that carries "
                "them): its field is read by its own elements only")
    cl, k = decl
    if not _inside_domain(domain, X).all():
        return "nodes lie outside the domain its problem file states"
    try:
        groups: dict = {}
        for c in cl:
            groups.setdefault(cell_type(d, len(c), k), []).append(c)
        parts = [_quad_cells_grad(X, np.asarray(cs, int), U, key) for key, cs in groups.items()]
        h = mesh_size(X, cl, k)
        wn = mass_matrix(X, cl, k)
    except ValueError as exc:
        return f"its declared cells cannot be read: {exc}"
    P = np.concatenate([p_[0] for p_ in parts])
    offs = np.cumsum([0] + [len(p_[0]) for p_ in parts])
    maps = [("cells", p_[4][0], p_[4][1], p_[4][2], slice(int(offs[i]), int(offs[i + 1])))
            for i, p_ in enumerate(parts)]
    # A BROKEN SPACE: the declared cells share no node (each cell its own nodes: a discontinuous field, e.g. SIPG)
    uses = np.bincount(np.concatenate([np.asarray(c, int) for c in cl]), minlength=len(X))
    qd = {"P": P, "W": np.concatenate([p_[1] for p_ in parts]), "V": np.concatenate([p_[2] for p_ in parts]),
          "G": np.concatenate([p_[3] for p_ in parts]), "kind": f"its own cells of degree {k}", "n": len(X), "h": h,
          "q": float(k + 1), "map": maps, "U_nodes": U, "M_nodes": wn, "n_nodes": len(X),
          "broken": bool(len(cl) > 1 and uses.max() <= 1)}
    return _covered(qd, domain)


def _covered(qd, domain):
    """The cells must cover the domain (a box, a union of boxes, a polygon or a polyhedron: their measure to
    2 d times the coordinate identity, and a polygon's arcs to the area between each arc and its chord; a disk: the inscribed polygon of the
    mesh, at most the disk's area)."""
    import numpy as np
    M = _domain_measure(domain)
    d = qd["P"].shape[1]
    tot = float(qd["W"].sum())
    if M is not None and abs(tot - M) > _MEASURE_TOL(d, domain) * M + _BO.arc_slack(domain):
        return f"the cells do not cover the domain: they measure {tot:.6g} of its {M:.6g}"
    if domain[0] == "disk" and tot > math.pi * domain[2] ** 2 * (1.0 + _MEASURE_TOL(d, domain)):
        return f"the cells measure {tot:.6g}, more than the disk's {math.pi * domain[2] ** 2:.6g}"
    return qd


def _level_spec(spec: dict, lvl) -> dict:
    """The spec of one level: the shared data with the level's own (spec["per_level"][lvl]: its time step)."""
    own = (spec.get("per_level") or {}).get(lvl)
    return {**spec, **own} if own else spec



def _bound_of(levels: dict, order: list, uc: list) -> tuple:
    """(delta, why): the relative level change of the form's unknown between the two finest levels, ||u_L - u_(L-1)||
    / S(u_L, u_(L-1)) at the (k+2)-point Gauss points of the finest cells, each level read by its own cells
    (core.declared_cells.on_finest_gauss_points, interface_stats.level_change; the convergence check's level change):
    the estimate of ||u - u_h|| / ||u_h|| the bound of core.consistency.weak_form takes. A level change estimates the
    discretisation error only where the levels converge, so the bound needs what the convergence check needs first:
    the unknown's change falls at every refinement (measured: a field whose homogeneous part grows 1, 3, 9 over the
    levels has a level change of order one, which would pass any backward error), and the convergence check of the
    same unknown passes, which the catalogue requires before it offers the bound (core.catalogue_inputs.
    weak_form_check, B1). (None, why) where it cannot be read or the changes do not fall."""
    import numpy as np
    from core.declared_cells import on_finest_gauss_points
    from tools.interface_stats import level_change, norm
    try:
        every = []
        for lvl in order:
            X, U, cells = levels[lvl]
            X = np.asarray(X, float)
            decl = _declared(cells, X.shape[1])
            if decl is None:
                return None, f"level {lvl} declares no cells"
            every.append((X, decl[0], decl[1], np.asarray(U, float).reshape(len(X), -1)[:, uc]))
        P, W, per, keep = on_finest_gauss_points(every, _digits_of_identity())
        if not keep.any():
            return None, "no finest cell lies inside every coarser level's cells"
        Wk = W[keep]
        d = [norm(b[keep] - a[keep], Wk) for a, b in zip(per, per[1:])]
        if not all(d[i + 1] < d[i] for i in range(len(d) - 1)):
            return None, ("the unknown's change does not fall at every refinement, so its level change estimates no "
                          "discretisation error")
        fn = norm(per[-1][keep], Wk)
        lc = level_change(per[-1][keep], per[-2][keep], Wk, field_norm=fn)
        return (None, "the level change is undefined (the unknown is zero in floating point)") if lc is None else \
            (float(lc), "")
    except (ValueError, np.linalg.LinAlgError) as exc:
        return None, f"the level change could not be read ({type(exc).__name__}: {str(exc)[:120]})"


def check_equation(levels: dict, spec: dict, domain: tuple, q_max: float | None = None, digits=None) -> list:
    """check_equation_ with the coordinate identity of files printed with `digits` (_digits_of)."""
    with _digits_of(digits):
        return check_equation_(levels, spec, domain, q_max)


def check_equation_(levels: dict, spec: dict, domain: tuple, q_max: float | None = None) -> list:
    """The weak-form residual of one field's declared equation(s) per level: `levels` {level: (X, U, cells)} with U
    the columns spec["col"] names (the field, and what its equation also needs: the temperature, the previous time
    step, the effective viscoelastic displacement, the velocity of a pressure); `spec` the equation
    (_equation_forms); `domain` ("box", box) | ("disk", centre, R) | ("regions", boxes) | ("polygon", loops) |
    ("polyhedron", vertices, faces) (boundary_omega) | ("mesh",): the boundary of the coarsest level's own cells, the
    finer levels' nodes on or inside it. `q_max`: the formal order of the declared discretisation, which caps the rate
    and fixes the family's power (_power). Returns one ConsistencyResult per equation of the field."""
    import numpy as np
    # ONE POINT SET GIVEN FOR SEVERAL LEVELS IS NO REFINEMENT STUDY, whatever else its points are
    from tools.interface_stats import coord_key
    _ext = max(float(np.ptp(np.asarray(X, float), axis=0).max() or 0.0) for (X, _U, _c) in levels.values()) or 1.0
    keys = {lvl: np.sort(coord_key(X, None, _ext), axis=0) for lvl, (X, _U, _c) in levels.items()}
    lv = sorted(keys)
    for a, b in zip(lv, lv[1:]):
        if keys[a].shape == keys[b].shape and np.array_equal(keys[a], keys[b]):
            return [ConsistencyResult(verdict="NOT_APPLICABLE", explanation=(
                f"{spec.get('kind', 'the equation')}: levels {a} and {b} carry the same points: the point set does "
                f"not change with the level, so no refinement study of the identity can be made from it. Give each "
                f"level's own mesh nodes (or the solver's own output) rather than a fixed set of evaluation points"))]
    from_mesh = domain[0] == "mesh"
    if from_mesh:                              # no declared geometry: the boundary of the coarsest level's own cells
        meshed = [lvl for lvl, (_X, _U, c) in levels.items() if c]
        if not meshed:
            return [ConsistencyResult(verdict="NOT_APPLICABLE", explanation=(
                f"{spec.get('kind', 'the equation')}: it states no domain and no level gives its cells"))]
        X0, _U0, c0 = levels[min(meshed, key=lambda lvl: len(levels[lvl][0]))]
        decl0 = _declared(c0, np.asarray(X0).shape[1])
        _MESHIO = {(2, 3): "triangle", (2, 6): "triangle6", (2, 4): "quad", (2, 9): "quad9", (3, 4): "tetra",
                   (3, 10): "tetra10", (3, 8): "hexahedron", (3, 27): "hexahedron27"}
        blocks: dict = {}
        for c in (decl0[0] if decl0 else []):
            blocks.setdefault(_MESHIO.get((np.asarray(X0).shape[1], len(c))), []).append(c)
        domain, why = _BO.boundary_of_cells(X0, [(t, np.asarray(cs, int)) for t, cs in blocks.items() if t])
        if domain is None:
            return [ConsistencyResult(verdict="NOT_APPLICABLE", explanation=(
                f"{spec.get('kind', 'the equation')}: it states no domain, and the boundary of its coarsest level's "
                f"cells cannot be read: {why}"))]
    # THE DECLARED PROBLEM'S DIMENSION (math review of 7 Nov 2026, 3d): the equation is stated on the declared domain;
    # a field on cells of another dimension (a one-layer 3-D slab of a 2-D problem) is refused with the reason
    ddim = {"box": lambda: len(domain[1]), "regions": lambda: len(domain[1][0]), "disk": lambda: 2,
            "polygon": lambda: 2, "polyhedron": lambda: 3}.get(domain[0], lambda: None)()
    mdims = sorted({np.asarray(X).shape[1] for (X, _U, _c) in levels.values()})
    if ddim is not None and any(m_ != ddim for m_ in mdims):
        return [ConsistencyResult(verdict="NOT_APPLICABLE", explanation=(
            f"{spec.get('kind', 'the equation')}: its cells are {'/'.join(map(str, mdims))}-D and its declared domain "
            f"is {ddim}-D: the equation is stated on the declared domain, and a field on cells of another dimension "
            f"is not read here (a one-layer slab of a 2-D problem is a 2-D problem for its mesh size only)"))]
    # THE RATE IS JUDGED AGAINST THE FORMAL ORDER THE FIELD DECLARES (q_max), and the family is fixed from it before
    # any level is read (_power): never a rate from its levels. Undeclared, on any domain, the check cannot be made
    if q_max is None:
        return [ConsistencyResult(verdict="NOT_APPLICABLE", explanation=(
            f"{spec.get('kind', 'the equation')}: its formal order is not declared (config.json \"element\", or a "
            f"Lagrange degree; for a transient field \"time_scheme\" with \"dt_over_h\"): the rate this check "
            f"judges, and its test functions, are defined from it"))]
    p = float(q_max)
    quads = {lvl: level_quadrature(X, U, domain, cells) for lvl, (X, U, cells) in levels.items()}
    if from_mesh:       # A CURVED BOUNDARY IS STATED WITH ARCS: a finer level's nodes on a curve leave the polygon
        quads = {lvl: ("its nodes lie outside the boundary of its coarsest level's cells: a curved boundary is stated "
                       "in config.json \"boundary\" with arcs") if isinstance(q, str) and q.startswith("nodes lie")
                 else q for lvl, q in quads.items()}
    # THE LEVELS COARSE TO FINE BY THEIR MESH SIZE; a point set that does not change with the level, or a level that
    # does not refine the one before, is no refinement study (_order_and_refinement)
    order, why = _order_and_refinement(quads)
    reordered = [lvl for lvl in sorted(quads) if lvl in order] != order
    if why:
        res = ConsistencyResult(verdict="NOT_APPLICABLE", explanation=f"{spec.get('kind', 'the equation')}: {why}")
        return [res]
    per_eq: dict = {}
    unknown: dict = {}                                      # equation -> (its unknown's columns, bound established)
    why_of: dict = {}                                       # equation -> why the bound is not established for it
    for lvl, qd in quads.items():
        if not isinstance(qd, dict):
            continue
        try:
            # EACH LEVEL WITH ITS OWN DATA (spec["per_level"]: its own time step dt = (t_end - t0) / N_k), not the
            # last level's written into one shared spec (measured until 7 Nov 2026: the coarser levels of FC1 were
            # judged with the finest level's dt)
            rows = _backward_error_rows(_level_spec(spec, lvl), qd, domain, p)
        except Exception as exc:                              # noqa: BLE001
            quads[lvl] = f"its weak form could not be integrated ({type(exc).__name__}: {str(exc)[:160]})"
            continue
        for name, eta, ln, detail, norm_a, exact, uc, gradient, reads, form in rows:
            # THE ORDER OF THE RESIDUAL (_expected_rate): the field's L2 order on its own cells, k + 1, capped by the
            # declared order; one less where the form takes the broken gradient of a field of a broken space (its
            # jump term, O(h^k) for SIPG)
            q = min(qd["q"] - (1.0 if (qd.get("broken") and gradient) else 0.0), p)
            per_eq.setdefault(name, {})[lvl] = LevelResult(lvl, qd["n"], eta, detail, bound=ln, h=qd["h"], q=q,
                                                          kind=qd["kind"], norm_a=norm_a, exact=exact)
            # WHERE THE BOUND IS ESTABLISHED (Form.bound_established): an exact form, smooth coefficients, and the
            # field's values only or a conforming space; at every level
            ok, why_not = form.bound_established(_level_spec(spec, lvl), bool(qd.get("broken")),
                                                 degree=float(qd["q"]) - 1.0 if qd.get("q") == qd.get("q") else None)
            unknown[name] = (uc, ok and unknown.get(name, (uc, True))[1])
            if not ok:
                why_of.setdefault(name, why_not)
    out = []
    names = list(per_eq) or ["the equation"]
    for name in names:
        res = ConsistencyResult()
        got = per_eq.get(name, {})
        order = sorted(got, key=lambda lvl: (-got[lvl].h, lvl))
        res.levels = [got[lvl] for lvl in order]
        for lvl in sorted(quads):
            if not isinstance(quads[lvl], dict):
                res.levels.append(LevelResult(lvl, 0, float("nan"), str(quads[lvl])))
        res.explanation = name
        res.formal_order = p
        uc, established = unknown.get(name, (None, False))
        if len(order) >= 2 and uc is not None and established:
            res.bound, res.bound_why = _bound_of(levels, order, uc)
        elif uc is not None and why_of.get(name):
            res.bound_why = why_of[name]
        else:
            res.bound_why = "fewer than two levels were judged, so no level change is read"
        out.append(_decide(res))
        out[-1].explanation = f"{name}: " + out[-1].explanation
        if reordered and out[-1].verdict != "NOT_APPLICABLE":
            out[-1].explanation += (" The levels were judged coarse to fine by their mesh size, not in the order they "
                                    "were given.")
    return out


def residual_near_boundary(levels: dict, spec: dict, domain: tuple, equation: str, digits=None) -> list | None:
    """WHERE A FIELD'S RESIDUAL LIES, said beside a failed equation check: [(level, b, c)] for each level of `levels`
    ({level: (X, U, cells)}, as check_equation takes them), b the share of sum_K int_K |r|^2 that the cells touching
    the boundary hold and c those cells' share of all cells. r is the residual of the equation named `equation`
    (_equation_forms) at each point, defined where the form's integrand is r times the test function, a(u_h; v) - l(v)
    = int r . v: a form and a load that read no derivative of the test function (the continuity equation: r = div
    u_h). A cell touches the boundary where one of its nodes lies on a face that no other cell has (nodes at one point
    are one node, at the coordinate identity of `digits`): no geometry is read, so the rule is the same on every
    domain. None where the form reads a derivative of the test function (its residual by cell needs the divergence of
    its flux and the flux's jumps across faces, which nodal values do not give), where the residual is zero at every
    point, or where a level's cells cannot be read."""
    import numpy as np
    from core.declared_cells import _facet_tables
    from tools.interface_stats import cell_type, coord_key
    out = []
    for lvl in sorted(levels):
        X, U, cells = levels[lvl]
        X = np.asarray(X, float)
        U = np.asarray(U, float).reshape(len(X), -1)
        d = X.shape[1]
        decl = _declared(cells, d)
        if decl is None:
            return None
        cl, k = decl
        groups: dict = {}
        for c in cl:
            groups.setdefault(cell_type(d, len(c), k), []).append(c)
        try:
            parts = [(key, np.asarray(cs, int), _quad_cells_grad(X, np.asarray(cs, int), U, key))
                     for key, cs in groups.items()]
            qd = {"P": np.concatenate([q[0] for _k, _c, q in parts]), "W": np.concatenate([q[1] for _k, _c, q in parts]),
                  "V": np.concatenate([q[2] for _k, _c, q in parts]), "G": np.concatenate([q[3] for _k, _c, q in parts])}
            form = next((f for f in _equation_forms(_level_spec(spec, lvl), qd, domain) if f.name == equation), None)
        except Exception:                                   # noqa: BLE001
            return None
        if form is None:
            return None
        n = len(qd["P"])
        uc = form.unknown
        Vu, Gu = qd["V"][:, uc], qd["G"][:, uc, :]
        if form.family == "scalar":
            vs, gs = (n,), (n, d)
        elif form.family in ("vector", "solenoidal"):
            vs, gs = (n, d), (n, d, d)
        else:
            return None
        # THE INTEGRAND READS NO DERIVATIVE OF THE TEST FUNCTION: each of the test gradient's entries alone, the test
        # function zero, gives zero in the form and in its load (both are linear in the test function)
        for e in np.ndindex(*gs[1:]):
            g = np.zeros(gs)
            g[(slice(None),) + e] = 1.0
            if np.any(np.asarray(form.term(Vu, Gu, np.zeros(vs), g)) != 0.0) or np.any(
                    np.asarray(form.load(np.zeros(vs), g)) != 0.0):
                return None
        r2 = np.zeros(n)
        for i in range(1 if len(vs) == 1 else d):
            v = np.ones(n) if len(vs) == 1 else np.zeros(vs)
            if len(vs) > 1:
                v[:, i] = 1.0
            r = (np.broadcast_to(np.asarray(form.term(Vu, Gu, v, np.zeros(gs)), float), (n,))
                 - np.broadcast_to(np.asarray(form.load(v, np.zeros(gs)), float), (n,)))
            r2 = r2 + r * r
        # per cell: each group's points are its cells' points in turn (_quad_cells_grad)
        canon = np.unique(coord_key(X, digits), axis=0, return_inverse=True)[1].reshape(-1)
        faces, cell_res, cell_nodes, at = [], [], [], 0
        for key, conn, q in parts:
            nc = len(conn)
            nq = len(q[0]) // nc
            cell_res.append((qd["W"][at:at + nc * nq] * r2[at:at + nc * nq]).reshape(nc, nq).sum(axis=1))
            at += nc * nq
            ids = canon[conn]
            cell_nodes.append(ids)
            for _fk, loc in _facet_tables(key):
                faces.append(np.sort(ids[:, loc], axis=1))
        cell_res = np.concatenate(cell_res)
        total = float(cell_res.sum())
        if not (total > 0.0 and np.isfinite(total)):
            return None
        on = np.zeros(int(canon.max()) + 1, bool)
        for width in sorted({f.shape[1] for f in faces}):   # a face that one cell alone has lies on the boundary
            u, cnt = np.unique(np.concatenate([f for f in faces if f.shape[1] == width]), axis=0, return_counts=True)
            on[u[cnt == 1].reshape(-1)] = True
        touch = np.concatenate([on[ids].any(axis=1) for ids in cell_nodes])
        out.append((lvl, float(cell_res[touch].sum()) / total, float(touch.mean())))
    return out
