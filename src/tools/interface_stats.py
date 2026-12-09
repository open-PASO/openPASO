"""ONE NORMALISATION FOR EVERY RELATIVE QUANTITY: the one module openPASO's checks, the grader and the builder use
(NORM_v1, 4 Nov 2026, as fixed after the numerical-analyst review of 7 Nov 2026). The grader and the builder hold
this file VERBATIM, hash-checked against openPASO's src/tools/interface_stats.py; nothing here names a tolerance of
a check (tau_p, tau_e and every decision live with the checks that use them).

THE NORM (`norm`). |a_i| is the Euclidean length of row i: a vector field counts by its length per point, one
physical field is one quantity (a displacement is one field, a temperature another; `field_groups` tells them from
their declared column names). What the norm integrates comes from what the point set DECLARES, never from its
coordinates:
  * a field given on declared cells (its nodes' values): the EXACT L2 norm of its finite-element function,
    ||a||^2 = sum over components a^T M a / |domain|, M the consistent mass matrix of the cells (`mass_matrix`),
    |domain| the sum of M's entries (so the norm reads as a root mean square); differences are normed alike. M is
    assembled with the (k+2)-point Gauss rule of each cell's isoparametric map (`gauss_rule`): tensor Gauss-Legendre
    on lines, quadrilaterals and hexahedra, exact to degree 2k + 3 in each variable; the conical (collapsed) product
    on triangles, exact to total degree 2k + 2, and on tetrahedra, exact to total degree 2k + 1 (math review of
    7 Nov 2026, M1). On a cell with an affine or multilinear map the integrand phi_a phi_b |J| is a polynomial of
    degree at most 2k + 2 in each variable (of total degree 2k on an affine simplex), which the rule of its cell type
    integrates exactly. Curved (isoparametric) cells: exact on curved 2-D cells of degree at most 2 (a quadratic
    triangle's integrand has total degree 2k + 2, a biquadratic quadrilateral's degree at most 2k + 3 in each
    variable); on curved 3-D cells and curved interface cells (edges, faces) the relative error is O(h^4) (measured:
    a quadratic edge on a circular arc and a curved triquadratic hexahedron, order 4.00; math review M2): a relative
    perturbation that tends to zero, which moves an observed order only by O(h^4) / ln r. A cell is the list of its
    nodes in VTK order (`REFERENCE_NODES`);
    its type follows from its node count, its degree and its dimension m (a dump's cells m = d, an interface's
    m = d - 1, measured in their own dimension: |J| = sqrt(det(J^T J))). Degree 0 (P0, one value per cell): a cell
    is the vertex list of its linear cell, the field's rows are its cells, and M = diag(cell measures). The nodes'
    row sums of M (`nodal_weights`, the integrals of their shape functions) are not a norm: on quadratic simplices
    they vanish (triangles) or are negative (tetrahedra) at the vertices. Without declared cells there is no mass
    matrix (a ValueError names what is missing);
  * points with declared quadrature weights w_i (the Gauss points of prescribed cells, their weights stated):
    ||a||^2 = sum_i w_i |a_i|^2 / sum_i w_i;
  * no weights: every point weighs the same (the points of a fixed family, one per test function).

THE RELATIVE QUANTITIES (the rule):
  * against a nonzero reference r (sealed solution, prescribed data, a load):   ||a - r|| / ||r||;
  * between two computed peers (the two sides at an interface, two mesh levels, a coupled and a monolithic
    answer):                                                                     ||a -+ b|| / S(a, b),
    S(a, b) = sqrt((||a||^2 + ||b||^2) / 2)  (`pooled`; for more peers, the root mean square of their norms);
  * against a reference that is zero (at the zero floor below): ||a - r|| / ||a||_own, the norm of the computed
    counterpart over its own domain, which the caller names (`relative_to_reference(..., own_norm=)`).

THE RELATIVE ZERO FLOOR. A denominator is zero when it is at most REL_FLOOR times the norm of the field over its own
domain (`field_norm`, which every caller passes; for a flux, the norm of its flux density over the side's domain).
There is no absolute floor. A quantity whose denominator is zero is UNDEFINED: the functions return None, and every
caller reports it as NOT_CHECKABLE with the reason `why_undefined` gives (the grader: that reason). Undefined is
never read as agreement (0) or as disagreement.

PAIRING. Points of two files are the same point when their coordinates differ by at most coord_rel(digits) times
the larger of the extent of the domain and the largest |coordinate| (`coord_tol`, `pair_by_coordinates`): printed
with d digits, a coordinate x carries up to 10^(1 - d) |x|, so a domain far from the origin is compared at its
coordinates' own scale. `digits` the significant digits the run declares its numbers are printed with (config.json
"print_digits"), else those its files print: the one source of every coordinate identity.

Pure functions; numpy and scipy only.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

# THE RELATIVE ZERO FLOOR: a denominator at most REL_FLOOR x the field's own domain norm is zero. A STATED CONVENTION
# (about 90 unit roundoffs, u = 2^-53 = 1.1e-16 per operation): it leaves two orders for the accumulation of a sum,
# and it is no property of any result.
REL_FLOOR = 1e-14


def coord_rel(digits) -> float:
    """THE COORDINATE IDENTITY relative to its scale (coord_tol): two copies of one coordinate printed with `digits`
    significant digits differ by at most 10^(1 - digits) of its magnitude (twice half a unit in the last digit);
    never below the floating-point zero REL_FLOOR (coordinates computed by two codes agree only to round-off). digits
    None: REL_FLOOR."""
    p = 10.0 ** (1 - int(digits)) if digits else 0.0
    return max(p, REL_FLOOR)


def coord_tol(digits, extent, X=None) -> float:
    """THE COORDINATE IDENTITY AS A DISTANCE: coord_rel(digits) x max(extent, max |coordinate of X|). Two printings of
    a coordinate x with `digits` significant digits differ by up to 10^(1 - digits) |x|, of |x| and not of the extent
    (and two codes' computations of x agree to round-off of |x|), so a domain far from the origin needs the larger
    scale: a box at x = 1000 of extent 1, printed with 12 digits, carries printing errors up to 5e-9 in x, beyond
    1e-11 x its extent and within 1e-11 x 1000. The extent is the scale where the coordinates are smaller than it
    (near the origin, where a coordinate may be zero). X: the points whose coordinates are compared (the reference
    set)."""
    mag = float(np.max(np.abs(np.asarray(X, float)))) if X is not None and np.size(X) else 0.0
    return coord_rel(digits) * max(float(extent), mag if math.isfinite(mag) else 0.0)


def coord_key(X, digits=None, extent=None):
    """Coordinates as integer keys at the coordinate identity coord_tol(digits, extent, X) (`extent` default: the
    points' own largest spread): two copies of one coordinate get the same key, for grouping, uniqueness and
    identity. The grid is that of X's own identity, so keys of two point sets compare only where their extent and
    largest |coordinate| agree (one point set at two levels, as pde_consistency compares them)."""
    import numpy as np
    X = np.asarray(X, float)
    ext = float(extent) if extent else (float(np.ptp(X.reshape(len(X), -1), axis=0).max()) if X.size else 0.0) or 1.0
    return np.round(X / coord_tol(digits, ext, X))


# The one outcome of an undefined quantity (openPASO's checks: core.consistency.NOT_CHECKABLE).
NOT_CHECKABLE = "NOT_CHECKABLE"


# ── the discrete L2 norm ────────────────────────────────────────────────────────────────────────────────────────

def _rows(v) -> np.ndarray:
    a = np.asarray(v, float)
    return a.reshape(len(a), -1)


def _w(w, n: int) -> np.ndarray:
    if w is None:
        return np.ones(n)
    W = np.asarray(w, float).reshape(-1)
    if W.shape[0] != n:
        raise ValueError(f"{W.shape[0]} weights for {n} points")
    if not np.all(np.isfinite(W)) or np.any(W < 0) or not np.sum(W) > 0:
        raise ValueError("the weights must be finite, non-negative and not all zero")
    return W


def norm(a, w=None, mass=None) -> float:
    """THE NORM of the rows `a` (a row of several numbers is one vector, by its length): with `mass` (mass_matrix of
    the declared cells the field lives on) the exact L2 norm of its finite-element function, sqrt(sum over components
    a^T M a / |domain|); with the declared quadrature weights `w` of a point set, sqrt(sum w_i |a_i|^2 / sum w_i);
    with neither, every point weighs the same."""
    A = _rows(a)
    if A.shape[0] == 0:
        raise ValueError("no points")
    if mass is not None:
        if w is not None:
            raise ValueError("a norm takes the mass matrix of the declared cells or the weights of a point set, "
                             "not both")
        if mass.shape[0] != A.shape[0] or mass.shape[1] != A.shape[0]:
            raise ValueError(f"a mass matrix of {mass.shape[0]} rows for {A.shape[0]} values")
        total = float(mass.sum())
        if not (math.isfinite(total) and total > 0.0):
            raise ValueError("the mass matrix measures no domain")
        if not np.all(np.isfinite(A)):
            return float("nan")
        return float(np.sqrt(max(float(np.sum(A * (mass @ A))), 0.0) / total))
    W = _w(w, A.shape[0])
    return float(np.sqrt(np.sum(W * np.sum(A * A, axis=1)) / np.sum(W)))


def pooled(*series, w=None, mass=None) -> float:
    """S = sqrt(mean of ||s||^2) over the series compared, on the same points with the same weights (or the same
    mass matrix); for two peers S(a, b) = sqrt((||a||^2 + ||b||^2) / 2)."""
    if not series:
        raise ValueError("no series")
    R = [_rows(s) for s in series]
    if any(r.shape != R[0].shape for r in R):
        raise ValueError(f"the series give {[r.shape for r in R]} values")
    return float(math.sqrt(sum(norm(r, w, mass) ** 2 for r in R) / len(R)))


def field_groups(names: Sequence[str]) -> dict[str, list[str]]:
    """{field: [its column names]} from DECLARED column names: components <base>x, <base>y[, <base>z] are one vector
    field <base> when at least two of them are present (ux, uy -> u); any other name is a scalar field of its own
    (T). Coordinates x, y, z are not fields. The column count never decides: (T, ux, uy) is a temperature and a
    displacement, (ux, uy, uz) one displacement."""
    names = [str(n) for n in names]
    out: dict[str, list[str]] = {}
    for n in names:
        if n in ("x", "y", "z"):
            continue
        base, ax = (n[:-1], n[-1]) if len(n) > 1 and n[-1] in "xyz" else (n, "")
        if ax and base and sum((base + a) in names for a in "xyz") >= 2:
            out.setdefault(base, []).append(n)
        else:
            out.setdefault(n, []).append(n)
    return out


# ── the zero floor and the one treatment of "undefined" ─────────────────────────────────────────────────────────

def is_zero(den: Optional[float], field_norm: Optional[float]) -> bool:
    """True when the denominator is zero: not finite, not positive, or at most REL_FLOOR x the field's own domain
    norm. `field_norm` None is accepted only where no domain norm exists; then only an exactly zero (or non-finite)
    denominator is zero, and the caller says so."""
    if den is None or not math.isfinite(float(den)) or float(den) <= 0.0:
        return True
    if field_norm is None:
        return False
    fn = float(field_norm)
    return (not math.isfinite(fn)) or float(den) <= REL_FLOOR * fn


def why_undefined(what: str, den: Optional[float], field_norm: Optional[float]) -> str:
    """The reason a NOT_CHECKABLE outcome states for an undefined relative quantity `what`."""
    if den is None or not math.isfinite(float(den)):
        return f"{what} is undefined: its denominator is not a finite number"
    if field_norm is None or float(den) <= 0.0:
        return f"{what} is undefined: its denominator is exactly zero"
    return (f"{what} is undefined: its denominator {float(den):.3e} is at most {REL_FLOOR:g} times the field's own "
            f"domain norm {float(field_norm):.3e} (zero in floating point)")


# ── the relative quantities ─────────────────────────────────────────────────────────────────────────────────────

def relative_to_reference(a, ref, w=None, *, field_norm: Optional[float],
                          own_norm: Optional[float] = None, mass=None) -> Optional[float]:
    """||a - ref|| / ||ref||: a computed quantity against its exact or prescribed reference. Where ||ref|| is zero
    (the floor), ||a - ref|| / own_norm, the norm of the computed counterpart over its own domain, when the caller
    gives it; else None (undefined). `w` or `mass` as for `norm`."""
    den = norm(ref, w, mass)
    if is_zero(den, field_norm):
        if own_norm is None or is_zero(own_norm, field_norm):
            return None
        den = float(own_norm)
    return norm(_rows(a) - _rows(ref), w, mass) / den


def reference_is_zero(ref, w=None, *, field_norm: Optional[float], mass=None) -> bool:
    """Whether relative_to_reference falls back to the computed counterpart's own norm."""
    return is_zero(norm(ref, w, mass), field_norm)


def peer_relative(a, b, w=None, sign: float = -1.0, *, field_norm: Optional[float], mass=None) -> Optional[float]:
    """||a + sign b|| / S(a, b): two computed peers (sign -1 compares values, +1 adds fluxes taken through opposite
    normals); None when S is zero. `w` or `mass` as for `norm`."""
    den = pooled(a, b, w=w, mass=mass)
    if is_zero(den, field_norm):
        return None
    return norm(_rows(a) + sign * _rows(b), w, mass) / den


def field_mismatch(u_a, u_b, w=None, *, field_norm: Optional[float], mass=None) -> Optional[float]:
    """m_u = ||u_A - u_B|| / S(u_A, u_B)."""
    return peer_relative(u_a, u_b, w, -1.0, field_norm=field_norm, mass=mass)


def flux_mismatch(c_a, c_b, w=None, *, field_norm: Optional[float], mass=None) -> Optional[float]:
    """m_q = ||c_A + c_B|| / S(c_A, c_B), each flux through its own side's outward normal; `field_norm` the norm of
    the flux density over the side's domain. Its limit: where the interface flux is small or zero over the interface,
    both fluxes are of the size of their own discretisation errors and m_q stays of order one under refinement, so a
    correct result does not show a small or falling m_q (math review of 7 Nov 2026, 2a)."""
    return peer_relative(c_a, c_b, w, +1.0, field_norm=field_norm, mass=mass)


def level_change(fine, coarse, w=None, *, field_norm: Optional[float], mass=None) -> Optional[float]:
    """||u_fine - u_coarse|| / S(u_fine, u_coarse) at the same points (the coarser level read at the finer one's,
    with its own element interpolation): THE LEVEL CHANGE of a quantity between two mesh levels, one definition for
    the convergence differences, the interface floor and the audit's MAX_REL_CHANGE."""
    return peer_relative(fine, coarse, w, -1.0, field_norm=field_norm, mass=mass)


# ── declared cells: the reference cells in VTK order, their shape functions, the (k+2)-point Gauss rule ─────

# THE REFERENCE NODES of each cell type, in VTK's node order (the parametric coordinates of vtkCell), keyed by
# (cell dimension m, node count): the declared order of every cell's node list.
REFERENCE_NODES = {
    (0, 1): ((),),                                                                            # VTK_VERTEX
    (1, 2): ((0.0,), (1.0,)),                                                                 # VTK_LINE
    (1, 3): ((0.0,), (1.0,), (0.5,)),                                                         # VTK_QUADRATIC_EDGE
    (2, 3): ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),                                             # VTK_TRIANGLE
    (2, 6): ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),         # VTK_QUADRATIC_TRIANGLE
    (2, 4): ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),                                 # VTK_QUAD
    (2, 9): ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5),
             (0.5, 0.5)),                                                                     # VTK_BIQUADRATIC_QUAD
    (3, 4): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),             # VTK_TETRA
    (3, 10): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
              (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)),            # VTK_QUADRATIC_TETRA
    (3, 8): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
             (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),                                               # VTK_HEXAHEDRON
    (3, 27): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
              (1.0, 1.0, 1.0), (0.0, 1.0, 1.0), (0.5, 0.0, 0.0), (1.0, 0.5, 0.0), (0.5, 1.0, 0.0), (0.0, 0.5, 0.0),
              (0.5, 0.0, 1.0), (1.0, 0.5, 1.0), (0.5, 1.0, 1.0), (0.0, 0.5, 1.0), (0.0, 0.0, 0.5), (1.0, 0.0, 0.5),
              (1.0, 1.0, 0.5), (0.0, 1.0, 0.5), (0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 1.0, 0.5),
              (0.5, 0.5, 0.0), (0.5, 0.5, 1.0), (0.5, 0.5, 0.5)),                             # VTK_TRIQUADRATIC_HEXAHEDRON
}
# the Lagrange degree of each type, and which are simplices (the rest are tensor-product cells)
_DEGREE = {(0, 1): None, (1, 2): 1, (1, 3): 2, (2, 3): 1, (2, 6): 2, (2, 4): 1, (2, 9): 2, (3, 4): 1, (3, 10): 2,
           (3, 8): 1, (3, 27): 2}
_SIMPLEX = {(2, 3), (2, 6), (3, 4), (3, 10)}


def cell_type(m: int, n: int, degree) -> tuple:
    """The cell type (m, n) of a declared cell of `n` nodes, dimension `m` and Lagrange `degree` (VTK node order;
    REFERENCE_NODES). Degree 0 (P0): the cell is the vertex list of its linear cell (its geometry), its field one
    value per cell. ValueError naming what does not fit."""
    key = (int(m), int(n))
    if key not in REFERENCE_NODES:
        raise ValueError(f"no cell of {n} nodes in dimension {m} (VTK order; the cells served: "
                         f"{', '.join(f'{a}-D {b} nodes' for a, b in sorted(REFERENCE_NODES))})")
    k = _DEGREE[key]
    if degree is not None and not isinstance(degree, bool) and int(degree) == 0:
        if k not in (None, 1):
            raise ValueError(f"a degree-0 cell lists the vertices of its linear cell; {n} nodes in dimension {m} "
                             f"are a cell of degree {k}")
        return key
    if k is not None and (degree is None or int(degree) != k):
        raise ValueError(f"a cell of {n} nodes in dimension {m} is of degree {k}, not the declared degree {degree}")
    return key


def _lagrange_1d(t: np.ndarray, k: int):
    """Values and derivatives (q, k + 1) of the 1-D Lagrange basis on the nodes j/k, j = 0..k, at points t (q,)."""
    nodes = np.arange(k + 1) / k
    V = np.ones((len(t), k + 1))
    D = np.zeros((len(t), k + 1))
    for j in range(k + 1):
        others = [nodes[l] for l in range(k + 1) if l != j]
        den = np.prod([nodes[j] - o for o in others])
        V[:, j] = np.prod([t - o for o in others], axis=0) / den if others else 1.0
        acc = np.zeros(len(t))
        for a in range(len(others)):
            acc += np.prod([t - others[b] for b in range(len(others)) if b != a], axis=0) if len(others) > 1 else 1.0
        D[:, j] = acc / den
    return V, D


def shape(key: tuple, R) -> tuple:
    """(phi (q, n), dphi (q, n, m)): the Lagrange shape functions of cell type `key` and their reference gradients at
    the reference points R (q, m), node by node in VTK order."""
    m, n = key
    R = np.asarray(R, float).reshape(-1, m) if m else np.zeros((np.asarray(R).shape[0] if np.ndim(R) else 1, 0))
    q = len(R)
    if m == 0:
        return np.ones((q, 1)), np.zeros((q, 1, 0))
    k = _DEGREE[key]
    ref = np.asarray(REFERENCE_NODES[key], float)
    phi = np.ones((q, n))
    dphi = np.zeros((q, n, m))
    if key in _SIMPLEX:
        # barycentric Lagrange basis of P_k: node a with multi-index alpha = k lambda(a)
        lam = np.column_stack([1.0 - R.sum(axis=1), R])                         # (q, m + 1)
        dlam = np.vstack([-np.ones(m), np.eye(m)])                               # (m + 1, m)
        for a in range(n):
            alpha = np.rint(k * np.concatenate([[1.0 - ref[a].sum()], ref[a]])).astype(int)
            facs, dfacs = [], []
            for i in range(m + 1):
                for l in range(alpha[i]):
                    facs.append((k * lam[:, i] - l) / (l + 1))
                    dfacs.append(np.outer(np.full(q, k / (l + 1)), dlam[i]))
            phi[:, a] = np.prod(facs, axis=0) if facs else 1.0
            for f in range(len(facs)):
                others = [facs[g] for g in range(len(facs)) if g != f]
                dphi[:, a, :] += (np.prod(others, axis=0)[:, None] if others else 1.0) * dfacs[f]
        return phi, dphi
    # tensor-product cells: phi_a(r) = prod_d L_{i_d}(r_d), i_d = k r_a,d
    idx = np.rint(ref * k).astype(int)
    V, D = zip(*[_lagrange_1d(R[:, d], k) for d in range(m)])
    for a in range(n):
        f = [V[d][:, idx[a, d]] for d in range(m)]
        phi[:, a] = np.prod(f, axis=0)
        for d in range(m):
            g = [D[e][:, idx[a, e]] if e == d else f[e] for e in range(m)]
            dphi[:, a, d] = np.prod(g, axis=0)
    return phi, dphi


def gauss_rule(key: tuple, degree) -> tuple:
    """(R (q, m), W (q,)): the (k + 2)-point Gauss rule of the reference cell of type `key` (k its degree; a vertex
    is its one point, weight 1). Tensor Gauss-Legendre on lines, quadrilaterals and hexahedra (exact to degree 2k + 3
    in each variable); the conical (collapsed) product with k + 2 Gauss-Legendre points per direction on triangles
    (exact to total degree 2k + 2) and tetrahedra (exact to total degree 2k + 1)."""
    m, _n = key
    if m == 0:
        return np.zeros((1, 0)), np.ones(1)
    k = _DEGREE[key] if _DEGREE[key] is not None else int(degree)
    x, w = np.polynomial.legendre.leggauss(k + 2)
    t, wt = 0.5 * (x + 1.0), 0.5 * w                                             # on [0, 1]
    G = np.array(np.meshgrid(*([t] * m), indexing="ij")).reshape(m, -1).T
    WG = np.prod(np.array(np.meshgrid(*([wt] * m), indexing="ij")).reshape(m, -1), axis=0)
    if key not in _SIMPLEX:
        return G, WG
    if m == 2:                                                                   # (u, v) -> (u, (1 - u) v)
        u, v = G[:, 0], G[:, 1]
        return np.column_stack([u, (1.0 - u) * v]), WG * (1.0 - u)
    u, v, z = G[:, 0], G[:, 1], G[:, 2]                                          # the tetrahedron
    return (np.column_stack([u, (1.0 - u) * v, (1.0 - u) * (1.0 - v) * z]),
            WG * (1.0 - u) ** 2 * (1.0 - v))


def _cells_of(X, cells, degree, dim):
    """(X (n, d), [(type key, node indices (c, n_c))] grouped by type): the declared cells checked against X."""
    if cells is None:
        raise ValueError("no cells are declared: the weights and the mesh size of a point set come from its "
                         "declared cells (node index lists in VTK order) and degree")
    X = np.asarray(X, float)
    X = X.reshape(len(X), -1)
    m = X.shape[1] if dim is None else int(dim)
    groups: dict = {}
    for c in cells:
        c = [int(i) for i in c]
        if not c or min(c) < 0 or max(c) >= len(X):
            raise ValueError(f"the cell {c} names a node outside the {len(X)} points")
        groups.setdefault(cell_type(m, len(c), degree), []).append(c)
    if not groups:
        raise ValueError("the declared cells are empty")
    return X, [(key, np.asarray(cs, int)) for key, cs in groups.items()]


def _jacobian_measure(Xc: np.ndarray, dphi: np.ndarray) -> np.ndarray:
    """|J| = sqrt(det(J^T J)) at each quadrature point of each cell: Xc (c, n, d), dphi (q, n, m) -> (c, q)."""
    if dphi.shape[2] == 0:
        return np.ones((Xc.shape[0], dphi.shape[0]))
    J = np.einsum("cnd,qnm->cqdm", Xc, dphi)
    G = np.einsum("cqdm,cqdl->cqml", J, J)
    det = np.linalg.det(G)
    if np.any(~np.isfinite(det)) or np.any(det <= 0.0):
        raise ValueError("a declared cell is degenerate (its isoparametric map has a zero Jacobian): its node list "
                         "is not in VTK order or its nodes coincide")
    return np.sqrt(det)


def nodal_weights(X, cells, degree, dim=None) -> np.ndarray:
    """The row sums of the consistent mass matrix of the declared `cells` (node index lists in VTK order, of
    Lagrange `degree` and dimension `dim`, default d), by the (k+2)-point Gauss rule of each cell's isoparametric map:
    the integral of each node's shape function (a node in no cell: 0). Degree 0: the cell measures, one per cell.
    Not a norm (see the module text: `norm` with `mass_matrix`)."""
    if degree is not None and not isinstance(degree, bool) and int(degree) == 0:
        return cell_measures(X, cells, 0, dim)
    X, groups = _cells_of(X, cells, degree, dim)
    w = np.zeros(len(X))
    for key, C in groups:
        R, W = gauss_rule(key, degree)
        phi, dphi = shape(key, R)
        Jm = _jacobian_measure(X[C], dphi)                                       # (c, q)
        np.add.at(w, C.ravel(), np.einsum("q,cq,qa->ca", W, Jm, phi).ravel())
    return w


def mass_matrix(X, cells, degree, dim=None):
    """THE CONSISTENT MASS MATRIX M_ab = int phi_a phi_b over the declared `cells` (node index lists in VTK order, of
    Lagrange `degree` and dimension `dim`, default d) of the points X (n, d), by the (k+2)-point Gauss rule of each
    cell's isoparametric map, as a scipy.sparse CSR matrix (n, n): the matrix of the exact L2 norm `norm(a,
    mass=...)`. Degree 0: diag(cell measures), one row per cell."""
    from scipy.sparse import coo_matrix, diags
    if degree is not None and not isinstance(degree, bool) and int(degree) == 0:
        return diags(cell_measures(X, cells, 0, dim)).tocsr()
    X, groups = _cells_of(X, cells, degree, dim)
    rows, cols, vals = [], [], []
    for key, C in groups:
        R, W = gauss_rule(key, degree)
        phi, dphi = shape(key, R)
        Jm = _jacobian_measure(X[C], dphi)                                       # (c, q)
        Me = np.einsum("q,cq,qa,qb->cab", W, Jm, phi, phi)                       # (c, n_c, n_c)
        na = C.shape[1]
        rows.append(np.repeat(C, na, axis=1).ravel())
        cols.append(np.tile(C, (1, na)).ravel())
        vals.append(Me.reshape(len(C), -1).ravel())
    return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(len(X), len(X))).tocsr()


def cell_measures(X, cells, degree, dim=None) -> np.ndarray:
    """The measure (length, area or volume, in the cells' own dimension) of each declared cell, in the order of
    `cells`."""
    X = np.asarray(X, float).reshape(len(X), -1)
    out = []
    for c in cells:
        X1, groups = _cells_of(X, [c], degree, dim)
        key, C = groups[0]
        R, W = gauss_rule(key, degree)
        _phi, dphi = shape(key, R)
        out.append(float(np.sum(W * _jacobian_measure(X1[C], dphi)[0])))
    return np.asarray(out)


def mesh_size(X, cells, degree, dim=None) -> float:
    """THE MESH SIZE of one level, the one definition openPASO, the grader and the task use (Celik et al. 2008,
    J. Fluids Eng. 130, 078001, eq. 1): h = (|domain| / N)^(1/m), |domain| the sum of the N declared cells' measures
    (in their own dimension m)."""
    X, groups = _cells_of(X, cells, degree, dim)
    total, count = 0.0, 0
    m = 0
    for key, C in groups:
        m = key[0]
        R, W = gauss_rule(key, degree)
        _phi, dphi = shape(key, R)
        total += float(np.sum(W[None, :] * _jacobian_measure(X[C], dphi)))
        count += len(C)
    if m == 0 or not count:
        return float("nan")
    return float((total / count) ** (1.0 / m))


# ── pairing and the prescribed points ───────────────────────────────────────────────────────────────────────────

def pair_by_coordinates(pts_a: Sequence, pts_b: Sequence, extent: float, digits=None) -> np.ndarray:
    """Index j(i) of side B's row at side A's i-th point (rows matched by coordinates, not by order). Two points are
    one when they differ by at most coord_tol(digits, extent, pts_a): coord_rel(digits) x the larger of `extent`, the
    extent of the DOMAIN (its largest side), and the largest |coordinate| of side A's points (the reference set)."""
    A, B = np.asarray(pts_a, float), np.asarray(pts_b, float)
    if A.shape != B.shape:
        raise ValueError(f"the sides give {len(A)} and {len(B)} points")
    if not (extent and float(extent) > 0):
        raise ValueError("the domain's extent must be a positive number")
    tol = coord_tol(digits, extent, A)
    d = np.max(np.abs(A[:, None, :] - B[None, :, :]), axis=-1)
    j = np.argmin(d, axis=1)
    if np.any(d[np.arange(len(A)), j] > tol) or len(set(j.tolist())) != len(j):
        raise ValueError("the two sides' interface points do not coincide")
    return j


def interface_points(n: int, lo: float = 0.0, hi: float = 1.0) -> np.ndarray:
    """Points along a straight interface from lo to hi at the n cell midpoints lo + (i + 1/2)(hi - lo)/n: they span
    the whole interface, its ends included (the first and last lie in the end elements of every mesh with
    h > (hi - lo)/(2n)), and none lies on the outer boundary itself, where locating a point is ambiguous."""
    return lo + (np.arange(n) + 0.5) * (hi - lo) / n
