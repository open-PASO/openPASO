"""The weight omega of a domain given by its boundary: any polygon (2-D) or polyhedron (3-D).

pde_consistency's weak-form family is omega^q p_m; for a box, a disk or a union of boxes omega is built there from
those primitives, and for any other domain from its boundary here. A domain is
  ("polygon", loops)              loops of pieces, a piece a segment (p, q) or an arc (p, q, centre, turn angle);
  ("polyhedron", vertices, faces) faces planar convex polygons of vertex indices;
declared in config.json ("boundary", domain_of_boundary) or read from the boundary of a level's own cells
(boundary_of_cells: every mesh boundary is one).
"""
from __future__ import annotations

import functools
import math

from tools.interface_stats import coord_rel, coord_tol

# THE COORDINATE IDENTITY OF THE CALL IN PROGRESS: the print digits the result declares, a stack the readers push
# (pde_consistency._digits_of, identity below); None, the full-precision identity of numbers given exactly (a
# declaration's JSON numbers). A distance between coordinates is judged at interface_stats.coord_tol of these digits
# (the one definition: coord_rel(digits) x max(extent, max |coordinate|)); a dimensionless test (two edges on one
# line, two radii equal) at coord_rel of them. It was a fixed coord_rel(7) until 7 Nov 2026: a number of its own.
_IDENT = [None]
_CALL = object()                  # domain_of_boundary(digits=_CALL): the identity of the call in progress


def _digits():
    return _IDENT[-1]


def _crel() -> float:
    return coord_rel(_IDENT[-1])


class identity:
    """with identity(digits): the readers of this module at the coordinate identity of `digits` print digits."""

    def __init__(self, digits):
        self.c = digits

    def __enter__(self):
        _IDENT.append(self.c)

    def __exit__(self, *exc):
        _IDENT.pop()
        return False


# ANY POLYGONAL (2-D) OR POLYHEDRAL (3-D) DOMAIN (decision G1, 5 Nov 2026). A domain given by its boundary -- loops of
# straight segments and circular arcs (2-D), or planar convex faces (3-D); declared in config.json ("boundary",
# domain_of_boundary) or read from the boundary of the coarsest level's own cells (boundary_of_cells: every mesh
# boundary is one) -- takes omega = the approximate distance field of that boundary (Biswas & Shapiro 2004,
# "Approximate distance fields with non-vanishing gradients", Graphical Models 66; Shapiro 2007). Per piece i the
# trimmed field
#     phi_i = sqrt(f^2 + ((sqrt(t^2 + f^2) - t) / 2)^2),
# f the piece's normalised field (a segment or a face: the signed distance to its line or plane; an arc: (R^2 -
# |x - c|^2) / (2 R)) and t >= 0 exactly over the piece (a segment: ((L/2)^2 - |x - x_m|^2) / L, x_m its midpoint; an
# arc: the signed distance to its chord, positive on the arc's side; a face: the R-conjunction a + b - sqrt(a^2 + b^2)
# of the half-planes of its edges in its plane), so phi_i = 0 exactly on the piece and phi_i = |f| (1 + O(f^2)) near
# it. The pieces are joined by the R-equivalence of order m = 2, omega = (sum_i phi_i^-2)^(-1/2): zero exactly on the
# boundary, positive off it, analytic in the open domain. The box, the disk and the regions keep their primitives in
# pde_consistency; the polynomial factors p_m are the same for every domain.
#
# WHAT THE FAMILY NEEDS OF OMEGA, AND WHY m = 2 AND THE TRIMMING sqrt(t^2 + f^2). The family is v = omega^q p_m; L*
# takes d derivatives of omega^q (d = 2 for the scalar and vector families, 3 for the solenoidal, 4 for the
# biharmonic), and the form evaluates k of them at the quadrature points (pde_consistency._power). That asks of omega
#   (i)   omega = 0 on the boundary with a gradient that does not vanish there, so v and its first q - 1 derivatives
#         vanish on it (the integrations by parts leave no boundary term): first-order normalisation, |grad omega| = 1;
#   (ii)  omega smooth up to the boundary inside each piece, and homogeneous of degree one, with an angular factor
#         smooth inside the domain, about the set where two pieces meet (a vertex in 2-D, an edge in 3-D): there
#         D^j (omega^q) ~ r^(q - j), so L* v (j = d) is bounded when q >= d, and the integration error near that set,
#         h^(2 + q - k), is of higher order than the formal order p the field declares when q > k + p - 2
#         (pde_consistency._power);
#   (iii) L* v smooth along every piece up to its ends.
# THE TRIMMING. With sqrt(t^2 + f^2), t and f both vanish linearly at a piece's end, so g = (sqrt(t^2 + f^2) - t) / 2
# and phi_i are homogeneous of degree one about it: (ii). Near the inside of the piece g = f^2 / (4 t) + ..., so
# phi_i = |f| (1 + f^2 / (16 t^2))^(1/2): (i), and smooth up to the piece. Biswas and Shapiro's sqrt(t^2 + f^4)
# keeps (i) but not (ii): g turns over a layer |t| < f^2 about t = 0, the line through the piece's end across it,
# which at a re-entrant corner runs into the domain; there d^j g / dt^j ~ f^(2 - 2j), so the fourth derivatives of
# omega grow like f^-5 in a layer thinner than any cell near the corner, and the biharmonic family is not integrated
# across it (measured with omega^4 on an L-shape, an interpolated plate solution on 8 .. 64 cells per unit: 2.0e-2,
# 1.7e-2, 3.6e-3, 5.2e-3, the same with its load scaled by 1.2).
# THE ORDER m is part of the definition of the test family, fixed once and the same for every domain: it is not a
# pass/fail number. Any fixed family with L* v in L2 gives the rate bound; m = 2 is the smallest m that keeps L* v
# smooth along every piece up to its ends (iii). Near piece j, omega = phi_j - phi_j^(m + 1) S_j / m + ..., S_j the sum
# over the other pieces of phi_i^-m, which grows toward the piece's ends; with m = 1 it enters L* v at first order in
# the distance to the piece (S_j ~ 1 / r, so the first derivatives of L* v grow like 1 / r along the piece toward its
# ends), with m = 2 at second order. (Confirmed by measurement: with m = 1 the backward error of an interpolated smooth
# solution on side A of a C5 geometry fell 4.2e-4, 1.1e-5, 5.6e-6, 2.0e-6 on 8, 16, 32, 64 cells per unit, rates 5.3,
# 0.9, 1.5, two terms of opposite sign crossing; with m = 2, 1.6e-4, 4.9e-5, 1.3e-5, 3.3e-6, rates 1.7, 1.9, 2.0.)
# A NECESSARY, NOT SUFFICIENT, CHECK. On an L-shape, an interpolated plate solution of degree one (rate 2) and the same
# field with its load scaled by 1.2 read 3.0e-3, 2.3e-4, 2.6e-5 and 3.1e-3, 3.2e-4, 1.0e-4 on 8, 16, 32 cells per
# unit, rates 3.2 and 1.7: the load's share, about 8e-5, lies below the field's own interpolation error until 32
# cells per unit, and the scaled load is not told apart there. With quadratic cells (rate 3, omega^6) it is: 2.8e-3,
# 1.5e-5, 1.1e-6 against 2.8e-3, 4.7e-5, 3.5e-5, rates 3.8 and 0.4.
#
# HOW IT IS EVALUATED. omega = S^(-1/2) with S = sum_i phi_i^-2 held as one symbol S(x) (omega_of_boundary), so the
# family's symbolic derivatives (pde_consistency._family) are polynomials in the derivatives of S; each derivative of S
# is the sum over the pieces of the same derivative of phi_i^-2, taken symbolically once per kind of piece with the
# piece's numbers as parameters (_piece_lambda) and evaluated exactly at the points (numeric_function). The cost grows with
# the number of pieces linearly, not through the size of one expression.
S_NAME = "S_boundary"


def _phi2_inverse(f, t):
    """phi^-2 of a piece with fields (f, t)."""
    import sympy as sp
    return 1 / (f ** 2 + ((sp.sqrt(t ** 2 + f ** 2) - t) / 2) ** 2)


def _arc_side(edge) -> tuple:
    """(R, n) of an arc edge (p, q, centre, turn angle): its radius and the unit normal of its chord towards the arc."""
    (px, py), (qx, qy), (cx, cy), delta = edge
    R = math.hypot(px - cx, py - cy)
    L = math.hypot(qx - px, qy - py)
    n = (-(qy - py) / L, (qx - px) / L)
    th = math.atan2(py - cy, px - cx) + delta / 2
    s = 1.0 if n[0] * (cx + R * math.cos(th) - px) + n[1] * (cy + R * math.sin(th) - py) > 0 else -1.0
    return R, (s * n[0], s * n[1])


def _newell(V):
    """The unit normal of a planar polygon (Newell's method)."""
    import numpy as np
    V = np.asarray(V, float)
    n = np.cross(V, np.roll(V, -1, axis=0)).sum(axis=0)
    return n / np.linalg.norm(n)


def _pieces(domain: tuple) -> tuple:
    """_pieces_at at the coordinate identity of the call in progress."""
    return _pieces_at(domain, _crel())


@functools.lru_cache(maxsize=64)
def _pieces_at(domain: tuple, crel: float) -> tuple:
    """((kind, parameters), ...) of the pieces of a "polygon" or "polyhedron" domain: ("segment", (px, py, ux, uy, L))
    with u the unit direction from p to q; ("arc", (cx, cy, R, px, py, nx, ny)) with n the unit normal of its chord
    towards the arc; (("face", k), (normal, centroid, then per edge its in-plane inward normal m and its first vertex))
    for a planar convex face of k corners (a vertex between two edges on one line is no corner)."""
    import numpy as np
    out = []
    if domain[0] == "polygon":
        for loop in domain[1]:
            for e in loop:
                (px, py), (qx, qy) = e[0], e[1]
                if len(e) == 2:
                    L = math.hypot(qx - px, qy - py)
                    out.append(("segment", (px, py, (qx - px) / L, (qy - py) / L, L)))
                else:
                    R, n = _arc_side(e)
                    out.append(("arc", (e[2][0], e[2][1], R, px, py, n[0], n[1])))
        return tuple(out)
    Vall = np.asarray(domain[1], float)
    for f in domain[2]:
        V = Vall[list(f)]
        keep = [i for i in range(len(V)) if np.linalg.norm(np.cross(V[i] - V[i - 1], V[(i + 1) % len(V)] - V[i]))
                > crel * np.linalg.norm(V[i] - V[i - 1]) * np.linalg.norm(V[(i + 1) % len(V)] - V[i])]
        V = V[keep]
        c, nrm = V.mean(axis=0), _newell(V)
        par = list(nrm) + list(c)
        for i in range(len(V)):
            m = np.cross(nrm, V[(i + 1) % len(V)] - V[i])
            m = m / np.linalg.norm(m)
            if m @ (c - V[i]) < 0:
                m = -m
            par += list(m) + list(V[i])
        out.append((("face", len(V)), tuple(float(v) for v in par)))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _generic_piece(kind, dim: int):
    """(coordinate symbols, parameter symbols, phi^-2) of one kind of piece (see _pieces)."""
    import sympy as sp
    xs = sp.symbols("x y z")[:dim]
    if kind == "segment":
        P = sp.symbols("p0:5")
        px, py, ux, uy, L = P
        X, Y = xs
        f = (X - px) * uy - (Y - py) * ux
        t = ((L / 2) ** 2 - (X - px - L * ux / 2) ** 2 - (Y - py - L * uy / 2) ** 2) / L
    elif kind == "arc":
        P = sp.symbols("p0:7")
        cx, cy, R, px, py, nx, ny = P
        X, Y = xs
        f = (R ** 2 - (X - cx) ** 2 - (Y - cy) ** 2) / (2 * R)
        t = nx * (X - px) + ny * (Y - py)
    else:
        k = kind[1]
        P = sp.symbols(f"p0:{6 + 6 * k}")
        f = sum(P[j] * (xs[j] - P[3 + j]) for j in range(3))
        t = None
        for i in range(k):
            m, V = P[6 + 6 * i:9 + 6 * i], P[9 + 6 * i:12 + 6 * i]
            a = sum(m[j] * (xs[j] - V[j]) for j in range(3))
            t = a if t is None else t + a - sp.sqrt(t ** 2 + a ** 2)
    return xs, P, _phi2_inverse(f, t)


@functools.lru_cache(maxsize=None)
def _piece_lambda(kind, dim: int, multis: tuple):
    """f(*coords, *parameters) -> [the derivative of phi^-2 of each multi-index in `multis`] for one kind of piece."""
    import sympy as sp
    xs, P, psi = _generic_piece(kind, dim)
    exprs = [sp.diff(psi, *[(xs[k], m[k]) for k in range(dim) if m[k]]) if any(m) else psi for m in multis]
    from core.safe_expr import sympy_function               # evaluated by walking, never exec'd (security rule 2)
    return sympy_function(list(xs) + list(P), exprs, "numpy", cse=True)


def omega_of_boundary(domain: tuple):
    """(coordinate symbols, omega = S(x)^(-1/2), bounding box) of a "polygon" or "polyhedron" domain (see above); S is
    the symbol S_NAME, which numeric_function evaluates."""
    import numpy as np
    import sympy as sp
    if domain[0] == "polygon":
        xs = sp.symbols("x y")
        pts = [e[0] for loop in domain[1] for e in loop]
        for loop in domain[1]:
            for e in loop:
                if len(e) == 4:                             # the arc's extreme points along the axes
                    (px, py), _q, (cx, cy), dl = e
                    R, t1 = math.hypot(px - cx, py - cy), math.atan2(py - cy, px - cx)
                    for a in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                        if ((a - t1) % (2 * math.pi) if dl > 0 else (t1 - a) % (2 * math.pi)) <= abs(dl):
                            pts.append((cx + R * math.cos(a), cy + R * math.sin(a)))
    else:
        xs = sp.symbols("x y z")
        V = np.asarray(domain[1], float)
        pts = [tuple(v) for v in V[sorted({i for f in domain[2] for i in f})]]
    om = 1 / sp.sqrt(sp.Function(S_NAME)(*xs))
    P = np.asarray(pts, float)
    return xs, om, tuple((float(P[:, k].min()), float(P[:, k].max())) for k in range(len(xs)))


def numeric_function(domain: tuple, xs, exprs):
    """f(*coords) -> [each expression] of expressions in the coordinates and S (omega_of_boundary) and its
    derivatives: each derivative of S the sum over the domain's pieces of that derivative of phi^-2."""
    import numpy as np
    import sympy as sp
    dim = len(xs)
    single = not isinstance(exprs, (list, tuple))
    exprs = [exprs] if single else list(exprs)
    from core.safe_expr import sympy_function, to_sympy     # read and evaluated, never run (security rule 2)
    S = sp.Function(S_NAME)(*xs)
    reps, multis = {}, []
    exprs = [to_sympy(e) for e in exprs]
    for e in exprs:
        for node in e.atoms(sp.Derivative, sp.Function):
            if node in reps or not (node == S or (isinstance(node, sp.Derivative) and node.expr == S)):
                continue
            m = [0] * dim
            if isinstance(node, sp.Derivative):
                for v, cnt in node.variable_count:
                    m[xs.index(v)] += int(cnt)
            reps[node] = sp.Symbol(f"_S{len(multis)}")
            multis.append(tuple(m))
    syms = [reps[k] for k in reps]
    f = sympy_function(list(xs) + syms, [e.xreplace(reps) for e in exprs], "numpy", cse=True)

    def evaluate(*coords):
        coords = [np.asarray(c, float) for c in coords]
        vals = [np.zeros(np.broadcast(*coords).shape) for _ in multis]
        if multis:
            for kind, par in _pieces(domain):                   # at the identity of the call in progress
                for j, d in enumerate(_piece_lambda(kind, dim, tuple(multis))(*coords, *par)):
                    vals[j] = vals[j] + d
        out = f(*coords, *vals)
        return out[0] if single else out
    return evaluate


def _loop_inside(loop, P):
    """Even-odd membership of the points P (n, 2) in one loop: the parity of the crossings of the ray from each point
    along +x, a piece crossing the ray's line where one end lies above it (y > the point's y) and the other not; an arc
    counts as its pieces monotone in y (split at its highest and lowest points)."""
    import numpy as np
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    for e in loop:
        (px, py), (qx, qy) = e[0], e[1]
        if len(e) == 2:
            cond = (py > y) != (qy > y)
            with np.errstate(divide="ignore", invalid="ignore"):
                inside ^= cond & (x < px + (y - py) * (qx - px) / (qy - py))
            continue
        (cx, cy), dl = e[2], e[3]
        R, t1 = math.hypot(px - cx, py - cy), math.atan2(py - cy, px - cx)
        cuts = sorted({t1 + dl} | {a for k in range(-4, 5) for a in [0.5 * math.pi + k * math.pi]
                                   if min(t1, t1 + dl) < a < max(t1, t1 + dl)}, reverse=dl < 0)
        a0, A = t1, (px, py)
        for a1 in cuts:
            B = (qx, qy) if a1 == t1 + dl else (cx, cy + R * math.sin(a1))
            side = 1.0 if math.cos(0.5 * (a0 + a1)) > 0 else -1.0
            cond = (A[1] > y) != (B[1] > y)
            with np.errstate(invalid="ignore"):
                xi = cx + side * np.sqrt(np.maximum(R * R - (y - cy) ** 2, 0.0))
            inside ^= cond & (x < xi)
            a0, A = a1, B
    return inside


def _loop_area(loop) -> float:
    """The signed area of one loop, (1/2) of the integral of x dy - y dx along it."""
    A = 0.0
    for e in loop:
        (px, py), (qx, qy) = e[0], e[1]
        if len(e) == 2:
            A += 0.5 * (px * qy - qx * py)
        else:
            (cx, cy), dl = e[2], e[3]
            R, t1 = math.hypot(px - cx, py - cy), math.atan2(py - cy, px - cx)
            A += 0.5 * (R * R * dl + R * cx * (math.sin(t1 + dl) - math.sin(t1))
                        - R * cy * (math.cos(t1 + dl) - math.cos(t1)))
    return A


def _shells(domain: tuple):
    """(V, T, shell): the faces of a polyhedron oriented alike over each connected shell (two faces sharing an edge
    run it in opposite directions) and outward of it (positive signed volume), as fan triangles T (m, 3), with the
    shell of each."""
    import numpy as np
    V = np.asarray(domain[1], float)
    faces = [list(f) for f in domain[2]]
    by_edge: dict = {}
    for i, f in enumerate(faces):
        for u, v in zip(f, f[1:] + f[:1]):
            by_edge.setdefault(frozenset((u, v)), []).append(i)
    shell, ns = [-1] * len(faces), 0
    for s in range(len(faces)):
        if shell[s] >= 0:
            continue
        shell[s], stack = ns, [s]
        while stack:
            i = stack.pop()
            f = faces[i]
            for u, v in zip(f, f[1:] + f[:1]):
                for j in by_edge[frozenset((u, v))]:
                    if shell[j] < 0:
                        g = faces[j]
                        if (u, v) in set(zip(g, g[1:] + g[:1])):      # j must run the shared edge as (v, u)
                            faces[j] = g[::-1]
                        shell[j] = ns
                        stack.append(j)
        ns += 1
    tris, tshell = [], []
    for f, k in zip(faces, shell):
        for m in range(1, len(f) - 1):
            u, w = V[f[m]] - V[f[0]], V[f[m + 1]] - V[f[0]]
            if np.linalg.norm(np.cross(u, w)) > _crel() * np.linalg.norm(u) * np.linalg.norm(w):   # no flat triangle
                tris.append([f[0], f[m], f[m + 1]])
                tshell.append(k)
    T, tshell = np.asarray(tris, int), np.asarray(tshell)
    for k in range(ns):
        sel = tshell == k
        a, b, c = V[T[sel, 0]], V[T[sel, 1]], V[T[sel, 2]]
        if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
            T[sel] = T[sel][:, ::-1]
    return V, T, tshell


def _shell_winding(V, T, P):
    """The winding number of one closed oriented triangle surface about the points P (n, 3) (the solid angle of each
    triangle, Van Oosterom & Strackee 1983, over 4 pi)."""
    import numpy as np
    w = np.zeros(len(P))
    for tr in T:
        a, b, c = V[tr[0]] - P, V[tr[1]] - P, V[tr[2]] - P
        la, lb, lc = (np.linalg.norm(z, axis=1) for z in (a, b, c))
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ij,ij->i", a, b) * lc + np.einsum("ij,ij->i", a, c) * lb \
            + np.einsum("ij,ij->i", b, c) * la
        w += 2 * np.arctan2(num, den)
    return w / (4 * math.pi)


def inside(domain: tuple, P):
    """Even-odd membership of the points P in a "polygon" or "polyhedron" domain."""
    import numpy as np
    P = np.asarray(P, float)
    inside = np.zeros(len(P), bool)
    if domain[0] == "polygon":
        for loop in domain[1]:
            inside ^= _loop_inside(loop, P)
        return inside
    V, T, shell = _shells(domain)
    for k in range(shell.max() + 1):
        inside ^= np.abs(np.rint(_shell_winding(V, T[shell == k], P))) % 2 == 1
    return inside


def measure(domain: tuple) -> float:
    """The area (volume) of a "polygon" ("polyhedron") domain under the even-odd rule: each loop (shell) counts with
    the sign (-1)^(the number of other loops (shells) around it)."""
    import numpy as np
    if domain[0] == "polygon":
        loops = domain[1]
        tot = 0.0
        for i, loop in enumerate(loops):
            e = loop[0]
            probe = np.asarray([[0.5 * (e[0][0] + e[1][0]), 0.5 * (e[0][1] + e[1][1])]]) if len(e) == 2 else \
                np.asarray([e[0]])
            depth = sum(bool(_loop_inside(o, probe)[0]) for j, o in enumerate(loops) if j != i)
            tot += (-1) ** depth * abs(_loop_area(loop))
        return tot
    V, T, shell = _shells(domain)
    tot = 0.0
    for k in range(shell.max() + 1):
        Tk = T[shell == k]
        vol = float(np.einsum("ij,ij->i", V[Tk[:, 0]], np.cross(V[Tk[:, 1]], V[Tk[:, 2]])).sum()) / 6.0
        probe = V[Tk[0]].mean(axis=0, keepdims=True)
        depth = sum(int(abs(round(float(_shell_winding(V, T[shell == j], probe)[0])))) % 2
                    for j in range(shell.max() + 1) if j != k)
        tot += (-1) ** depth * abs(vol)
    return tot


def arc_slack(domain: tuple) -> float:
    """What a mesh with its boundary nodes on the declared arcs may miss of the domain's measure: the area between each
    arc and its chord."""
    if domain[0] != "polygon":
        return 0.0
    s = 0.0
    for loop in domain[1]:
        for e in loop:
            if len(e) == 4:
                R = math.hypot(e[0][0] - e[2][0], e[0][1] - e[2][1])
                s += 0.5 * R * R * (abs(e[3]) - math.sin(abs(e[3])))
    return s


def domain_of_boundary(decl, d: int, digits=_CALL, closed: bool = True) -> tuple:
    """(domain, why not) of a declared boundary (config.json "boundary") or interface (config.json "interface",
    `closed` False). 2-D: a list of loops (or one loop), each a list of vertices [x, y] in order; an item {"center":
    [cx, cy], "ccw": true|false} between two vertices makes the piece between them the circular arc about that centre,
    counterclockwise or clockwise. A boundary's loops close (a piece from the last vertex back to the first); an
    interface's chains are OPEN, closed only where the last vertex repeats the first (curved-interface decision D1: an
    open arc or a straight segment [[x0, y0], [x1, y1]] is a chain of its own). 3-D: {"vertices": [[x, y, z], ...],
    "faces": [[i, j, k, ...], ...]}, each face a planar convex polygon of vertex indices (from 0). A curved boundary is
    stated with its arcs (in 3-D a curved face has no statement here). `digits`: the print digits the result declares
    (None: full precision; not given: the identity of the call in progress), its coordinate identity
    interface_stats.coord_tol of them."""
    import numpy as np
    digits = _digits() if digits is _CALL else digits
    crel = coord_rel(digits)
    try:
        if d == 2:
            nested = bool(decl) and isinstance(decl[0], list) and bool(decl[0]) \
                and not isinstance(decl[0][0], (int, float))
            loops = decl if nested else [decl]
            out = []
            for loop in loops:
                verts, arcs = [], {}
                for item in loop:
                    if isinstance(item, dict):
                        if not verts or len(verts) - 1 in arcs:
                            return None, "an arc item must follow a vertex"
                        arcs[len(verts) - 1] = ((float(item["center"][0]), float(item["center"][1])),
                                                bool(item["ccw"]))
                    else:
                        verts.append((float(item[0]), float(item[1])))
                span = max((max(v[a] for v in verts) - min(v[a] for v in verts) for a in (0, 1)), default=0.0)
                tol = coord_tol(digits, span or 1.0, verts + [c for c, _ccw in arcs.values()])   # the one identity
                same = (lambda p, q: max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= tol)
                if closed:
                    if len(verts) < 2 or (len(verts) < 3 and not arcs):
                        return None, "a loop needs at least three vertices (two with an arc)"
                    pairs = [(i, verts[i], verts[(i + 1) % len(verts)]) for i in range(len(verts))]
                else:
                    if len(verts) < 2:
                        return None, "a chain of the interface needs at least two vertices"
                    if len(verts) - 1 in arcs:
                        return None, "an arc item must lie between two vertices of the chain"
                    pairs = [(i, verts[i], verts[i + 1]) for i in range(len(verts) - 1)]
                edges = []
                for i, p, q in pairs:
                    if same(p, q):
                        continue
                    if i in arcs:
                        (cx, cy), ccw = arcs[i]
                        R, Rq = math.hypot(p[0] - cx, p[1] - cy), math.hypot(q[0] - cx, q[1] - cy)
                        if abs(R - Rq) > tol:                  # two distances from the centre: lengths
                            return None, f"the arc from {p} to {q} has its ends at different distances from its centre"
                        t1, t2 = math.atan2(p[1] - cy, p[0] - cx), math.atan2(q[1] - cy, q[0] - cx)
                        dl = (t2 - t1) % (2 * math.pi) if ccw else -((t1 - t2) % (2 * math.pi))
                        edges.append((p, q, (cx, cy), dl))
                    else:
                        edges.append((p, q))
                if not edges:
                    return None, "a chain of the interface has no piece of positive length"
                out.append(tuple(edges))
            return ("polygon", tuple(out)), ""
        V = [tuple(float(c) for c in v) for v in decl["vertices"]]
        F = [tuple(int(i) for i in f) for f in decl["faces"]]
        Va = np.asarray(V, float)
        ext = float(np.ptp(Va, axis=0).max())
        tol = coord_tol(digits, ext or 1.0, Va)
        for f in F:
            if len(f) < 3:
                return None, f"face {list(f)} has fewer than three vertices"
            P = Va[list(f)]
            n = _newell(P)
            if np.abs((P - P.mean(axis=0)) @ n).max() > tol:
                return None, f"face {list(f)} is not planar"
            turns = [float(np.cross(P[(i + 1) % len(P)] - P[i], P[(i + 2) % len(P)] - P[(i + 1) % len(P)]) @ n)
                     for i in range(len(P))]
            if min(turns) < -tol * ext:                       # an area: the length identity times the extent
                return None, f"face {list(f)} is not convex"
        return ("polyhedron", tuple(V), tuple(F)), ""
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        return None, f"it cannot be read ({type(exc).__name__})"


# the corner nodes of each boundary piece of a cell (meshio's (VTK's) node order)
_CELL_PIECES = {"triangle": ((0, 1), (1, 2), (2, 0)), "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
                "tetra": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)),
                "hexahedron": ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))}
_CELL_PIECES.update({"triangle6": _CELL_PIECES["triangle"], "quad9": _CELL_PIECES["quad"],
                     "tetra10": _CELL_PIECES["tetra"]})


def boundary_of_cells(X, cells) -> tuple:
    """(domain, why not): the polygon (2-D) or polyhedron (3-D) bounding a level's own cells [(cell type,
    connectivity)]: the edges (faces) of one cell only, a straight run of edges one segment, coplanar faces joined
    into convex polygons while their union stays convex. Nodes at one point are one node."""
    import numpy as np
    X = np.asarray(X, float)
    d = X.shape[1]
    ext = float(np.ptp(X, axis=0).max()) or 1.0
    crel = _crel()
    tol = coord_tol(_digits(), ext, X)
    _u, first, canon = np.unique(np.round(X / tol), axis=0, return_index=True, return_inverse=True)
    canon = first[np.asarray(canon).reshape(-1)]
    count: dict = {}
    for ctype, conn in cells:
        if ctype not in _CELL_PIECES or ctype.startswith(("triangle", "quad")) != (d == 2):
            continue
        for row in np.asarray(conn, int):
            ids = canon[row]
            corners = ids[:{"triangle": 3, "triangle6": 3, "quad": 4, "quad9": 4, "tetra": 4, "tetra10": 4,
                            "hexahedron": 8}[ctype]]
            cen = X[corners].mean(axis=0)
            for piece in _CELL_PIECES[ctype]:
                key = frozenset(int(corners[i]) for i in piece)
                count.setdefault(key, [0, [int(corners[i]) for i in piece], cen])[0] += 1
    pieces = [(p, c) for n, p, c in count.values() if n == 1]
    if not pieces:
        return None, "its cells are not ones whose boundary this check reads"
    if d == 2:
        adj: dict = {}
        for (a, b), _c in pieces:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        used, loops = set(), []
        for (a0, b0), _c in pieces:
            if frozenset((a0, b0)) in used:
                continue
            loop, a, b = [a0], a0, b0
            used.add(frozenset((a, b)))
            while b != a0:
                loop.append(b)
                nxt = [c for c in adj[b] if frozenset((b, c)) not in used]
                if not nxt:
                    return None, "the boundary of its cells is not closed"
                a, b = b, nxt[0]
                used.add(frozenset((a, b)))
            changed = True
            while changed and len(loop) > 3:                     # a straight run of edges is one segment
                changed = False
                for i in range(len(loop)):
                    p, q, r = X[loop[i - 1]], X[loop[i]], X[loop[(i + 1) % len(loop)]]
                    u, v = q - p, r - q
                    if abs(u[0] * v[1] - u[1] * v[0]) <= crel * np.linalg.norm(u) * np.linalg.norm(v) and u @ v > 0:
                        del loop[i]
                        changed = True
                        break
            pts = [tuple(map(float, X[i])) for i in loop]
            loops.append(tuple((pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))))
        return ("polygon", tuple(loops)), ""
    # 3-D: each face outward of its cell, split into two triangles where a quadrilateral is not planar
    faces = []
    for p, cen in pieces:
        P = X[p]
        n = _newell(P)
        if n @ (P.mean(axis=0) - cen) < 0:
            p = p[::-1]
            n = -n
        if len(p) == 4 and np.abs((P - P.mean(axis=0)) @ n).max() > tol:
            faces += [[p[0], p[1], p[2]], [p[0], p[2], p[3]]]
        else:
            faces.append(list(p))

    def plane(f):
        n = _newell(X[f])
        return tuple(np.rint(n / crel).astype(int)) + (int(np.rint(float(n @ X[f[0]]) / tol)),)

    def convex(f):
        n = _newell(X[f])
        return len(set(f)) == len(f) and all(
            float(np.cross(X[f[(i + 1) % len(f)]] - X[f[i]], X[f[(i + 2) % len(f)]] - X[f[(i + 1) % len(f)]]) @ n)
            > -tol * ext for i in range(len(f)))

    groups: dict = {}
    for f in faces:
        groups.setdefault(plane(f), []).append(f)
    merged = []
    for fs in groups.values():
        fs = [list(f) for f in fs]
        # the whole coplanar patch, where its outline is one convex loop (its vertices on the outline's edges kept, so
        # the faces still meet edge to edge)
        out = {}
        for f in fs:
            for k in range(len(f)):
                out[(f[k], f[(k + 1) % len(f)])] = True
        outline = [(u, v) for (u, v) in out if (v, u) not in out]
        nxt = dict(outline)
        if nxt and len(nxt) == len(outline) == len(set(nxt.values())):
            loop, u = [next(iter(nxt))], None
            while len(loop) <= len(nxt):
                u = nxt.get(loop[-1])
                if u is None or u == loop[0]:
                    break
                loop.append(u)
            if u == loop[0] and len(loop) == len(nxt) and convex(loop):
                merged.append(loop)
                continue
        joined = True                                  # else pairs whose union stays convex
        while joined:
            joined = False
            for i in range(len(fs)):
                ea = {(fs[i][k], fs[i][(k + 1) % len(fs[i])]): k for k in range(len(fs[i]))}
                for j in range(i + 1, len(fs)):
                    B = fs[j]
                    for m in range(len(B)):
                        v, u = B[m], B[(m + 1) % len(B)]
                        if (u, v) in ea:
                            k = ea[(u, v)]
                            cand = fs[i][k + 1:] + fs[i][:k + 1] + (B[m + 1:] + B[:m + 1])[1:-1]   # v..u, then u..v
                            if convex(cand):
                                fs[i] = cand
                                del fs[j]
                                joined = True
                            break
                    if joined:
                        break
                if joined:
                    break
        merged += fs
    used = sorted({i for f in merged for i in f})
    new = {old: k for k, old in enumerate(used)}
    return ("polyhedron", tuple(tuple(map(float, X[i])) for i in used),
            tuple(tuple(new[i] for i in f) for f in merged)), ""
