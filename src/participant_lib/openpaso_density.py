"""The consistent density of an interface functional: the traction or flux a side exports as its partner's Neumann data.

A side's residual gives at each interface node the functional f_i = int_Gamma q phi_i ds of its outward flux q
(f = -r, r = A u_h - b with the volume load alone and no boundary condition applied). The exported density q_h is
the function of the side's own trace space with that functional: M q = f, M the mass matrix of the side's own
interface cells (Hughes et al. 2000, "The continuous Galerkin method is locally conservative"). It converges at the
side's degree k.

A node an outer Dirichlet condition also holds carries that boundary's reaction in its row: the row is dropped, and
with it one unknown: along each line of the interface's node lattice that ends there, the node's value is the
degree-k polynomial through the k + 1 nodes next to it (all of them where fewer remain). Every degree-k density is
still returned exactly (the patch test), at every degree and for every cell shape.

Cells: lists of node indices in any order, their kind told from the number of nodes and their positions: on a line
k + 1 nodes (degree k); on a plane face a triangle of (k + 1)(k + 2) / 2 nodes (P_k) or a quadrilateral of
(k + 1)^2 (Q_k), straight-sided, the nodes equispaced.

Standard library only (this directory is put on a participant's import path):
    from openpaso_density import trace_density
"""
from __future__ import annotations

import math
import sys

_REL_FLOOR = 1e-14          # openPASO's floating-point zero (tools.interface_stats.REL_FLOOR, restated)


def _coord_tol(extent, X):
    """THE COORDINATE IDENTITY AS A DISTANCE of numbers computed in double precision: REL_FLOOR x max(extent, max
    |coordinate of X|) (tools.interface_stats.coord_tol at full precision, restated: this module is standard-library
    only)."""
    mag = max((abs(float(c)) for p in X for c in (p if hasattr(p, "__len__") else (p,))), default=0.0)
    return _REL_FLOOR * max(float(extent), mag)

_GAUSS_1D = {
    1: ((0.0,), (2.0,)),
    2: ((-0.5773502691896257, 0.5773502691896257), (1.0, 1.0)),
    3: ((-0.7745966692414834, 0.0, 0.7745966692414834), (5 / 9, 8 / 9, 5 / 9)),
    4: ((-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526),
        (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)),
    5: ((-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640),
        (0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891)),
}


def _lagrange(xs, i, x):
    v = 1.0
    for j, xj in enumerate(xs):
        if j != i:
            v *= (x - xj) / (xs[i] - xj)
    return v


def _gauss(n):
    """n-point Gauss-Legendre rule on [0, 1]."""
    if n not in _GAUSS_1D:
        raise ValueError(f"trace_density: no {n}-point Gauss rule here (degree {n - 1} cells are not served)")
    xg, wg = _GAUSS_1D[n]
    return [(0.5 * (1.0 + x), 0.5 * w) for x, w in zip(xg, wg)]


def _cell_rule(P, cell):
    """(degree, [(weight, [basis value of each node of the cell])]): an exact quadrature of products of two of the
    cell's Lagrange basis functions, read from the cell's node positions P[i]."""
    X = [P[i] for i in cell]
    n = len(X)
    if len(X[0]) == 1:                                       # a line cell of k + 1 nodes
        t = [p[0] for p in X]
        k = n - 1
        a, b = min(t), max(t)
        if k < 1 or len(set(t)) < n:
            raise ValueError(f"trace_density: a line cell of {n} node(s) at {sorted(t)}")
        return k, [((b - a) * w, [_lagrange(t, m, a + (b - a) * x) for m in range(n)]) for x, w in _gauss(k + 1)]
    diam = max(max(abs(p[0] - q[0]), abs(p[1] - q[1])) for p in X for q in X)
    tol = _coord_tol(diam, X)                                          # the coordinate identity
    rtol = tol / diam if diam else 1.0                                  # the same, in reference coordinates
    mids = {a for a in range(n) for b in range(n) for c in range(b + 1, n) if a not in (b, c)
            and abs(X[a][0] - 0.5 * (X[b][0] + X[c][0])) + abs(X[a][1] - 0.5 * (X[b][1] + X[c][1])) <= tol}
    corners = [a for a in range(n) if a not in mids]
    if len(corners) == 3:                                    # a triangle, P_k: (k + 1)(k + 2) / 2 nodes
        k = next((m for m in range(1, 8) if (m + 1) * (m + 2) // 2 == n), None)
        (x0, y0), (x1, y1), (x2, y2) = (X[c] for c in corners)
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if k is None or det == 0.0:
            raise ValueError(f"trace_density: a triangle of {n} nodes is not a P_k Lagrange cell")

        def lam(p):
            l1 = ((p[0] - x0) * (y2 - y0) - (x2 - x0) * (p[1] - y0)) / det
            l2 = ((x1 - x0) * (p[1] - y0) - (p[0] - x0) * (y1 - y0)) / det
            return (1.0 - l1 - l2, l1, l2)
        alpha = []
        for p in X:
            q = [k * v for v in lam(p)]
            r = [round(v) for v in q]
            if max(abs(u - v) for u, v in zip(q, r)) > k * rtol or sum(r) != k:
                raise ValueError("trace_density: a triangle node is not on the cell's Lagrange lattice (a curved cell)")
            alpha.append(r)

        def basis(l3):
            out = []
            for al in alpha:
                v = 1.0
                for m in range(3):
                    for j in range(al[m]):
                        v *= (k * l3[m] - j) / (j + 1)
                out.append(v)
            return out
        area = 0.5 * abs(det)
        rule = []
        for u, wu in _gauss(k + 1):                          # the collapsed (Duffy) rule: exact for P_2k
            for v, wv in _gauss(k + 1):
                l1, l2 = u, (1.0 - u) * v
                rule.append((2.0 * area * wu * wv * (1.0 - u), basis((1.0 - l1 - l2, l1, l2))))
        return k, rule
    if len(corners) == 4:                                    # a quadrilateral, Q_k: (k + 1)^2 nodes
        k = math.isqrt(n) - 1
        if (k + 1) ** 2 != n or k < 1:
            raise ValueError(f"trace_density: a quadrilateral of {n} nodes is not a Q_k Lagrange cell")
        cx = sum(X[c][0] for c in corners) / 4.0
        cy = sum(X[c][1] for c in corners) / 4.0
        cq = [X[c] for c in sorted(corners, key=lambda c: math.atan2(X[c][1] - cy, X[c][0] - cx))]

        def fmap(xi, eta):
            N = (0.25 * (1 - xi) * (1 - eta), 0.25 * (1 + xi) * (1 - eta), 0.25 * (1 + xi) * (1 + eta),
                 0.25 * (1 - xi) * (1 + eta))
            dxi = (-0.25 * (1 - eta), 0.25 * (1 - eta), 0.25 * (1 + eta), -0.25 * (1 + eta))
            deta = (-0.25 * (1 - xi), -0.25 * (1 + xi), 0.25 * (1 + xi), 0.25 * (1 - xi))
            return (sum(a * p[0] for a, p in zip(N, cq)), sum(a * p[1] for a, p in zip(N, cq)),
                    (sum(a * p[0] for a, p in zip(dxi, cq)), sum(a * p[0] for a, p in zip(deta, cq)),
                     sum(a * p[1] for a, p in zip(dxi, cq)), sum(a * p[1] for a, p in zip(deta, cq))))
        ref = [-1.0 + 2.0 * m / k for m in range(k + 1)]
        idx = []
        for p in X:
            # EACH NODE'S PLACE IN THE CELL: Newton's inversion of the corners' bilinear map, by the bound and the stop
            # rule of core.declared_cells._invert_maps: at most p + 1 steps (p = sys.float_info.mant_dig, the bits of a
            # double's significand); a node stops when its step is within the coordinate identity in reference units
            # (tol through the inverse Jacobian, its row-sum norm) and is refused when its step does not fall below its
            # previous one or its Jacobian is singular
            xi = eta = 0.0
            rtol_n, last, conv = rtol, math.inf, False
            for _ in range(sys.float_info.mant_dig + 1):
                x, y, (a, b, c, d) = fmap(xi, eta)
                det = a * d - b * c
                if not (math.isfinite(det) and det != 0.0):
                    break
                dx, dy = (d * (p[0] - x) - b * (p[1] - y)) / det, (-c * (p[0] - x) + a * (p[1] - y)) / det
                size = max(abs(dx), abs(dy))
                if not math.isfinite(size):
                    break
                rtol_n = tol * max(abs(d) + abs(b), abs(c) + abs(a)) / abs(det)     # the identity, reference units
                xi, eta = xi + dx, eta + dy
                if size <= rtol_n:
                    conv = True
                    break
                if size >= last:
                    break
                last = size
            if not conv:
                raise ValueError("trace_density: a quadrilateral node's place in its cell could not be found: Newton's "
                                 "inversion of the cell's map did not converge (a cell that is not a valid Q_k cell)")
            i, j = round((xi + 1.0) * k / 2.0), round((eta + 1.0) * k / 2.0)
            if abs(ref[i] - xi) > rtol_n or abs(ref[j] - eta) > rtol_n:
                raise ValueError("trace_density: a quadrilateral node is not on the cell's Lagrange lattice")
            idx.append((i, j))
        rule = []
        for u, wu in _gauss(k + 1):
            for v, wv in _gauss(k + 1):
                xi, eta = 2.0 * u - 1.0, 2.0 * v - 1.0
                a, b, c, d = fmap(xi, eta)[2]
                rule.append((4.0 * wu * wv * abs(a * d - b * c),
                             [_lagrange(ref, i, xi) * _lagrange(ref, j, eta) for i, j in idx]))
        return k, rule
    raise ValueError(f"trace_density: a face cell of {n} nodes with {len(corners)} corners (P_k triangles and Q_k "
                     f"quadrilaterals are read)")


def _lines(vals, ident):
    """The distinct values of one coordinate (equal within the coordinate identity `ident`, a distance) and each value's
    rank."""
    o = sorted(range(len(vals)), key=lambda i: vals[i])
    rank, pos = [0] * len(vals), []
    for i in o:
        if not pos or vals[i] - pos[-1] > ident:
            pos.append(vals[i])
        rank[i] = len(pos) - 1
    return pos, rank


def _extension(pos, held_ends, k):
    """Per lattice line position: {kept position: weight}; a held end takes the degree-k polynomial through the
    k + 1 kept positions next to it (all of them where fewer remain)."""
    n = len(pos)
    ext = [{i: 1.0} for i in range(n)]
    for d in held_ends:
        nb = [i for i in (range(1, n) if d == 0 else range(n - 2, -1, -1)) if i not in held_ends][:k + 1]
        ext[d] = {i: _lagrange([pos[j] for j in nb], nb.index(i), pos[d]) for i in nb}
    return ext


def _solve(A, B):
    """Gaussian elimination with partial pivoting on the sparse rows A (dicts column -> value); B the right-hand
    sides, one list of components per row."""
    m = len(A)
    lo = max((r - min(row)) for r, row in enumerate(A))
    rows, rhs = [dict(r) for r in A], [list(b) for b in B]
    for i in range(m):
        last = min(m, i + lo + 1)
        p = max(range(i, last), key=lambda r: abs(rows[r].get(i, 0.0)))
        rows[i], rows[p], rhs[i], rhs[p] = rows[p], rows[i], rhs[p], rhs[i]
        piv = rows[i].get(i, 0.0)
        if piv == 0.0:
            raise ValueError("trace_density: the density's system is singular (too few kept nodes)")
        upper = [(j, v) for j, v in rows[i].items() if j > i]
        for r in range(i + 1, last):
            a = rows[r].pop(i, 0.0)
            if a:
                t = a / piv
                row = rows[r]
                for j, v in upper:
                    row[j] = row.get(j, 0.0) - t * v
                rhs[r] = [x - t * y for x, y in zip(rhs[r], rhs[i])]
    z = [None] * m
    for i in range(m - 1, -1, -1):
        acc = list(rhs[i])
        for j, v in rows[i].items():
            if j > i:
                acc = [a - v * b for a, b in zip(acc, z[j])]
        z[i] = [a / rows[i][i] for a in acc]
    return z


def _no_cell_stop(missing, n, declared, first=None):
    """THE NAMED STOP of interface nodes that lie in no declared interface cell. A ValueError, the library's refusal,
    so a caller in openPASO's own process catches it; uncaught in a participant, its line reads "ValueError:
    INTERFACE CELLS: ...", the stop the coupling driver quotes. It says what is wrong and what to declare."""
    at = ""
    if first is not None:
        at = f", the first at {tuple(first) if hasattr(first, '__len__') else (first,)}"
    return ValueError(
        f"INTERFACE CELLS: {missing} of this side's {n} interface nodes lie in no interface cell it declares"
        + (" (it declares none)" if not declared else "") + at
        + ": the data it receives are carried onto its own interface cells and the flux it exports is a density on "
          "them, so every interface node must lie in one. Declare as its interface cells the facets of its own mesh "
          "that lie on the interface, each the node indices of one facet in VTK order, of the side's degree; a "
          "boundary measure or marker of the interface that selects no facet gives none")


def trace_density(points, cells, f, held=None):
    """The values at the interface nodes of q_h, the density in the side's own trace space whose functional is f.

    points: the interface nodes, one position along the line each (a line interface) or two in-plane coordinates
    each (a plane face); cells: the side's own interface cells as lists of node indices (see the module text); f:
    f_i = int_Gamma q phi_i ds at each node, one number or one row of components per node; held: one flag per node,
    true where an outer Dirichlet condition also holds it (whole end nodes of a line, whole rim lines of a face's
    node lattice). Returns q_h at the nodes in points' order (rows when f holds rows)."""
    P = [tuple(float(c) for c in p) if hasattr(p, "__len__") else (float(p),) for p in points]
    n = len(P)
    if n == 0:
        return []
    dim = len(P[0])
    vector = hasattr(f[0], "__len__")
    F = [[float(c) for c in r] if vector else [float(r)] for r in f]
    H = [bool(h) for h in held] if held is not None and len(held) else [False] * n
    if len(F) != n or len(H) != n:
        raise ValueError(f"trace_density: {n} interface nodes, {len(F)} values of f and {len(H)} held flags: one of "
                         f"each per node")
    if dim not in (1, 2) or any(len(p) != dim for p in P):
        raise ValueError(f"trace_density: the nodes' positions are one number each (along a line) or two in-plane "
                         f"coordinates each (on a face); the first has {dim}")
    degrees, M = set(), [dict() for _ in range(n)]
    seen = [False] * n
    for cell in cells:
        cell = [int(i) for i in cell]
        if not cell or min(cell) < 0 or max(cell) >= n:
            raise ValueError(f"trace_density: the cell {cell} names a node outside the {n} interface nodes")
        k, rule = _cell_rule(P, cell)
        degrees.add(k)
        for w, phi in rule:
            for a, ia in enumerate(cell):
                seen[ia] = True
                row = M[ia]
                for b, ib in enumerate(cell):
                    row[ib] = row.get(ib, 0.0) + w * phi[a] * phi[b]
    if not all(seen):
        raise _no_cell_stop(seen.count(False), n, bool(cells), P[seen.index(False)])
    if len(degrees) != 1:
        raise ValueError(f"trace_density: the cells must be of one degree (degrees {sorted(degrees)})")
    k = degrees.pop()
    ident = _coord_tol(max(max(p[d] for p in P) - min(p[d] for p in P) for d in range(dim)), P)
    lat = [_lines([p[d] for p in P], ident) for d in range(dim)]
    lattice = math.prod(len(pos) for pos, _r in lat) == n and len({tuple(r[i] for _p, r in lat) for i in range(n)}) == n
    ext = [{i: 1.0} for i in range(n)]
    if any(H):
        if not lattice:
            raise ValueError("trace_density: held nodes on an interface whose nodes do not form a lattice of lines")
        node = {tuple(r[i] for _p, r in lat): i for i in range(n)}
        ends = []
        for d, (pos, rank) in enumerate(lat):
            ends.append([e for e in (0, len(pos) - 1) if all(H[i] for i in range(n) if rank[i] == e)])
        if any(H[i] != any(lat[d][1][i] in ends[d] for d in range(dim)) for i in range(n)):
            raise ValueError("trace_density: the held nodes are not whole end nodes / rim lines of the node lattice")
        lext = [_extension(pos, ends[d], k) for d, (pos, _r) in enumerate(lat)]
        for i in range(n):
            if H[i]:
                terms = {(): 1.0}
                for d in range(dim):
                    terms = {key + (a,): w * x for key, w in terms.items() for a, x in lext[d][lat[d][1][i]].items()}
                ext[i] = {node[key]: w for key, w in terms.items()}
    order = (sorted(range(n), key=lambda i: tuple(r[i] for _p, r in lat)) if lattice else
             sorted(range(n), key=lambda i: P[i]))
    keep = [i for i in order if not H[i]]
    col = {i: c for c, i in enumerate(keep)}
    if not keep:
        raise ValueError("trace_density: every interface node is held by an outer Dirichlet condition")
    A = []
    for i in keep:
        row = {}
        for j, mij in M[i].items():
            for c, x in ext[j].items():
                row[col[c]] = row.get(col[c], 0.0) + mij * x
        A.append(row)
    z = _solve(A, [F[i] for i in keep])
    out = [None] * n
    for i in range(n):
        q = [sum(x * z[col[c]][m] for c, x in ext[i].items()) for m in range(len(F[0]))]
        out[i] = q if vector else q[0]
    return out


def trace_load(points, cells, q):
    """The functional f_i = int_Gamma q_h phi_i ds at the interface nodes of the density q_h whose nodal values are q
    (one number, or one row of components, per node) on the side's own interface cells: f = M q, M the mass matrix
    trace_density solves with (each cell read by the same cell rule, _cell_rule, and its Gauss rule; a node in no
    cell gets no load). It is the load a density makes on this side's trace space: what an imported flux puts into
    the side's system. Returns f in points' order (rows when q holds rows)."""
    P = [tuple(float(c) for c in p) if hasattr(p, "__len__") else (float(p),) for p in points]
    n = len(P)
    if n == 0:
        return []
    vector = hasattr(q[0], "__len__")
    Q = [[float(c) for c in r] if vector else [float(r)] for r in q]
    if len(Q) != n:
        raise ValueError(f"trace_load: {n} interface nodes and {len(Q)} values of q: one per node")
    f = [[0.0] * len(Q[0]) for _ in range(n)]
    for cell in cells:
        cell = [int(i) for i in cell]
        if not cell or min(cell) < 0 or max(cell) >= n:
            raise ValueError(f"trace_load: the cell {cell} names a node outside the {n} interface nodes")
        _k, rule = _cell_rule(P, cell)
        for w, phi in rule:
            qh = [sum(phi[b] * Q[ib][m] for b, ib in enumerate(cell)) for m in range(len(Q[0]))]
            for a, ia in enumerate(cell):
                for m in range(len(qh)):
                    f[ia][m] += w * phi[a] * qh[m]
    return [r if vector else r[0] for r in f]
