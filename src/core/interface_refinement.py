"""THE INTERFACE STATISTICS OF TWO SIDES ON THE COMMON REFINEMENT OF THEIR INTERFACE CELLS (decision D2).

GAMMA AND A SIDE'S INTERFACE CELLS. Gamma is the interface a side DECLARES, given here as straight pieces (2-D: a
segment of a declared leg or of its box face, or the line its interface lies on; 3-D: a rectangle of its box face, or
the coordinate plane its interface lies on; core.catalogue_inputs reads them from the side's config.json), or as the
arcs and planar faces of config.json "interface" (the last section of this module). The side's
interface cells are the boundary facets of its DECLARED cells (core.declared_cells: each a face of exactly one cell)
whose every node lies on one piece of Gamma, each with the cell it bounds (its owner, VTK order of the facet type) and
the outward unit normal of that owner there. Nothing is inferred from coordinates beyond the coordinate identity.

THE COMMON REFINEMENT of two such sets of cells: the intersections of a cell of one set with a cell of the other --
in 2-D, along each straight line of Gamma, the segments between consecutive vertices of either set's cells; on a
plane in 3-D, the convex polygons in which two face cells overlap (Sutherland-Hodgman clipping of the two convex
faces). Each sub-cell lies inside one interface cell of each set, hence inside one element of each side, where the
side's field (its own element's shape functions) and its own-element flux (the conormal of its own gradient, outward
for that element) are single-valued. Parts of one set that the other does not cover are returned and named.

THE INTEGRALS. Each sub-cell is integrated by the (k+2)-point Gauss rule of interface_stats.gauss_rule (k the larger
of the degrees compared): a segment by the line rule, a triangle by the conical product, a quadrilateral by the tensor
rule of its bilinear map, a polygon of more vertices by the triangles of a fan from its first vertex; each point
weighs the rule's weight times the sub-cell's Jacobian. In 2-D, along a straight facet of a cell with an affine or
multilinear map (the facet's own map is then linear) each side's trace is a polynomial of degree at most k, and so is
its own-element flux on an affine cell (on a multilinear cell the inverse Jacobian, and with it the flux, is rational
along the segment, and the rule is not exact for the flux there), so the squared jump or sum (degree 2k) is integrated
exactly by the k + 2 points (exact to degree 2k + 3); on a plane the same holds on every sub-cell of simplex faces (total
degree 2k; the conical product of k + 2 points is exact to 2k + 2) and on the rectangles two tensor-product faces with
edges along the plane's axes cut from each other (degree 2k in each axis). Where a tensor-product face of degree k meets
any other sub-cell (a triangle or polygon cut by a simplex face, or a face whose edges are not along the plane's axes),
its trace has total degree 2k and the integrand 4k, and the sub-cell takes the 2k + 1 points that integrate that exactly
(the conical product to 4k, the tensor rule of a quadrilateral's bilinear map to 4k + 1 in each variable); at k = 1 that
is the k + 2 points again. The resulting weights make interface_stats.norm the root mean
square over Gamma of the integrand, the L2(Gamma) norm divided by |Gamma|^(1/2), the normalisation of every
statistic (the pooled norm S of two peers). On matching meshes the sub-cells are the cells themselves and the points
are the Gauss points of the finest interface segments and quadrilateral faces the grader integrates with (on a
triangular face the conical product's points, not the grader's Gauss-Jacobi points).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from tools import interface_stats as IS

# the cell type of a sub-cell of degree k, for its (k+2)-point Gauss rule (interface_stats.gauss_rule)
_RULE_KEY = {"line": {1: (1, 2), 2: (1, 3)}, "tri": {1: (2, 3), 2: (2, 6)}, "quad": {1: (2, 4), 2: (2, 9)}}
# the tensor-product face types (a quadrilateral face of a hexahedron: Q1, Q2)
_TENSOR = ((2, 4), (2, 9))
# the number of vertices VTK lists first, by cell type
_VERTICES = {(1, 2): 2, (1, 3): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8,
             (3, 27): 8}


def _rule(kind: str, k: int):
    """(R, W): the (k+2)-point Gauss rule of a sub-cell of `kind` ("line", "tri", "quad") for degree k."""
    keys = _RULE_KEY[kind]
    if int(k) not in keys:
        raise ValueError(f"no Gauss rule of degree {k} for a {kind} (the declared cells are of degree 1 or 2)")
    return IS.gauss_rule(keys[int(k)], int(k))


# ── a side's interface cells ─────────────────────────────────────────────────────────────────────────────────────

@dataclass
class InterfaceCells:
    """One side's interface cells at one level: the boundary facets of its declared cells that lie on Gamma."""
    X: np.ndarray                         # (n, d) the side's nodes (its dump's rows)
    cells: list                           # its declared cells (VTK order)
    degree: int
    keys: list                            # cell type per cell
    facets: list                          # facet node index arrays (VTK order of the facet type)
    fkeys: list                           # facet type per facet
    owner: np.ndarray                     # the cell each facet bounds
    normal: np.ndarray                    # (nf, d) outward unit normal of each facet (out of its owner)
    piece: np.ndarray                     # the piece of Gamma each facet lies on
    tol: float                            # the coordinate identity (absolute)
    name: str = ""
    memo: dict = field(default_factory=dict)
    pieces: list | None = None            # the pieces of Gamma (piece indexes them)

    @property
    def d(self) -> int:
        return self.X.shape[1]

    def vertices(self, f: int) -> np.ndarray:
        return self.X[self.facets[f][:_VERTICES[self.fkeys[f]]]]


def _on_piece(X: np.ndarray, piece: dict, tol: float) -> np.ndarray:
    """Which nodes X lie on a piece of Gamma, at the absolute coordinate identity `tol`."""
    kind = piece["kind"]
    if kind == "group":                                  # coplanar flat pieces joined (join_smooth)
        on = np.zeros(len(X), bool)
        for m in piece["members"]:
            on |= _on_piece(X, m, tol)
        return on
    if kind in ("arc", "face"):                          # the pieces of a declared interface (pieces_of_domain)
        return _on_declared_piece(X, piece, tol)
    if kind in ("segment", "line"):
        c = np.asarray(piece["p0"] if kind == "segment" else piece["c"], float)
        t = (np.asarray(piece["p1"], float) - c) if kind == "segment" else np.asarray(piece["t"], float)
        L = float(np.linalg.norm(t))
        t = t / L
        n = np.array([-t[1], t[0]])
        rel = X - c
        on = np.abs(rel @ n) <= tol
        if kind == "segment":
            s = rel @ t
            on &= (s >= -tol) & (s <= L + tol)
        return on
    ax = int(piece["axis"])
    on = np.abs(X[:, ax] - float(piece["value"])) <= tol
    if kind == "rect":
        for k, (lo, hi) in zip([a for a in range(X.shape[1]) if a != ax], piece["ranges"]):
            on &= (X[:, k] >= float(lo) - tol) & (X[:, k] <= float(hi) + tol)
    return on


def interface_cells(X, cells, degree, pieces, tol, name="", exclude=None) -> tuple:
    """(InterfaceCells, None) or (None, why): the boundary facets of the declared `cells` (VTK order, of `degree`)
    of the nodes X whose every VERTEX lies on one of the `pieces` (dicts: {"kind": "segment", "p0", "p1"}, {"kind":
    "line", "c", "t"} and the arcs of pieces_of_domain in 2-D; {"kind": "rect", "axis", "value", "ranges"}, {"kind":
    "plane", "axis", "value"} and the faces of pieces_of_domain in 3-D), with their owners and outward normals; a facet
    whose vertices all lie on one of the `exclude` pieces is left out (the boundary check: the interface is not held).
    THE VERTICES DECIDE (curved-interface follow-up, 7 Nov 2026): a straight-sided facet lies on a flat piece with all
    its nodes when its vertices do, and on an arc the vertices are what an isoparametric map puts on the curve while
    its mid nodes may sit off it (NGSolve's Curve(k) leaves them 2.6e-5 .. 1.0e-7 off at maxh 0.4 .. 0.1). Pieces that
    continue one smooth curve are joined first (join_smooth)."""
    from core.declared_cells import _facet_tables
    X = np.asarray(X, float).reshape(len(X), -1)
    d = X.shape[1]
    if int(degree) < 1:
        return None, (f"its cells are of degree {degree}: the interface statistics read a field at its nodes by its "
                      f"own element's shape functions and its flux by their gradient (degree 1 or 2); a field "
                      f"constant on each cell has a zero gradient inside its cells")
    pieces = join_smooth(list(pieces), tol)
    masks = [_on_piece(X, p, tol) for p in pieces]
    off = [_on_piece(X, p, tol) for p in join_smooth(list(exclude or []), tol)]
    keys = [IS.cell_type(d, len(c), degree) for c in cells]
    tables: dict = {}
    seen: dict = {}                                   # sorted facet nodes -> [(nodes, facet key, owner, piece)]
    by_key: dict = {}
    for ci, key in enumerate(keys):
        by_key.setdefault(key, []).append(ci)
    for key, ids in by_key.items():
        conn = np.asarray([cells[i] for i in ids], int)
        if key not in tables:
            tables[key] = _facet_tables(key)
        for fk, loc in tables[key]:
            F = conn[:, loc]                                                   # (nc, nf)
            Fv = F[:, :_VERTICES[fk]]                                          # the facets' vertices
            gone = np.zeros(len(F), bool)
            for m in off:
                gone |= m[Fv].all(axis=1)
            for p, m in enumerate(masks):
                hit = np.flatnonzero(m[Fv].all(axis=1) & ~gone)
                for r in hit:
                    nodes = F[r]
                    seen.setdefault(tuple(sorted(int(i) for i in nodes)), []).append((nodes, fk, ids[r], p))
    facets, fkeys, owner, piece = [], [], [], []
    for tag, got in seen.items():
        owners = {g[2] for g in got}
        if len(owners) != 1:
            continue                                   # a face two cells share is no boundary facet
        nodes, fk, ci, p = got[0]
        facets.append(np.asarray(nodes, int))
        fkeys.append(fk)
        owner.append(ci)
        piece.append(p)
    if not facets:
        return None, "no boundary facet of its declared cells lies on its declared interface"
    normal = np.zeros((len(facets), d))
    for f, nodes in enumerate(facets):
        V = X[nodes[:_VERTICES[fkeys[f]]]]
        if d == 2:
            t = V[1] - V[0]
            n = np.array([t[1], -t[0]])
        elif len(V) == 3:
            n = np.cross(V[1] - V[0], V[2] - V[0])
        else:
            n = np.cross(V[2] - V[0], V[3] - V[1])
        ln = float(np.linalg.norm(n))
        if not ln > 0.0:
            return None, "an interface facet of its declared cells is degenerate (its vertices coincide)"
        n = n / ln
        oc = cells[owner[f]]
        cen = X[np.asarray(oc[:_VERTICES[keys[owner[f]]]], int)].mean(axis=0)
        side = float(n @ (cen - V.mean(axis=0)))
        if side == 0.0:
            return None, "an interface facet's own cell has its centroid on the interface"
        normal[f] = -n if side > 0.0 else n
    return InterfaceCells(X=X, cells=cells, degree=int(degree), keys=keys, facets=facets, fkeys=fkeys,
                          owner=np.asarray(owner, int), normal=normal, piece=np.asarray(piece, int), tol=float(tol),
                          name=name, pieces=list(pieces)), None


# ── the common refinement ────────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Refinement:
    """The exact Gauss rule of the common refinement of two sets of interface cells (refinement): its points, weights
    and the cell of each set that contains each point."""
    P: np.ndarray                         # (q, d)
    W: np.ndarray                         # (q,)
    fa: np.ndarray                        # (q,) the facet of set A containing the point
    fb: np.ndarray                        # (q,) the facet of set B
    n_sub: int                            # the number of sub-cells
    measure: float                        # |Gamma| covered by both
    # where each set is read when that is not P itself (a curved piece: its point on Gamma's normal line through P,
    # with its facet's isoparametric outward unit normal there); None on flat pieces (at): P, and each facet's normal
    Pa: np.ndarray | None = None
    Pb: np.ndarray | None = None
    Na: np.ndarray | None = None
    Nb: np.ndarray | None = None


def _fmt(p) -> str:
    return "(" + ", ".join(f"{float(c):.6g}" for c in p) + ")"


def _merge(iv, tol):
    out = []
    for lo, hi in sorted(iv):
        if out and lo <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _minus(iv, other, tol):
    """The parts of the merged intervals `iv` that the merged intervals `other` leave uncovered (longer than tol)."""
    out = []
    for lo, hi in iv:
        cur = lo
        for a, b in other:
            if b <= cur or a >= hi:
                continue
            if a - cur > tol:
                out.append((cur, a))
            cur = max(cur, b)
        if hi - cur > tol:
            out.append((cur, hi))
    return out


def _refine_2d(A: InterfaceCells, B: InterfaceCells, k: int, names) -> tuple:
    tol = max(A.tol, B.tol)
    lines: list = []                      # {"c", "t", "n", "A": [(lo, hi, f)], "B": [...]}
    for which, S in (("A", A), ("B", B)):
        for f in range(len(S.facets)):
            V = S.vertices(f)
            x0, x1 = V[0], V[1]
            hit = None
            for ln in lines:
                if abs(float(ln["n"] @ (x0 - ln["c"]))) <= tol and abs(float(ln["n"] @ (x1 - ln["c"]))) <= tol:
                    hit = ln
                    break
            if hit is None:
                t = (x1 - x0) / float(np.linalg.norm(x1 - x0))
                if t[0] < 0.0 or (t[0] == 0.0 and t[1] < 0.0):
                    t = -t
                hit = {"c": x0.copy(), "t": t, "n": np.array([-t[1], t[0]]), "A": [], "B": []}
                lines.append(hit)
            s0, s1 = float((x0 - hit["c"]) @ hit["t"]), float((x1 - hit["c"]) @ hit["t"])
            hit[which].append((min(s0, s1), max(s0, s1), f))
    R, Wr = _rule("line", k)
    P, W, fa, fb = [], [], [], []
    nsub, meas, uncovered = 0, 0.0, []
    for ln in lines:
        ia = sorted(ln["A"])
        ib = sorted(ln["B"])
        ua, ub = _merge([(a, b) for a, b, _f in ia], tol), _merge([(a, b) for a, b, _f in ib], tol)
        for who, gap in ((names[1], _minus(ua, ub, tol)), (names[0], _minus(ub, ua, tol))):
            for lo, hi in gap:
                uncovered.append(f"{who}'s interface cells do not cover {_fmt(ln['c'] + lo * ln['t'])} to "
                                 f"{_fmt(ln['c'] + hi * ln['t'])}")
        i = j = 0
        while i < len(ia) and j < len(ib):
            lo, hi = max(ia[i][0], ib[j][0]), min(ia[i][1], ib[j][1])
            if hi - lo > tol:
                L = hi - lo
                P.append(ln["c"][None, :] + (lo + R[:, 0] * L)[:, None] * ln["t"][None, :])
                W.append(Wr * L)
                fa.append(np.full(len(Wr), ia[i][2]))
                fb.append(np.full(len(Wr), ib[j][2]))
                nsub += 1
                meas += L
            if ia[i][1] < ib[j][1]:
                i += 1
            else:
                j += 1
    return P, W, fa, fb, nsub, meas, uncovered


def _plane_basis(piece: dict):
    """(e1, e2, n): the orthonormal basis of the plane of a DECLARED piece of Gamma, from its declaration (no snapping
    of a computed normal to an axis): a coordinate plane ("rect", "plane": its declared axis) gets its two other axes,
    in increasing order, and its axis as the normal; a face of a declared polyhedron its own unit normal (Newell's, from
    the declared vertices), the direction of its first edge and their cross product."""
    kind = piece.get("kind")
    if kind == "group":
        return _plane_basis(piece["plane"])
    if kind in ("rect", "plane"):
        ax = int(piece["axis"])
        e = np.eye(3)
        a, b = [i for i in range(3) if i != ax]
        return e[a], e[b], e[ax]
    n = np.asarray(piece["n"], float)
    n = n / np.linalg.norm(n)
    V = np.asarray(piece["V"], float)
    e1 = V[1] - V[0]
    e1 = e1 - (e1 @ n) * n
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1), n


def _area(poly) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _clip(subject: np.ndarray, clip: np.ndarray, tol: float) -> np.ndarray:
    """Sutherland-Hodgman: the part of the convex polygon `subject` inside the convex polygon `clip` (both
    counter-clockwise, (n, 2)); a vertex within `tol` of a clip edge counts as on it."""
    out = [p for p in subject]
    m = len(clip)
    for i in range(m):
        a, b = clip[i], clip[(i + 1) % m]
        e = b - a
        le = float(np.linalg.norm(e))
        inp, out = out, []
        if not inp:
            break
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            dp = float(e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0])) / le
            dq = float(e[0] * (q[1] - a[1]) - e[1] * (q[0] - a[0])) / le
            pin, qin = dp >= -tol, dq >= -tol
            if pin:
                out.append(p)
            if pin != qin:
                s = dp / (dp - dq)
                out.append(p + s * (q - p))
    if not out:
        return np.zeros((0, 2))
    P = [out[0]]
    for p in out[1:]:                                       # drop repeated vertices
        if np.max(np.abs(p - P[-1])) > tol:
            P.append(p)
    if len(P) > 1 and np.max(np.abs(P[-1] - P[0])) <= tol:
        P.pop()
    changed = True
    while changed and len(P) > 3:                           # drop vertices on the segment of their neighbours
        changed = False
        for j in range(len(P)):
            a, p, b = P[j - 1], P[j], P[(j + 1) % len(P)]
            e = b - a
            le = float(np.linalg.norm(e))
            if le > 0.0 and abs(float(e[0] * (p[1] - a[1]) - e[1] * (p[0] - a[0]))) / le <= tol:
                P.pop(j)
                changed = True
                break
    return np.asarray(P, float)


def _rule_n(kind: str, n: int):
    """(R, W): the n-point Gauss-Legendre rule of the reference quadrilateral (tensor) or triangle (conical product,
    as interface_stats.gauss_rule builds it, exact to total degree 2n - 2)."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    s, ws = 0.5 * (x + 1.0), 0.5 * w
    u, v = (a.ravel() for a in np.meshgrid(s, s, indexing="ij"))
    W = np.outer(ws, ws).ravel()
    if kind == "quad":
        return np.column_stack([u, v]), W
    return np.column_stack([u, (1.0 - u) * v]), W * (1.0 - u)


def _aligned(poly: np.ndarray, tol: float) -> bool:
    """Every edge of the polygon (plane coordinates) lies along one of the plane's two axes."""
    e = np.roll(poly, -1, axis=0) - poly
    return bool(np.all(np.min(np.abs(e), axis=1) <= tol))


def _polygon_rule(poly: np.ndarray, k: int, n: int | None = None) -> tuple:
    """(points (q, 2), weights (q,)) of the (k+2)-point Gauss rule of a convex polygon (counter-clockwise), or of the
    n-point rule where `n` is given: a triangle by the conical product, a quadrilateral by the tensor rule of its
    bilinear map, more vertices by the triangles of a fan from its first vertex."""
    if len(poly) == 4:
        R, Wr = _rule("quad", k) if n is None else _rule_n("quad", n)
        phi, dphi = IS.shape((2, 4), R)
        x = phi @ poly
        J = np.einsum("nd,qnm->qdm", poly, dphi)
        return x, Wr * np.abs(np.linalg.det(J))
    R, Wr = _rule("tri", k) if n is None else _rule_n("tri", n)
    phi, _d = IS.shape((2, 3), R)
    pts, wts = [], []
    for i in range(1, len(poly) - 1):
        T = poly[[0, i, i + 1]]
        a = abs(_area(T))
        pts.append(phi @ T)
        wts.append(Wr * 2.0 * a)
    return np.vstack(pts), np.concatenate(wts)


def _refine_3d(A: InterfaceCells, B: InterfaceCells, k: int, names) -> tuple:
    from scipy.spatial import cKDTree
    tol = max(A.tol, B.tol)
    planes: list = []                     # {"c", "n", "e1", "e2", "A": [(poly2, f)], "B": [...]}
    for which, S in (("A", A), ("B", B)):
        for f in range(len(S.facets)):
            V = S.vertices(f)
            hit = None
            for pl in planes:
                if np.all(np.abs((V - pl["c"]) @ pl["n"]) <= tol):
                    hit = pl
                    break
            if hit is None:
                pc = S.pieces[int(S.piece[f])] if getattr(S, "pieces", None) is not None else None
                if pc is None or pc.get("kind") not in ("rect", "plane", "face", "group"):
                    raise ValueError("a 3-D interface cell lies on no declared plane piece of the interface")
                e1, e2, n = _plane_basis(pc)                                      # the declared plane's own axes
                hit = {"c": V[0].copy(), "n": n, "e1": e1, "e2": e2, "A": [], "B": []}
                planes.append(hit)
            # the face's vertices in the plane's coordinates (VTK lists a face's vertices round it), counter-clockwise
            poly = np.column_stack([(V - hit["c"]) @ hit["e1"], (V - hit["c"]) @ hit["e2"]])
            if _area(poly) < 0.0:
                poly = poly[::-1]
            hit[which].append((poly, f))
    P, W, fa, fb = [], [], [], []
    nsub, meas, uncovered = 0, 0.0, []
    for pl in planes:
        pa, pb = pl["A"], pl["B"]
        covered_a = np.zeros(len(pa))
        covered_b = np.zeros(len(pb))
        if pa and pb:
            cb = np.asarray([p.mean(axis=0) for p, _f in pb])
            rb = np.asarray([np.max(np.linalg.norm(p - p.mean(axis=0), axis=1)) for p, _f in pb])
            tree = cKDTree(cb)
            rmax = float(rb.max())
            for i, (poly_a, f_a) in enumerate(pa):
                ca = poly_a.mean(axis=0)
                ra = float(np.max(np.linalg.norm(poly_a - ca, axis=1)))
                for j in tree.query_ball_point(ca, ra + rmax + tol):
                    if np.linalg.norm(cb[j] - ca) > ra + rb[j] + tol:
                        continue
                    poly_b, f_b = pb[j]
                    lo = np.maximum(poly_a.min(axis=0), poly_b.min(axis=0))
                    hi = np.minimum(poly_a.max(axis=0), poly_b.max(axis=0))
                    if np.any(hi - lo <= tol):
                        continue
                    cut = _clip(poly_a, poly_b, tol)
                    if len(cut) < 3:
                        continue
                    ar = _area(cut)
                    per = float(np.sum(np.linalg.norm(cut - np.roll(cut, -1, axis=0), axis=1)))
                    if ar <= tol * per:
                        continue
                    # a tensor-product face (trace of total degree 2k) on a sub-cell that is not a rectangle along
                    # the axes of both faces: the 2k + 1 points that integrate its degree-4k integrand exactly
                    tensor = A.fkeys[f_a] in _TENSOR or B.fkeys[f_b] in _TENSOR
                    rect = len(cut) == 4 and _aligned(cut, tol) and all(
                        S.fkeys[f] not in _TENSOR or _aligned(pg, tol) for S, f, pg in ((A, f_a, poly_a),
                                                                                        (B, f_b, poly_b)))
                    x2, w = _polygon_rule(cut, k, None if (not tensor or rect) else 2 * int(k) + 1)
                    P.append(pl["c"][None, :] + x2[:, :1] * pl["e1"][None, :] + x2[:, 1:] * pl["e2"][None, :])
                    W.append(w)
                    fa.append(np.full(len(w), f_a))
                    fb.append(np.full(len(w), f_b))
                    nsub += 1
                    meas += ar
                    covered_a[i] += ar
                    covered_b[j] += ar
        for who, own, cov in ((names[1], pa, covered_a), (names[0], pb, covered_b)):
            for (poly, _f), c in zip(own, cov):
                per = float(np.sum(np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1)))
                if _area(poly) - c > tol * per:
                    lo3 = pl["c"] + poly.min(axis=0)[0] * pl["e1"] + poly.min(axis=0)[1] * pl["e2"]
                    hi3 = pl["c"] + poly.max(axis=0)[0] * pl["e1"] + poly.max(axis=0)[1] * pl["e2"]
                    uncovered.append(f"{who}'s interface cells do not cover the face cell from {_fmt(lo3)} to "
                                     f"{_fmt(hi3)} ({_area(poly) - c:.3g} of its {_area(poly):.3g})")
    return P, W, fa, fb, nsub, meas, uncovered


def refinement(A: InterfaceCells, B: InterfaceCells, k: int, names=("side A", "side B")) -> tuple:
    """(Refinement, None) or (None, why): the Gauss rule of the common refinement of A's and B's interface cells that
    integrates the statistics exactly (the (k+2)-point rule; 2k + 1 points where a tensor-product face meets a sub-cell
    that is not a rectangle along its axes); None, naming the uncovered part, when the two do not cover each other
    (`names` the two sets' names in the message)."""
    if A.d != B.d:
        return None, f"the two sides' interfaces are {A.d}-D and {B.d}-D"
    if _arc_info(A) or _arc_info(B):                     # a curved piece of Gamma (decision C1)
        return _refinement_with_arcs(A, B, k, names)
    got = (_refine_2d if A.d == 2 else _refine_3d)(A, B, k, names)
    P, W, fa, fb, nsub, meas, uncovered = got
    if uncovered:
        more = f" (and {len(uncovered) - 3} more)" if len(uncovered) > 3 else ""
        return None, "the two sides' interfaces do not cover each other: " + "; ".join(uncovered[:3]) + more
    if not nsub:
        return None, "the two sides' interface cells do not overlap"
    return Refinement(P=np.vstack(P), W=np.concatenate(W), fa=np.concatenate(fa), fb=np.concatenate(fb),
                      n_sub=nsub, measure=meas), None


def on_own_cells(S: InterfaceCells, k: int | None = None) -> tuple:
    """(Refinement of S with itself, (facet shape values (q, n_f) per point, grouped by facet type)): the (k+2)-point
    Gauss rule of S's own interface cells (k their degree), points mapped by each facet's isoparametric map, for data
    given at the cells' nodes (the facets' shape functions at the points come with it)."""
    k = S.degree if k is None else int(k)
    if _arc_info(S):                                     # a curved piece of Gamma (decision C1)
        return _on_own_cells_with_arcs(S, k)
    P, W, F, PHI = [], [], [], []
    groups: dict = {}
    for f, fk in enumerate(S.fkeys):
        groups.setdefault(fk, []).append(f)
    for fk, ids in groups.items():
        R, Wr = IS.gauss_rule(fk, k)
        phi, dphi = IS.shape(fk, R)
        C = np.asarray([S.facets[f] for f in ids], int)                        # (c, n_f)
        Jm = IS._jacobian_measure(S.X[C], dphi)                                 # (c, q)
        P.append(np.einsum("qn,cnd->cqd", phi, S.X[C]).reshape(-1, S.d))
        W.append((Wr[None, :] * Jm).reshape(-1))
        F.append(np.repeat(np.asarray(ids, int), len(Wr)))
        PHI.append((np.tile(phi, (len(ids), 1)), C, len(Wr)))
    ref = Refinement(P=np.vstack(P), W=np.concatenate(W), fa=np.concatenate(F), fb=np.concatenate(F),
                     n_sub=len(S.facets), measure=float(np.concatenate(W).sum()))
    return ref, PHI


def nodal_on_facets(PHI, values: np.ndarray, absolute: bool = False) -> np.ndarray:
    """Values (q, m) at the points of on_own_cells of data given at the nodes of its cells (`values` (n, m),
    indexed like the side's nodes): each facet's shape functions times its nodes' values. `absolute`: instead
    sum_a |phi_a| |v_a| (q, 1), what rounding each nodal value by eps of itself moves the value by, at most eps times
    it."""
    V = np.asarray(values, float)
    V = V.reshape(len(V), -1)
    if absolute:
        V = np.linalg.norm(V, axis=1)[:, None]
    out = []
    for phi, C, nq in PHI:
        Vc = V[C]                                                               # (c, n_f, m)
        ph = phi.reshape(len(C), nq, -1)
        out.append(np.einsum("cqn,cnm->cqm", np.abs(ph) if absolute else ph, Vc).reshape(-1, V.shape[1]))
    return np.vstack(out)


# ── the interface cell a given point lies in ─────────────────────────────────────────────────────────────────────

def facets_at(S: InterfaceCells, P: np.ndarray, tol: float | None = None) -> tuple:
    """((facet of each point (q,), the point on that facet (q, d)), None) or (None, why): the interface cell of S each
    point P (q, d) lies in, at the absolute coordinate identity `tol` (S.tol when None): on its straight segment
    between its two vertices (2-D), or within `tol` of its plane and inside the convex polygon of its vertices (3-D).
    Each point is moved onto its cell (its closest point on the segment, its foot on the plane), which moves it by at
    most `tol`, since printed coordinates carry their rounding. Where a point lies on two cells (a vertex or edge they
    share, where the trace is single-valued), the first is taken. Nothing is inferred: a point on no cell is named."""
    from scipy.spatial import cKDTree
    P = np.atleast_2d(np.asarray(P, float))
    tol = S.tol if tol is None else float(tol)
    nf = len(S.facets)
    V = [S.vertices(f) for f in range(nf)]
    cen = np.asarray([v.mean(axis=0) for v in V])
    rad = max(float(np.max(np.linalg.norm(v - c, axis=1))) for v, c in zip(V, cen))
    cand = cKDTree(cen).query_ball_point(P, rad + tol)
    face = np.full(len(P), -1, int)
    Q = P.copy()
    for i, fs in enumerate(cand):
        for f in sorted(fs):
            v = V[f]
            if S.d == 2:
                t = v[1] - v[0]
                L2 = float(t @ t)
                s = float((P[i] - v[0]) @ t) / L2
                L = L2 ** 0.5
                foot = v[0] + min(max(s, 0.0), 1.0) * t
                if s < -tol / L or s > 1.0 + tol / L or float(np.linalg.norm(P[i] - foot)) > tol:
                    continue
                Q[i] = foot
            else:
                n = np.cross(v[1] - v[0], v[2] - v[0])
                n = n / float(np.linalg.norm(n))
                h = float((P[i] - v[0]) @ n)
                if abs(h) > tol:
                    continue
                x = P[i] - h * n
                m = len(v)
                if any(float(np.cross(v[(a + 1) % m] - v[a], x - v[a]) @ n)
                       < -tol * float(np.linalg.norm(v[(a + 1) % m] - v[a])) for a in range(m)):
                    continue
                Q[i] = x
            face[i] = f
            break
    if np.any(face < 0):
        bad = P[int(np.flatnonzero(face < 0)[0])]
        return None, f"its interface point {_fmt(bad)} lies on none of its interface cells"
    return (face, Q), None


def foot_vertices(S: InterfaceCells, Q: np.ndarray, facets) -> np.ndarray:
    """(q, d): per point Q (q, d) on its facet's chord, the chord facets_at moves a point onto (2-D: the segment between
    the facet's two vertices; 3-D: the plane of its first three vertices), sum_i |w_i| |V_i,c| per coordinate c, w the
    weights of Q in those vertices (Q = sum_i w_i V_i, sum_i w_i = 1): what printing each vertex coordinate by e of
    itself moves the chord at Q by along axis c, at most e times it (to first order)."""
    Q = np.atleast_2d(np.asarray(Q, float))
    out = np.zeros_like(Q)
    for i, f in enumerate(np.asarray(facets, int)):
        V = S.vertices(int(f))
        if S.d == 2:
            t = V[1] - V[0]
            s = float((Q[i] - V[0]) @ t) / float(t @ t)
            w, Vw = np.array([1.0 - s, s]), V[:2]
        else:
            A = np.column_stack([V[1] - V[0], V[2] - V[0]])
            lam = np.linalg.lstsq(A, Q[i] - V[0], rcond=None)[0]
            w, Vw = np.array([1.0 - lam[0] - lam[1], lam[0], lam[1]]), V[:3]
        out[i] = np.abs(w) @ np.abs(Vw)
    return out


# ── a side's own field at points of its interface cells ──────────────────────────────────────────────────────────

def _invert(X: np.ndarray, key: tuple, conn: np.ndarray, P: np.ndarray, tol: float, hess: bool = False,
            reach: bool = False):
    """(phi (q, n), physical shape gradients (q, n, d)) at points P (q, d) in the cells conn (q, n) of type `key`:
    each cell's isoparametric map inverted by Newton's method, by THE ONE INVERSION of core.declared_cells
    (_invert_maps: at most p + 1 steps, p = sys.float_info.mant_dig the bits of a double's significand, its derived
    bound; a point stops when its step is within the coordinate identity `tol` in reference units, or as no preimage
    when its step stops falling or its Jacobian is singular; math review of 7 Nov 2026, second pass, C3). ValueError
    when a point has not converged, lies outside its cell at that identity (declared_cells._inside), or is mapped
    farther than `tol` from where it is. `hess`: also the shape functions' second derivatives with respect to the
    physical coordinates (q, n, d, d) (_physical_hessians). `reach`: the three, the third None without `hess`, and
    then THE DISTANCE THE INVERSION REACHED, |x(r) - P| per coordinate (q, d): how far the computed image of the
    reference point it stopped at lies from the point."""
    from core.declared_cells import _inside, _invert_maps
    Xc = X[conn]                                                                # (q, n, d)
    m = key[0]
    r, conv, tref = _invert_maps(key, Xc, P, tol)
    phi, dphi = IS.shape(key, r)
    J = np.einsum("qnd,qnm->qdm", Xc, dphi)
    x = np.einsum("qn,qnd->qd", phi, Xc)
    inside = conv & _inside(key, r, tref) & (np.max(np.abs(x - P), axis=1) <= tol)
    if not inside.all():
        bad = int(np.flatnonzero(~inside)[0])
        raise ValueError(f"the point {_fmt(P[bad])} of an interface cell lies outside the cell it bounds")
    grad = np.einsum("qnm,qmd->qnd", dphi, np.linalg.inv(J)) if m == X.shape[1] else None
    if not hess and not reach:
        return phi, grad
    H = _physical_hessians(key, r, Xc, dphi, J) if hess and m == X.shape[1] else None
    return (phi, grad, H, np.abs(x - P)) if reach else (phi, grad, H)


def _lagrange_1d_d2(t: np.ndarray, k: int) -> np.ndarray:
    """Second derivatives (q, k + 1) of the 1-D Lagrange basis on the nodes j/k, j = 0..k, at points t (q,)
    (interface_stats._lagrange_1d's basis): L_j = prod_c (t - t_c) / den over the other nodes c, so L_j'' is the sum
    over ordered pairs a != b of them of prod_(c != a, b) (t - t_c), over den."""
    nodes = np.arange(k + 1) / k
    D2 = np.zeros((len(t), k + 1))
    for j in range(k + 1):
        others = [nodes[i] for i in range(k + 1) if i != j]
        den = np.prod([nodes[j] - o for o in others])
        acc = np.zeros(len(t))
        for a in range(len(others)):
            for b in range(len(others)):
                if a != b:
                    rest = [others[c] for c in range(len(others)) if c not in (a, b)]
                    acc = acc + (np.prod([t - o for o in rest], axis=0) if rest else 1.0)
        D2[:, j] = acc / den
    return D2


def _shape_hessians(key: tuple, R) -> np.ndarray:
    """(q, n, m, m): the second derivatives of the Lagrange shape functions of cell type `key` (interface_stats.shape's
    basis, node by node in VTK order) with respect to the reference coordinates, at the reference points R (q, m).
    A simplex's basis is a product of factors linear in the barycentric coordinates (its Hessian: the sum over ordered
    pairs of factors of their gradients' outer product times the other factors); a tensor cell's is a product of 1-D
    Lagrange polynomials, one per reference axis."""
    m, n = key
    R = np.asarray(R, float).reshape(-1, m)
    q = len(R)
    k = IS._DEGREE[key]
    ref = np.asarray(IS.REFERENCE_NODES[key], float)
    H = np.zeros((q, n, m, m))
    if key in IS._SIMPLEX:
        lam = np.column_stack([1.0 - R.sum(axis=1), R])                         # (q, m + 1)
        dlam = np.vstack([-np.ones(m), np.eye(m)])                               # (m + 1, m)
        for a in range(n):
            alpha = np.rint(k * np.concatenate([[1.0 - ref[a].sum()], ref[a]])).astype(int)
            facs, dfacs = [], []
            for i in range(m + 1):
                for l in range(alpha[i]):
                    facs.append((k * lam[:, i] - l) / (l + 1))
                    dfacs.append(k / (l + 1) * dlam[i])
            for f in range(len(facs)):
                for g in range(len(facs)):
                    if f != g:
                        rest = [facs[c] for c in range(len(facs)) if c not in (f, g)]
                        pr = np.prod(rest, axis=0) if rest else np.ones(q)
                        H[:, a] += pr[:, None, None] * np.outer(dfacs[f], dfacs[g])[None]
        return H
    idx = np.rint(ref * k).astype(int)
    V, D = zip(*[IS._lagrange_1d(R[:, d], k) for d in range(m)])
    D2 = [_lagrange_1d_d2(R[:, d], k) for d in range(m)]
    for a in range(n):
        for i in range(m):
            for j in range(m):
                fac = np.ones(q)
                for d in range(m):
                    fac = fac * (D2[d][:, idx[a, d]] if i == j == d else
                                 D[d][:, idx[a, d]] if d in (i, j) else V[d][:, idx[a, d]])
                H[:, a, i, j] = fac
    return H


def _physical_hessians(key: tuple, r: np.ndarray, Xc: np.ndarray, dphi: np.ndarray, J: np.ndarray) -> np.ndarray:
    """(q, n, d, d): the second derivatives of the shape functions with respect to the physical coordinates at the
    reference points r of cells Xc (q, n, d) with map Jacobians J (q, d, d), dphi (q, n, d) their reference gradients.
    From d phi / d r_k = sum_e (d phi / d x_e) (d x_e / d r_k), differentiated once more:
    H_x = J^-T (H_r - sum_e (d phi / d x_e) d^2 x_e / d r^2) J^-1, the map's second derivatives d^2 x / d r^2 =
    sum_a X_a H_r(phi_a) (zero on an affine cell)."""
    Hr = _shape_hessians(key, r)                                                 # (q, n, d, d)
    G = np.linalg.inv(J)                                                         # (q, d, d): d r_k / d x_i
    gp = np.einsum("qnk,qki->qni", dphi, G)                                      # physical gradients
    T = np.einsum("qne,qnkl->qekl", Xc, Hr)                                      # the map's second derivatives
    corr = Hr - np.einsum("qne,qekl->qnkl", gp, T)
    return np.einsum("qki,qlj,qnkl->qnij", G, G, corr)


def evaluate(S: InterfaceCells, U: np.ndarray, P: np.ndarray, facet_of: np.ndarray, grad: bool = True,
             hess: bool = False) -> dict:
    """The side's own field U (n, m) at points P (q, d) of its interface cells `facet_of` (q,): {"value" (q, m),
    "grad" (q, m, d), "vb" (q,) sum_a |phi_a| |u_a|, "gb" (q,) sum_a |grad phi_a| |u_a|} (vb and gb: what a rounding
    of each nodal value by eps of itself moves the value and the gradient by, at most eps times them), each from the
    cell the point's facet bounds (its shape functions there). `hess`: also "hess" (q, m, d, d), the field's second
    derivatives in the physical coordinates, "xb" (q, d), sum_a |phi_a| |X_a,c| per coordinate c: what rounding
    each printed node coordinate by eps of itself moves the point of the cell's map at the same reference point by,
    at most eps times it, and "reach" (q, d), the distance the inversion reached (_invert): the computed image of the
    reference point read against the point."""
    U = np.asarray(U, float).reshape(len(S.X), -1)
    q = len(P)
    out = {"value": np.full((q, U.shape[1]), np.nan), "grad": np.full((q, U.shape[1], S.d), np.nan),
           "vb": np.zeros(q), "gb": np.zeros(q)}
    if hess:
        out["hess"] = np.full((q, U.shape[1], S.d, S.d), np.nan)
        out["xb"] = np.zeros((q, S.d))
        out["reach"] = np.zeros((q, S.d))
    cell = S.owner[np.asarray(facet_of, int)]
    by: dict = {}
    for i, c in enumerate(cell):
        by.setdefault(S.keys[int(c)], []).append(i)
    Ua = np.linalg.norm(U, axis=1)
    for key, idx in by.items():
        idx = np.asarray(idx, int)
        conn = np.asarray([S.cells[int(c)] for c in cell[idx]], int)
        got = _invert(S.X, key, conn, P[idx], S.tol, hess=hess, reach=hess)
        phi, gphi = got[0], got[1]
        Uc = U[conn]                                                            # (q, n, m)
        out["value"][idx] = np.einsum("qn,qnm->qm", phi, Uc)
        out["vb"][idx] = np.einsum("qn,qn->q", np.abs(phi), Ua[conn])
        if grad:
            out["grad"][idx] = np.einsum("qnd,qnm->qmd", gphi, Uc)
            out["gb"][idx] = np.einsum("qn,qn->q", np.linalg.norm(gphi, axis=2), Ua[conn])
        if hess:
            out["xb"][idx] = np.einsum("qn,qnd->qd", np.abs(phi), np.abs(S.X[conn]))
            out["reach"][idx] = got[3]
            if got[2] is not None:
                out["hess"][idx] = np.einsum("qnij,qnm->qmij", got[2], Uc)
    return out



# ── CURVED AND TILTED PIECES OF A DECLARED GAMMA (decision C1, 6 Nov 2026) ──────────────────────────────────────────
#
# GAMMA DECLARED WITH THE PIECES OF AN OUTER BOUNDARY. A side may declare its interface in config.json "interface", in
# the format of its outer "boundary" and read by the same reader (tools.boundary_omega.domain_of_boundary): in 2-D loops
# of segments and circular arcs, in 3-D planar convex faces of any orientation (pieces_of_domain). Each piece has a
# parametrisation gamma(p), a unit normal n_Gamma and its measure: a segment its arc length (the straight piece
# interface_legs gives), an arc its angle theta about its centre c with ds = R dtheta, a face orthonormal coordinates
# in its plane. A side's interface cells are, as for every piece, the boundary facets of its declared cells whose every
# node lies on one piece at the coordinate identity (on an arc: | |x - c| - R | <= tol, the node's angle inside the
# arc's turn).
#
# FLAT PIECES (segments, faces of any orientation): the facets lie in Gamma, a side is read at gamma(p) itself, and the
# common refinement, its quadrature and its exactness are those of the module text above (a face's plane need not be a
# coordinate plane: _plane_basis gives any plane its two in-plane axes).
#
# ARCS. Where Gamma is curved a side's isoparametric facets do not lie in it: they lie within O(h^(k+1)) of it. A side
# is read at the point x_s(theta) where its own discrete interface meets Gamma's normal line through gamma(theta), the
# ray from c through gamma(theta) (the normal line within the reach of the circle, Federer 1959, where the nearest-point
# projection onto it is single-valued); its facet's local coordinate there is found by Newton's method, safeguarded by
# bisection (rtsafe, Press et al. 2007, Numerical Recipes, sec. 9.4), and the iteration stops when its step moves the
# point by at most the coordinate identity. The normal line meets a facet once when the facet's angle about c is
# strictly monotone along it ((x(xi) - c) x x'(xi) of one sign, a polynomial checked exactly) and the facet subtends
# less than half a turn; it meets the side's discrete interface once when, in addition, no two of its facets' angle
# intervals overlap. A side whose cells fail this is NOT_CHECKABLE with that reason (its cells are too coarse for the
# arc): there is no fallback. The common refinement on an arc is the set of sub-intervals between consecutive vertex
# angles of either side's facets; each takes the (k+2)-point Gauss rule in theta, its weights times R. The flux is each
# side's own conormal flux through the outward unit normal of its own facet at its point (the isoparametric facet
# normal J^-T N / |J^-T N|, J the Jacobian of the owner cell's map and N the outward unit normal of the reference
# face). THE QUADRATURE ON AN ARC. Along a sub-interval each side's point, field and normal are smooth functions of
# theta but not polynomials, so the (k+2)-point rule is not exact there. On an integrand of size O(1) (a trace's or a
# flux's norm) its relative error is O(h^(2k+4)) (the rule integrates the Taylor polynomial of degree 2k + 3 in theta
# exactly; measured 6.0 at k = 1 and 7.9 at k = 2); the mass matrix of a curved isoparametric edge, whose |J| is no
# polynomial, carries O(h^4) (interface_stats). On the squared jump and the
# squared flux sum, small differences of two sides' non-polynomial functions of theta, it falls more slowly (measured
# O(h^4) at k = 1 and 2, about O(h^2) on a superconvergent flux sum); it still falls with h, and the statistic's
# relative error with it, so it cannot move an observed order in the limit (CURVED_INTERFACES_v1.md has the numbers).

def pieces_of_domain(dom) -> list:
    """The pieces of Gamma of a declared interface, the output of tools.boundary_omega.domain_of_boundary (the reader
    of config.json "boundary" and "interface"): a 2-D segment {"kind": "segment", "p0", "p1"} (the piece interface_legs
    gives), a circular arc {"kind": "arc", "c", "R", "t0", "dl", "p0", "p1"} (centre, radius, start angle, signed turn
    angle, end points), a planar convex face {"kind": "face", "V", "n", "c", "m"} (its corners, unit normal, centroid
    and the inward in-plane unit normal of each edge, from boundary_omega._pieces). Each with its "measure"."""
    out = []
    if dom[0] == "polygon":
        for loop in dom[1]:
            for e in loop:
                p, q = np.asarray(e[0], float), np.asarray(e[1], float)
                if len(e) == 2:
                    out.append({"kind": "segment", "p0": p, "p1": q, "measure": float(np.linalg.norm(q - p))})
                    continue
                c, dl = np.asarray(e[2], float), float(e[3])
                R = float(np.hypot(*(p - c)))
                out.append({"kind": "arc", "c": c, "R": R, "t0": float(np.arctan2(p[1] - c[1], p[0] - c[0])),
                            "dl": dl, "p0": p, "p1": q, "measure": R * abs(dl)})
        return out
    from tools.boundary_omega import _pieces
    for (_kind, ncorner), par in _pieces(dom):
        par = np.asarray(par, float)
        n, c = par[0:3], par[3:6]
        m = np.asarray([par[6 + 6 * i:9 + 6 * i] for i in range(ncorner)])
        V = np.asarray([par[9 + 6 * i:12 + 6 * i] for i in range(ncorner)])
        area = 0.5 * float(np.linalg.norm(np.cross(V, np.roll(V, -1, axis=0)).sum(axis=0)))
        out.append({"kind": "face", "V": V, "n": n, "c": c, "m": m, "measure": area})
    return out


def piece_measure(piece: dict) -> float | None:
    """The measure of a declared piece: a segment's length, an arc's R |turn|, a face's area, a rectangle's area, a
    group's sum; None for an unbounded line or plane."""
    kind = piece.get("kind")
    if kind == "segment":
        return float(np.linalg.norm(np.asarray(piece["p1"], float) - np.asarray(piece["p0"], float)))
    if kind == "arc":
        return float(piece["R"]) * abs(float(piece["dl"]))
    if kind == "face":
        return float(piece["measure"])
    if kind == "rect":
        return float(np.prod([float(hi) - float(lo) for lo, hi in piece["ranges"]]))
    if kind == "group":
        got = [piece_measure(m) for m in piece["members"]]
        return None if any(g is None for g in got) else float(sum(got))
    return None


def _corners(piece: dict) -> np.ndarray:
    """The corners of a flat 3-D piece (a face's vertices, a rectangle's four corners)."""
    if piece["kind"] == "face":
        return np.asarray(piece["V"], float)
    ax, val = int(piece["axis"]), float(piece["value"])
    (a0, a1), (b0, b1) = [tuple(map(float, r)) for r in piece["ranges"]]
    others = [i for i in range(3) if i != ax]
    out = []
    for u, v in ((a0, b0), (a1, b0), (a1, b1), (a0, b1)):
        c = np.zeros(3)
        c[ax], c[others[0]], c[others[1]] = val, u, v
        out.append(c)
    return np.asarray(out)


def join_smooth(pieces: list, tol: float) -> list:
    """PIECES THAT CONTINUE ONE SMOOTH CURVE ARE ONE CURVE (curved-interface decision D2, 7 Nov 2026): two segments
    that share an end and lie on one straight line beyond it, or two arcs that share an end and lie on one circle (the
    same centre and radius) turning the same way, are joined into one segment or one arc, until no two can be; in 3-D,
    flat pieces (faces, rectangles) that lie in one plane and share two corners are one group, on which a facet lies when
    its vertices lie in its members. So a circle declared as two arcs, or a line declared in two legs, holds the facets
    that cross the junction. Declared data only: the pieces' own ends, centres and planes, at the absolute coordinate
    identity `tol`."""
    out = [dict(p) for p in pieces]

    def same(a, b):
        return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))) <= tol

    def flip(p):
        q = dict(p)
        q["p0"], q["p1"] = p["p1"], p["p0"]
        if p["kind"] == "arc":
            q["t0"] = float(np.arctan2(p["p1"][1] - p["c"][1], p["p1"][0] - p["c"][0]))
            q["dl"] = -float(p["dl"])
        return q

    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            a = out[i]
            if a.get("kind") not in ("segment", "arc"):
                continue
            for j in range(i + 1, len(out)):
                b = out[j]
                if b.get("kind") != a["kind"] or a.get("data_id") != b.get("data_id"):
                    continue                                   # another kind of piece, or other boundary data
                if a["kind"] == "arc" and not (same(a["c"], b["c"]) and abs(float(a["R"]) - float(b["R"])) <= tol):
                    continue
                for aa in (a, flip(a)):
                    for bb in (b, flip(b)):
                        if not same(aa["p1"], bb["p0"]):
                            continue
                        if aa["kind"] == "segment":
                            p0, m, p1 = (np.asarray(x, float) for x in (aa["p0"], aa["p1"], bb["p1"]))
                            t = (p1 - p0) / float(np.linalg.norm(p1 - p0))
                            off = float(abs((m - p0)[0] * t[1] - (m - p0)[1] * t[0]))
                            if off > tol or float((m - p0) @ (p1 - m)) <= 0.0:
                                continue                       # not one straight line beyond the shared end
                            joined = {**aa, "p0": p0, "p1": p1, "measure": float(np.linalg.norm(p1 - p0))}
                        else:
                            if np.sign(aa["dl"]) != np.sign(bb["dl"]) or abs(aa["dl"] + bb["dl"]) > 2.0 * np.pi + \
                                    tol / float(aa["R"]):
                                continue                       # turning back, or more than the whole circle
                            joined = {**aa, "dl": float(aa["dl"]) + float(bb["dl"]), "p1": bb["p1"],
                                      "measure": float(aa["R"]) * abs(float(aa["dl"]) + float(bb["dl"]))}
                        out[i] = joined
                        del out[j]
                        changed = True
                        break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
    # 3-D: coplanar flat pieces sharing two corners form one group
    flat = [k for k, p in enumerate(out) if p.get("kind") in ("face", "rect")]
    if len(flat) > 1:
        parent = {k: k for k in flat}

        def root(k):
            while parent[k] != k:
                k = parent[k]
            return k
        info = {}
        for k in flat:
            C = _corners(out[k])
            e1, e2, n = _plane_basis(out[k])
            info[k] = (C, n, float(n @ C[0]))
        for x in flat:
            for y in flat:
                if x >= y:
                    continue
                Cx, nx, ox = info[x]
                Cy, ny, oy = info[y]
                if 1.0 - abs(float(nx @ ny)) > IS.REL_FLOOR or np.max(np.abs(Cy @ nx - ox)) > tol or \
                        out[x].get("data_id") != out[y].get("data_id"):
                    continue
                shared = sum(1 for c in Cy if np.min(np.max(np.abs(Cx - c), axis=1)) <= tol)
                if shared >= 2:
                    parent[root(y)] = root(x)
        groups: dict = {}
        for k in flat:
            groups.setdefault(root(k), []).append(k)
        if any(len(g) > 1 for g in groups.values()):
            keep = [p for k, p in enumerate(out) if k not in parent]
            for g in groups.values():
                if len(g) == 1:
                    keep.append(out[g[0]])
                else:
                    first = out[g[0]]
                    keep.append({**{q: v for q, v in first.items() if q in ("g", "data_id", "name")},
                                 "kind": "group", "members": [out[k] for k in g], "plane": first,
                                 "measure": sum(piece_measure(out[k]) or 0.0 for k in g)})
            out = keep
    return out


def _on_declared_piece(X: np.ndarray, piece: dict, tol: float) -> np.ndarray:
    """Which nodes X lie on an arc or a face of a declared Gamma, at the absolute coordinate identity `tol`: on an
    arc | |x - c| - R | <= tol with the node's angle inside the arc's turn (to tol / R); on a face within tol of its
    plane and of the inside of each of its edges."""
    if piece["kind"] == "arc":
        rel = X[:, :2] - np.asarray(piece["c"], float)
        R = float(piece["R"])
        on = np.abs(np.hypot(rel[:, 0], rel[:, 1]) - R) <= tol
        s = 1.0 if piece["dl"] > 0 else -1.0
        phi = np.mod(s * (np.arctan2(rel[:, 1], rel[:, 0]) - piece["t0"]), 2.0 * np.pi)
        at = tol / R
        return on & ((phi <= abs(piece["dl"]) + at) | (phi >= 2.0 * np.pi - at))
    on = np.abs((X - piece["c"]) @ piece["n"]) <= tol
    for m, V in zip(piece["m"], piece["V"]):
        on &= (X - V) @ m >= -tol
    return on


def at(ref: Refinement, which: str) -> tuple:
    """(points, facets, normals) where set `which` ("a" or "b") of a refinement is read: on flat pieces the points P
    themselves and normals None (each facet's own normal); on an arc each set's own point on Gamma's normal line and its
    facet's isoparametric outward unit normal there."""
    if which == "a":
        return (ref.P if ref.Pa is None else ref.Pa), ref.fa, ref.Na
    return (ref.P if ref.Pb is None else ref.Pb), ref.fb, ref.Nb


def piece_normal(S: InterfaceCells, f: int, x) -> np.ndarray:
    """Gamma's unit normal at the node x of facet f, oriented like the facet's outward normal: the facet's normal on a
    flat piece, the radial direction on an arc."""
    pc = None if S.pieces is None else S.pieces[int(S.piece[f])]
    if pc is None or pc.get("kind") != "arc":
        return S.normal[f]
    v = np.asarray(x, float) - np.asarray(pc["c"], float)
    v = v / np.linalg.norm(v)
    return v if float(v @ S.normal[f]) > 0.0 else -v


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _wrap(a):
    """An angle (array) in [-pi, pi)."""
    return np.mod(np.asarray(a, float) + np.pi, 2.0 * np.pi) - np.pi


def _facet_on_arc(S: InterfaceCells, f: int, pc: dict) -> dict:
    """The angle interval facet f of S spans about the centre of its arc piece: {"lo", "hi"} (lo in [-pi, pi), hi - lo
    its sweep), "sigma" (+1 when its angle increases from its first node to its second), "a0" (its first node's angle),
    "why" (why the normal lines of the arc do not meet it exactly once, else None)."""
    c = np.asarray(pc["c"], float)
    Xf = S.X[S.facets[f]] - c                                   # VTK line order: end, end[, mid]
    e0, e1 = Xf[0], Xf[1]
    why = None
    if len(Xf) == 2:                                            # (x - c) x x' = e0 x (e1 - e0), one number
        g = [float(_cross(e0, e1))]
        sweep = float(np.arctan2(_cross(e0, e1), e0 @ e1))
        halves = [sweep]
    else:                                                       # x - c = A + B xi + C xi^2: g quadratic in xi
        m = Xf[2]
        A, B, C = e0, -3.0 * e0 - e1 + 4.0 * m, 2.0 * e0 + 2.0 * e1 - 4.0 * m
        g0, g1, g2 = float(_cross(A, B)), 2.0 * float(_cross(A, C)), float(_cross(B, C))
        g = [g0, g0 + g1 + g2]
        if g2 != 0.0 and 0.0 < -g1 / (2.0 * g2) < 1.0:
            xs = -g1 / (2.0 * g2)
            g.append(g0 + g1 * xs + g2 * xs * xs)
        halves = [float(np.arctan2(_cross(e0, m), e0 @ m)), float(np.arctan2(_cross(m, e1), m @ e1))]
        sweep = sum(halves)
    sigma = 1.0 if all(v > 0.0 for v in g) else (-1.0 if all(v < 0.0 for v in g) else 0.0)
    if sigma == 0.0:
        why = "its angle about the arc's centre does not change monotonically along it"
    elif any(np.sign(h) != sigma for h in halves) or abs(sweep) >= np.pi:
        why = "it subtends half a turn or more about the arc's centre"
    a0 = float(np.arctan2(e0[1], e0[0]))
    lo = a0 + min(sweep, 0.0)
    lo_w = float(_wrap(lo))
    return {"lo": lo_w, "hi": lo_w + abs(sweep), "sigma": sigma, "a0": a0, "sweep": sweep, "why": why}


def _arc_info(S: InterfaceCells) -> dict:
    """{facet: its arc interval (_facet_on_arc), with its piece's centre "c" and radius "R"} of S's facets on arcs of
    a declared Gamma (empty when it has none)."""
    if "arcs" in S.memo:
        return S.memo["arcs"]
    out: dict = {}
    if S.pieces is not None and S.d == 2 and any(p.get("kind") == "arc" for p in S.pieces):
        for f in range(len(S.facets)):
            pc = S.pieces[int(S.piece[f])]
            if pc.get("kind") == "arc":
                out[f] = {**_facet_on_arc(S, f, pc), "c": np.asarray(pc["c"], float), "R": float(pc["R"])}
    S.memo["arcs"] = out
    return out


def _on_ray(S: InterfaceCells, F: np.ndarray, th: np.ndarray, c: np.ndarray) -> tuple:
    """(xi (q,), x (q, 2)): the local coordinate and the point of facet F[i] of S where the ray from c at angle th[i]
    (Gamma's normal line within its reach) meets it. Newton's method on F(xi) = e_perp . (x(xi) - c), safeguarded by
    bisection on the bracket [0, 1] (rtsafe, Numerical Recipes sec. 9.4: a Newton step that leaves the bracket or does
    not halve the step before last is replaced by a bisection, so the bracket shrinks at least every other step); it
    stops where the step moves the point by at most the coordinate identity S.tol. ValueError when the ray meets no
    point of the facet (it was not in the facet's angle interval)."""
    info = _arc_info(S)
    q = len(F)
    xi, x = np.zeros(q), np.zeros((q, 2))
    for fk in sorted({S.fkeys[int(f)] for f in F}):
        sel = np.flatnonzero(np.asarray([S.fkeys[int(f)] == fk for f in F]))
        Xf = np.asarray([S.X[S.facets[int(F[i])]] for i in sel])               # (s, n_f, 2)
        sig = np.asarray([info[int(F[i])]["sigma"] for i in sel])
        a0 = np.asarray([info[int(F[i])]["a0"] for i in sel])
        sw = np.asarray([info[int(F[i])]["sweep"] for i in sel])
        t = th[sel]
        ep = np.column_stack([-np.sin(t), np.cos(t)])
        r = np.clip(_wrap(t - a0) / sw, 0.0, 1.0)                              # the angle's linear interpolant
        lo, hi = np.zeros(len(sel)), np.ones(len(sel))
        dxold = np.ones(len(sel))
        # rtsafe halves the bracket at least every other step, and [0, 1] holds at most 2^p doubles (p the
        # significand's bits): 2 p + 2 steps pin xi to the arithmetic's resolution, whatever the identity
        cap = 2 * (np.finfo(float).nmant + 1) + 2
        live = np.ones(len(sel), bool)
        for _it in range(cap):
            phi, dphi = IS.shape(fk, r[:, None])
            xx = np.einsum("sn,snd->sd", phi, Xf)
            dx = np.einsum("sn,snd->sd", dphi[:, :, 0], Xf)
            Fv = sig * np.einsum("sd,sd->s", ep, xx - c)
            dF = sig * np.einsum("sd,sd->s", ep, dx)
            lo = np.where(Fv < 0.0, r, lo)
            hi = np.where(Fv > 0.0, r, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                newton = r - Fv / dF
                ok = (dF > 0.0) & (newton > lo) & (newton < hi) & (np.abs(2.0 * Fv) <= np.abs(dxold * dF))
            new = np.where(ok, newton, 0.5 * (lo + hi))
            new = np.where(Fv == 0.0, r, new)
            step = new - r
            dxold = np.where(live, step, dxold)
            moved = np.abs(step) * np.linalg.norm(dx, axis=1)
            r = np.where(live, new, r)
            live &= ~((moved <= S.tol) | ((hi - lo) * np.linalg.norm(dx, axis=1) <= S.tol))
            if not live.any():
                break
        phi, _d = IS.shape(fk, r[:, None])
        xx = np.einsum("sn,snd->sd", phi, Xf)
        off = np.abs(np.einsum("sd,sd->s", ep, xx - c))
        along = np.einsum("sd,sd->s", np.column_stack([np.cos(t), np.sin(t)]), xx - c)
        bad = live | (off > S.tol) | (along <= 0.0)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"Gamma's normal line at the angle {float(t[i]):.6g} about ({_fmt(c)[1:-1]}) meets none "
                             f"of {S.name or 'the side'}'s interface cells")
        xi[sel], x[sel] = r, xx
    return xi, x


def _iso_normal(S: InterfaceCells, F: np.ndarray, xi: np.ndarray) -> np.ndarray:
    """The outward unit normal of each facet F[i] at its local coordinate xi[i]: J^-T N / |J^-T N|, J the Jacobian of
    its owner cell's isoparametric map there and N the outward unit normal of the reference face the facet is the
    image of (the isoparametric facet normal, outward for either orientation of the cell's map)."""
    from core.declared_cells import _facet_tables
    memo = S.memo.setdefault("face_ref", {})
    out = np.zeros((len(F), S.d))
    for i, f in enumerate(np.asarray(F, int)):
        f = int(f)
        if f not in memo:
            o = int(S.owner[f])
            key = S.keys[o]
            cell = np.asarray(S.cells[o], int)
            nodes = set(int(v) for v in S.facets[f])
            loc = next(lc for _fk, lc in _facet_tables(key) if set(int(v) for v in cell[lc]) == nodes)
            ref = np.asarray(IS.REFERENCE_NODES[key], float)
            order = [int(np.flatnonzero(cell[loc] == v)[0]) for v in S.facets[f][:2]]
            r0, r1 = ref[loc][order[0]], ref[loc][order[1]]
            fixed = [d for d in range(key[0]) if abs(float(r0[d]) - float(r1[d])) <= IS.REL_FLOOR
                     and np.all(np.abs(ref[loc][:, d] - r0[d]) <= IS.REL_FLOOR)]
            if fixed:
                N = np.zeros(key[0])
                N[fixed[0]] = 1.0 if r0[fixed[0]] > 0.5 else -1.0
            else:                                                             # a simplex's slanted face
                N = np.ones(key[0]) / np.sqrt(key[0])
            memo[f] = (key, cell, r0, r1, N)
        key, cell, r0, r1, N = memo[f]
        r = r0 + float(xi[i]) * (r1 - r0)
        _phi, dphi = IS.shape(key, r[None, :])
        J = S.X[cell].T @ dphi[0]                                             # (d, m)
        n = np.linalg.solve(J.T, N)
        out[i] = n / np.linalg.norm(n)
    return out


class _Sub:
    """The facets `idx` of a set of interface cells, numbered 0.. (for the flat pieces of a Gamma that also has
    arcs)."""

    def __init__(self, S: InterfaceCells, idx):
        self.S, self.idx = S, np.asarray(idx, int)
        self.facets = [S.facets[i] for i in self.idx]
        self.fkeys = [S.fkeys[i] for i in self.idx]
        self.normal = S.normal[self.idx] if len(self.idx) else np.zeros((0, S.d))
        self.tol, self.X, self.d, self.degree = S.tol, S.X, S.d, S.degree

    def vertices(self, f: int) -> np.ndarray:
        return self.S.vertices(int(self.idx[f]))


def _arc_groups(sets) -> tuple:
    """([{"c", "R", <key>: [facets]}], None) or (None, why): the arc facets of each set (key, name, cells, facets)
    grouped by their circle (centres and radii one at the coordinate identity), or why a facet is not met exactly once
    by the normal lines of its arc."""
    groups: list = []
    for key, nm, S, fs in sets:
        info = _arc_info(S)
        for f in fs:
            a = info[f]
            if a["why"]:
                V = S.vertices(f)
                return None, (f"{nm}'s interface cell from {_fmt(V[0])} to {_fmt(V[1])} is not met exactly once by "
                              f"Gamma's normal lines: {a['why']} (its cells are too coarse for the arc)")
            hit = next((g for g in groups
                        if np.max(np.abs(g["c"] - a["c"])) <= S.tol and abs(g["R"] - a["R"]) <= S.tol), None)
            if hit is None:
                hit = {"c": a["c"], "R": a["R"]}
                groups.append(hit)
            hit.setdefault(key, []).append(f)
    return groups, None


def _intervals(S: InterfaceCells, fs, at_: float, who: str, c, R) -> tuple:
    """(lo, hi, facets) sorted by lo, or why two of S's facets on one circle overlap in angle (the normal line meets
    both)."""
    info = _arc_info(S)
    fs = np.asarray(sorted(fs, key=lambda f: info[f]["lo"]), int)
    lo = np.asarray([info[int(f)]["lo"] for f in fs])
    hi = np.asarray([info[int(f)]["hi"] for f in fs])
    run = np.maximum.accumulate(hi)
    clash = np.flatnonzero(lo[1:] < run[:-1] - at_)
    if len(fs) and lo[0] + 2.0 * np.pi < run[-1] - at_:
        clash = np.append(clash, len(fs) - 1)
    if len(clash):
        th = float(lo[int(clash[0]) + 1] if int(clash[0]) + 1 < len(fs) else lo[0])
        return None, (f"Gamma's normal line at {_fmt(c + R * np.array([np.cos(th), np.sin(th)]))} meets more than one "
                      f"of {who}'s interface cells (its cells overlap along the arc, or are too coarse for it)")
    return (lo, hi, fs), None


def _circle_union(lo, hi, at_: float) -> list:
    """The union of angle intervals [lo, hi] on the circle as merged intervals of [-pi, pi]."""
    iv = []
    for a, b in zip(lo, hi):
        if b > np.pi:
            iv += [(float(a), float(np.pi)), (float(-np.pi), float(b - 2.0 * np.pi))]
        else:
            iv.append((float(a), float(b)))
    return _merge(iv, at_)


def _refine_arcs(A: InterfaceCells, ia, B: InterfaceCells, ib, k: int, names) -> tuple:
    """The common refinement of the arc facets ia of A and ib of B: (P, W, fa, fb, Pa, Pb, Na, Nb, n_sub, measure,
    uncovered, None) or a 12-tuple whose last entry says why it cannot be built."""
    fail = (None,) * 11
    groups, why = _arc_groups([("A", names[0], A, ia), ("B", names[1], B, ib)])
    if groups is None:
        return fail + (why,)
    Rl, Wl = _rule("line", k)
    P, W, fa, fb, Pa, Pb, Na, Nb = [], [], [], [], [], [], [], []
    nsub, meas, uncovered = 0, 0.0, []
    tol = max(A.tol, B.tol)
    for g in groups:
        c, R = g["c"], g["R"]
        at_ = tol / R
        got = {}
        for key, S, who in (("A", A, names[0]), ("B", B, names[1])):
            iv, why = _intervals(S, g.get(key, []), at_, who, c, R)
            if iv is None:
                return fail + (why,)
            got[key] = iv
        (la, ha, fa_), (lb, hb, fb_) = got["A"], got["B"]
        ua, ub = _circle_union(la, ha, at_), _circle_union(lb, hb, at_)
        for who, gap in ((names[1], _minus(ua, ub, at_)), (names[0], _minus(ub, ua, at_))):
            for lo, hi in gap:
                ends = [c + R * np.array([np.cos(t), np.sin(t)]) for t in (lo, hi)]
                uncovered.append(f"{who}'s interface cells do not cover {_fmt(ends[0])} to {_fmt(ends[1])}")
        TH, FA, FB, WW = [], [], [], []
        for i in range(len(fa_)):
            for s in (-2.0 * np.pi, 0.0, 2.0 * np.pi):
                j0 = int(np.searchsorted(hb + s, la[i], side="right"))
                j1 = int(np.searchsorted(lb + s, ha[i], side="left"))
                for j in range(j0, j1):
                    lo, hi = max(la[i], lb[j] + s), min(ha[i], hb[j] + s)
                    if hi - lo <= at_:
                        continue
                    TH.append(lo + Rl[:, 0] * (hi - lo))
                    WW.append(Wl * (hi - lo) * R)
                    FA.append(np.full(len(Wl), fa_[i]))
                    FB.append(np.full(len(Wl), fb_[j]))
                    nsub += 1
                    meas += (hi - lo) * R
        if not TH:
            continue
        th, faa, fbb = np.concatenate(TH), np.concatenate(FA), np.concatenate(FB)
        P.append(c[None, :] + R * np.column_stack([np.cos(th), np.sin(th)]))
        W.append(np.concatenate(WW))
        fa.append(faa)
        fb.append(fbb)
        for S, ff, PP, NN in ((A, faa, Pa, Na), (B, fbb, Pb, Nb)):
            xi, x = _on_ray(S, ff, th, c)
            PP.append(x)
            NN.append(_iso_normal(S, ff, xi))
    return P, W, fa, fb, Pa, Pb, Na, Nb, nsub, meas, uncovered, None


def _refinement_with_arcs(A: InterfaceCells, B: InterfaceCells, k: int, names) -> tuple:
    """refinement() for a Gamma with arcs: its flat pieces as for any Gamma (_refine_2d on their facets), its arcs by
    _refine_arcs; each set read at its own point (Refinement.Pa, Pb) with its own normal (Na, Nb)."""
    arc_a, arc_b = sorted(_arc_info(A)), sorted(_arc_info(B))
    flat_a = [f for f in range(len(A.facets)) if f not in set(arc_a)]
    flat_b = [f for f in range(len(B.facets)) if f not in set(arc_b)]
    P, W, fa, fb, Pa, Pb, Na, Nb = [], [], [], [], [], [], [], []
    nsub, meas, uncovered = 0, 0.0, []
    if flat_a or flat_b:
        sa, sb = _Sub(A, flat_a), _Sub(B, flat_b)
        p, w, a_, b_, n_, m_, u_ = _refine_2d(sa, sb, k, names)
        for pp, ww, aa, bb in zip(p, w, a_, b_):
            ga, gb = sa.idx[aa], sb.idx[bb]
            P.append(pp)
            W.append(ww)
            fa.append(ga)
            fb.append(gb)
            Pa.append(pp)
            Pb.append(pp)
            Na.append(A.normal[ga])
            Nb.append(B.normal[gb])
        nsub, meas, uncovered = nsub + n_, meas + m_, uncovered + u_
    if arc_a or arc_b:
        got = _refine_arcs(A, arc_a, B, arc_b, k, names)
        if got[-1] is not None:
            return None, got[-1]
        for lst, add in zip((P, W, fa, fb, Pa, Pb, Na, Nb), got[:8]):
            lst += add
        nsub, meas, uncovered = nsub + got[8], meas + got[9], uncovered + got[10]
    if uncovered:
        more = f" (and {len(uncovered) - 3} more)" if len(uncovered) > 3 else ""
        return None, "the two sides' interfaces do not cover each other: " + "; ".join(uncovered[:3]) + more
    if not nsub:
        return None, "the two sides' interface cells do not overlap"
    return Refinement(P=np.vstack(P), W=np.concatenate(W), fa=np.concatenate(fa), fb=np.concatenate(fb),
                      n_sub=nsub, measure=meas, Pa=np.vstack(Pa), Pb=np.vstack(Pb), Na=np.vstack(Na),
                      Nb=np.vstack(Nb)), None


def _on_own_cells_with_arcs(S: InterfaceCells, k: int) -> tuple:
    """on_own_cells() for a Gamma with arcs: on a flat piece each facet's isoparametric map, as there; on an arc the
    (k+2)-point rule in theta over each facet's angle interval, its weights times R, the facet read at its point on
    Gamma's normal line (its shape functions there for data at its nodes) with its isoparametric normal."""
    info = _arc_info(S)
    who = S.name or "the side"
    groups, why = _arc_groups([("S", who, S, sorted(info))])
    if groups is None:
        raise ValueError(why)
    for g in groups:
        iv, why = _intervals(S, g.get("S", []), S.tol / g["R"], who, g["c"], g["R"])
        if iv is None:
            raise ValueError(why)
    P, W, F, PHI, N = [], [], [], [], []
    by: dict = {}
    for f, fk in enumerate(S.fkeys):
        by.setdefault((f in info, fk), []).append(f)
    for (curved, fk), ids in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        C = np.asarray([S.facets[f] for f in ids], int)                         # (c, n_f)
        if not curved:
            R, Wr = IS.gauss_rule(fk, k)
            phi, dphi = IS.shape(fk, R)
            Jm = IS._jacobian_measure(S.X[C], dphi)
            P.append(np.einsum("qn,cnd->cqd", phi, S.X[C]).reshape(-1, S.d))
            W.append((Wr[None, :] * Jm).reshape(-1))
            F.append(np.repeat(np.asarray(ids, int), len(Wr)))
            PHI.append((np.tile(phi, (len(ids), 1)), C, len(Wr)))
            N.append(np.repeat(S.normal[np.asarray(ids, int)], len(Wr), axis=0))
            continue
        Rl, Wl = _rule("line", k)
        th = np.concatenate([info[f]["lo"] + Rl[:, 0] * (info[f]["hi"] - info[f]["lo"]) for f in ids])
        w = np.concatenate([Wl * (info[f]["hi"] - info[f]["lo"]) * info[f]["R"] for f in ids])
        ff = np.repeat(np.asarray(ids, int), len(Wl))
        xi = np.zeros(len(th))
        x = np.zeros((len(th), S.d))
        for g in groups:                                                       # one centre per circle
            sel = np.flatnonzero(np.isin(ff, g.get("S", [])))
            if len(sel):
                xi[sel], x[sel] = _on_ray(S, ff[sel], th[sel], g["c"])
        P.append(x)
        W.append(w)
        F.append(ff)
        PHI.append((IS.shape(fk, xi[:, None])[0], C, len(Wl)))
        N.append(_iso_normal(S, ff, xi))
    Pv = np.vstack(P)
    Nv = np.vstack(N)
    ref = Refinement(P=Pv, W=np.concatenate(W), fa=np.concatenate(F), fb=np.concatenate(F), n_sub=len(S.facets),
                     measure=float(np.concatenate(W).sum()), Pa=Pv, Pb=Pv, Na=Nv, Nb=Nv)
    return ref, PHI
