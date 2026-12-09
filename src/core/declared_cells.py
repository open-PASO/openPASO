"""THE CELLS A RESULT DECLARES, and a field evaluated by its own elements through them.

Every check that needs the measure a point stands for, a mesh size, or a field's value or gradient between its nodes
reads the cells the result DECLARES; nothing is inferred from the coordinates (no Delaunay triangulation, no linear
interpolant, no nearest node). A level's cells come from

  * cells_level<k>.json beside field_level<k>.csv (and its step files): {"degree": k, "cells": [[...], ...]}, each
    cell its node indices into the dump's data rows (0 the first row after the header), in VTK node order;
  * a result file that carries them (a VTU or a mesh file meshio reads: its cells, in VTK node order);
  * an export (exports.json "cells", "degree" and "cell_dim": its cells' node indices into its "coordinates").

A cell's type follows from its node count, its degree and its dimension (tools.interface_stats.cell_type and its
REFERENCE_NODES). `Elements` evaluates a nodal field at points by the shape functions of an own cell containing
each point (its isoparametric map inverted by Newton's method, containment at the coordinate identity), and gives
the (k+2)-point Gauss rule of the cells for integrals over the domain. `facets` gives the cells' faces that lie on a
face of the domain (their nodes in VTK order of the facet type), whose nodal weights are the boundary's.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tools import interface_stats as IS


class CellsUndeclared(ValueError):
    """The cells a check needs are not declared (the message says what is missing)."""


# meshio's cell types, read in VTK node order (meshio's own order for these types is VTK's)
MESHIO_TYPES = {"triangle": (2, 3), "triangle6": (2, 6), "quad": (2, 4), "quad9": (2, 9), "tetra": (3, 4),
                "tetra10": (3, 10), "hexahedron": (3, 8), "hexahedron27": (3, 27)}


def cells_file(dump: Path) -> Path:
    """The cells file of a field dump: cells_level<k>.json beside field_level<k>.csv (a step file
    field_level<k>_step<n>.csv shares its level's)."""
    import re
    m = re.match(r"field_level(\d+)", Path(dump).name)
    if not m:
        raise CellsUndeclared(f"{Path(dump).name} is not a field_level<k> dump")
    return Path(dump).parent / f"cells_level{m.group(1)}.json"


# A DEGREE-0 LEVEL (P0: one value per cell, constant on it): its cells file states "vertices", the vertex coordinates,
# and "cells", the vertex lists of the linear cells (VTK order), and its field_level<k>.csv has one row per cell, in the
# order of "cells". A P0 field has no value at its cells' boundaries and no gradient inside them.
P0_SAYS = "a degree-0 field (one value per cell) has no trace and no gradient inside its cells"


def _cells_json(dump: Path) -> tuple:
    path = cells_file(dump)
    if not path.is_file():
        raise CellsUndeclared(f"{path.name} is missing beside {Path(dump).name}: the level declares no cells "
                              f"({{\"degree\": k, \"cells\": [[node indices in VTK order], ...]}})")
    try:
        d = json.loads(path.read_text() or "{}")
    except (OSError, ValueError) as exc:
        raise CellsUndeclared(f"{path.name} cannot be read: {exc}") from None
    if not isinstance(d, dict) or "cells" not in d or "degree" not in d:
        raise CellsUndeclared(f"{path.name} states no \"cells\" and \"degree\"")
    return path, d


def read_cells(dump: Path, n_rows: int, dim: int, p0: bool = False) -> tuple:
    """(cells, degree) the level of `dump` declares (cells_file), checked against its `n_rows` data rows and its
    dimension `dim`. A degree-0 level (P0_SAYS) is read where the caller takes its vertices (`p0`, read_vertices):
    its cells index the vertices, and the dump has one row per cell. CellsUndeclared naming what is missing or does
    not fit."""
    path, d = _cells_json(dump)
    if d.get("degree") == 0 and not isinstance(d.get("degree"), bool):
        if not p0:
            raise CellsUndeclared(f"{path.name} declares a degree-0 level (one value per cell, its cells the vertex "
                                  f"lists of its \"vertices\"), which this reader does not take")
        V = read_vertices(dump, dim)
        cells, degree = checked(d.get("cells"), 0, len(V), dim, path.name)
        if len(cells) != n_rows:
            raise CellsUndeclared(f"{path.name} declares {len(cells)} cells of degree 0, and {Path(dump).name} has "
                                  f"{n_rows} rows: a degree-0 field has one row per cell, in the order of \"cells\"")
        return cells, degree
    return checked(d.get("cells"), d.get("degree"), n_rows, dim, path.name)


def read_vertices(dump: Path, dim: int) -> np.ndarray:
    """The vertex coordinates (n, dim) a degree-0 level's cells file states ("vertices"). CellsUndeclared when it
    states none that fit."""
    path, d = _cells_json(dump)
    V = d.get("vertices")
    try:
        V = np.asarray(V, float)
    except (TypeError, ValueError):
        raise CellsUndeclared(f"{path.name}: its \"vertices\" are not rows of numbers") from None
    if V.ndim != 2 or V.shape[1] != dim or not len(V) or not np.isfinite(V).all():
        raise CellsUndeclared(f"{path.name} states no \"vertices\" of {dim} finite coordinates each: a degree-0 level "
                              f"lists its vertices there, and its cells index them")
    return V


def rows_beyond_why(cells, n_rows: int) -> str:
    """'' unless a cell indexes a row its dump does not have (E6, development round 3, 18 Nov 2026), else which: the
    first cell and index outside 0 .. n_rows - 1, and, where the indices run from 1 to n_rows, that they are a code's
    1-based node ids (a cells file indexes the dump's rows from 0). Measured: a dump whose 8-node cells were FEBio's
    1-based ids was refused as "no cell of 8 nodes in dimension 2", and the index was never named."""
    lo = min(min(c) for c in cells)
    hi = max(max(c) for c in cells)
    if lo >= 0 and hi < n_rows:
        return ""
    ci, i = next((k, j) for k, c in enumerate(cells) for j in c if j < 0 or j >= n_rows)
    return (f"cell {ci} names row {i} of a dump of {n_rows} rows: a cells file indexes the dump's rows from 0 to "
            f"{n_rows - 1}" + (f" (its indices run from 1 to {n_rows}: a code's 1-based node ids, so the dump's row k is "
                               f"index k - 1)" if lo == 1 and hi == n_rows else ""))


def checked(cells, degree, n_nodes: int, dim: int, where: str) -> tuple:
    """(cells as lists of ints, degree) after checking every cell against its n_nodes nodes and its dimension."""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise CellsUndeclared(f"{where}: its \"degree\" is not a whole number ({degree!r})")
    if not isinstance(cells, list) or not cells:
        raise CellsUndeclared(f"{where}: its \"cells\" is not a non-empty list of node index lists")
    out = []
    for c in cells:
        if not isinstance(c, (list, tuple)) or not c or not all(isinstance(i, int) and not isinstance(i, bool)
                                                                 for i in c):
            raise CellsUndeclared(f"{where}: the cell {c!r} is not a list of node indices")
        if min(c) < 0 or max(c) >= n_nodes:
            raise CellsUndeclared(f"{where}: the cell {list(c)} names a node outside its {n_nodes} nodes ("
                                  + rows_beyond_why(cells, n_nodes) + ")")
        try:
            IS.cell_type(dim, len(c), degree)
        except ValueError as exc:
            raise CellsUndeclared(f"{where}: {exc}") from None
        out.append([int(i) for i in c])
    return out, int(degree)


def from_meshio(cells, dim: int) -> tuple:
    """(cells, degree) of a mesh's cells of dimension `dim` ([(meshio type, connectivity)]), VTK order; one degree."""
    out, degs = [], set()
    for typ, conn in cells:
        key = MESHIO_TYPES.get(str(typ))
        if key is None or key[0] != dim:
            continue
        deg = IS._DEGREE[key]
        degs.add(deg)
        out += [[int(i) for i in row] for row in np.asarray(conn)]
    if not out:
        raise CellsUndeclared(f"the file carries no {dim}-D cells of a type read here ({', '.join(MESHIO_TYPES)})")
    if len(degs) != 1:
        raise CellsUndeclared(f"the file's cells are of several degrees ({sorted(degs)})")
    return out, degs.pop()


# ── the faces of the declared cells ──────────────────────────────────────────────────────────────────────────────

def _facet_tables(key: tuple) -> list:
    """[(facet type key, [local node indices in the facet type's VTK order])] of a cell type: the nodes with one
    reference coordinate at 0 or 1 (and, for a simplex, those with the coordinates summing to 1), ordered by the
    facet's free reference coordinates (an exact match of rational node positions)."""
    m, n = key
    ref = np.asarray(IS.REFERENCE_NODES[key], float)
    faces = []
    for d in range(m):
        for v in (0.0, 1.0):
            if v == 1.0 and key in IS._SIMPLEX:
                continue
            faces.append((np.isclose(ref[:, d], v, rtol=0, atol=IS.REL_FLOOR), [e for e in range(m) if e != d]))
    if key in IS._SIMPLEX:
        faces.append((np.isclose(ref.sum(axis=1), 1.0, rtol=0, atol=IS.REL_FLOOR), list(range(1, m))))
    out = []
    for mask, free in faces:
        local = np.flatnonzero(mask)
        fk = (m - 1, len(local))
        if fk not in IS.REFERENCE_NODES:
            continue
        sub = ref[local][:, free] if free else np.zeros((len(local), 0))
        order = []
        for r in IS.REFERENCE_NODES[fk]:
            hit = [i for i, p in enumerate(sub) if np.all(np.abs(p - np.asarray(r, float)) <= IS.REL_FLOOR)]
            if len(hit) != 1:
                break
            order.append(int(local[hit[0]]))
        if len(order) == len(local):
            out.append((fk, order))
    return out


def facets(X, cells, degree, on) -> list:
    """The faces of the declared cells whose every node satisfies `on` (a boolean per node: on a face of the domain),
    as node index lists in VTK order of the facet type (dimension d - 1), each face once."""
    X = np.asarray(X, float).reshape(len(X), -1)
    on = np.asarray(on, bool)
    seen, out = set(), []
    tables: dict = {}
    for c in cells:
        key = IS.cell_type(X.shape[1], len(c), degree)
        if key not in tables:
            tables[key] = _facet_tables(key)
        for _fk, loc in tables[key]:
            nodes = [int(c[i]) for i in loc]
            if all(on[i] for i in nodes):
                tag = tuple(sorted(nodes))
                if tag not in seen:
                    seen.add(tag)
                    out.append(nodes)
    return out


# ── a field evaluated by its own elements ────────────────────────────────────────────────────────────────────────

class Elements:
    """A level's declared cells (VTK order, one degree), for evaluating its nodal fields at points by its own shape
    functions and for the (k+2)-point Gauss rule of its cells. Degree 0 (P0): the cells are the vertex lists of their
    linear cells and a field has one row per cell, constant on it (its gradient zero)."""

    def __init__(self, X, cells, degree, digits=None):
        self.X = np.asarray(X, float).reshape(len(X), -1)
        self.d = self.X.shape[1]
        self.degree = int(degree)
        self.groups = {}
        for ci, c in enumerate(cells):
            key = IS.cell_type(self.d, len(c), degree)
            g = self.groups.setdefault(key, {"ids": [], "conn": []})
            g["ids"].append(ci)
            g["conn"].append([int(i) for i in c])
        for g in self.groups.values():
            g["ids"] = np.asarray(g["ids"], int)
            g["conn"] = np.asarray(g["conn"], int)
        ext = float(np.ptp(self.X, axis=0).max()) or 1.0
        self.ident = IS.coord_tol(digits, ext, self.X)      # the coordinate identity (interface_stats, one definition)
        self.n_cells = len(cells)

    # the cells' boxes, for the candidates of a point (a search structure, not a rule)
    def _candidates(self, key, P):
        g = self.groups[key]
        Xc = self.X[g["conn"]]                                           # (c, n, d)
        lo, hi = Xc.min(axis=1) - self.ident, Xc.max(axis=1) + self.ident
        from scipy.spatial import cKDTree
        centre = 0.5 * (lo + hi)
        rad = float(np.max(np.linalg.norm(hi - lo, axis=1))) * 0.5
        tree = cKDTree(centre)
        cand = tree.query_ball_point(P, rad + self.ident)
        lens = np.fromiter((len(c) for c in cand), int, count=len(cand))
        if not lens.sum():
            return []
        pi = np.repeat(np.arange(len(P)), lens)
        ci = np.fromiter((c for cs in cand for c in cs), int, count=int(lens.sum()))
        ok = np.all((P[pi] >= lo[ci]) & (P[pi] <= hi[ci]), axis=1)
        return list(zip(pi[ok].tolist(), ci[ok].tolist()))

    def locate(self, P):
        """(cell index (-1 where no own cell contains the point), reference coordinates (p, d)) of points P."""
        P = np.asarray(P, float).reshape(-1, self.d)
        cell = np.full(len(P), -1, int)
        R = np.full((len(P), self.d), np.nan)
        for key, g in self.groups.items():
            pairs = self._candidates(key, P[cell < 0])
            if not pairs:
                continue
            free = np.flatnonzero(cell < 0)
            pi = free[np.asarray([a for a, _b in pairs], int)]
            ci = np.asarray([b for _a, b in pairs], int)
            Xc = self.X[g["conn"][ci]]                                   # (q, n, d)
            r, conv, tol = _invert_maps(key, Xc, P[pi], self.ident)
            inside = _inside(key, r, tol) & conv
            for q in np.flatnonzero(inside):
                if cell[pi[q]] < 0:
                    cell[pi[q]] = int(g["ids"][ci[q]])
                    R[pi[q]] = r[q]
        return cell, R

    def centroid(self, ci) -> np.ndarray:
        """The centroid of cell ci's vertices (VTK lists them first)."""
        key, conn = self._key_of(int(ci))
        nv = {(1, 2): 2, (1, 3): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8,
              (3, 27): 8}[key]
        return self.X[conn[:nv]].mean(axis=0)

    def _key_of(self, ci):
        for key, g in self.groups.items():
            hit = np.flatnonzero(g["ids"] == ci)
            if len(hit):
                return key, g["conn"][hit[0]]
        raise KeyError(ci)

    def _in_cells(self, P, cell):
        """(cell (-1 where the given cell does not hold the point), reference coordinates) of points P in the given
        cells: each cell's map inverted by Newton's method, at the coordinate identity."""
        P = np.asarray(P, float).reshape(-1, self.d)
        out_c = np.full(len(P), -1, int)
        R = np.full((len(P), self.d), np.nan)
        for key, g in self.groups.items():
            row = {int(c): r for r, c in enumerate(g["ids"])}
            sel = np.flatnonzero([int(c) in row for c in cell]) if len(cell) else np.zeros(0, int)
            if not len(sel):
                continue
            Xc = self.X[g["conn"][[row[int(cell[i])] for i in sel]]]
            r, conv, tol = _invert_maps(key, Xc, P[sel], self.ident)
            inside = _inside(key, r, tol) & conv
            out_c[sel[inside]] = cell[sel[inside]]
            R[sel[inside]] = r[inside]
        return out_c, R

    def evaluate(self, U, P, grad=False, hint=None, located=False):
        """Values (p, m) of the nodal field U (n, m) at points P, by an own cell containing each point (NaN where
        none does); with `grad` also the physical gradients (p, m, d). Degree 0: U has one row per cell, and a point
        takes its cell's value. `hint` (p,): a cell to try first for each point (-1: none); a point it does not hold
        is searched for as any other. `located`: also where each point was read, (cell (p,) (-1: none), its reference
        coordinates (p, m)), appended to what is returned."""
        P = np.asarray(P, float).reshape(-1, self.d)
        if self.degree == 0:
            U = np.asarray(U, float).reshape(self.n_cells, -1)
            cell, R0 = self.locate(P)
            V = np.full((len(P), U.shape[1]), np.nan)
            V[cell >= 0] = U[cell[cell >= 0]]
            G = np.where(np.isnan(V)[..., None], np.nan, 0.0) * np.ones((1, 1, self.d))
            out = (V, G) if grad else (V,)
            return out + (cell, R0) if located else (out if grad else V)
        U = np.asarray(U, float).reshape(len(self.X), -1)
        if hint is not None:
            hint = np.asarray(hint, int)
            cell = np.full(len(P), -1, int)
            R = np.full((len(P), self.d), np.nan)
            tried = np.flatnonzero(hint >= 0)
            if len(tried):
                c_, r_ = self._in_cells(P[tried], hint[tried])
                cell[tried], R[tried] = c_, r_
            rest = np.flatnonzero(cell < 0)
            if len(rest):
                c_, r_ = self.locate(P[rest])
                cell[rest], R[rest] = c_, r_
        else:
            cell, R = self.locate(P)
        V = np.full((len(P), U.shape[1]), np.nan)
        G = np.full((len(P), U.shape[1], self.d), np.nan)
        for key, g in self.groups.items():                              # every point of a cell type at once
            row = {int(c): r for r, c in enumerate(g["ids"])}
            sel = np.flatnonzero(cell >= 0)
            sel = sel[[int(cell[i]) in row for i in sel]] if len(sel) else sel
            if not len(sel):
                continue
            conn = g["conn"][[row[int(cell[i])] for i in sel]]                 # (q, n)
            phi, dphi = _shape_batch(key, R[sel])                               # (q, n), (q, n, m)
            Uc = U[conn]                                                        # (q, n, c)
            V[sel] = np.einsum("qn,qnc->qc", phi, Uc)
            if grad:
                J = np.einsum("qnd,qnm->qdm", self.X[conn], dphi)               # (q, d, m)
                Gp = np.einsum("qnm,qmd->qnd", dphi, np.linalg.inv(J))          # physical gradients of phi
                G[sel] = np.einsum("qnd,qnc->qcd", Gp, Uc)
        if located:
            return ((V, G) if grad else (V,)) + (cell, R)
        return (V, G) if grad else V

    def absolute_at(self, U, cell, R, chunk: int = 65536):
        """At points read in `cell` (p,) at reference coordinates R (p, m) (where evaluate or quadrature read them; -1:
        none, NaN there): (sum_a |phi_a| |U_a| (p, c), the sums of the terms' magnitudes of the field's value at the
        point; sum_a |phi_a| |X_a| (p, d) per axis, those of the cell's map, which places the point; the physical
        gradient of the field (p, c, d)), the inputs of a printing floor at the points (Higham 2002, eq. 3.5: a sum of
        printed terms carries at most its relative printing times the sum of the terms' magnitudes). Degree 0: the
        point takes its cell's value, |U| there, with no map term and no gradient inside a cell."""
        cell = np.asarray(cell, int)
        p = len(cell)
        rows = self.n_cells if self.degree == 0 else len(self.X)
        U = np.asarray(U, float).reshape(rows, -1)
        Ua = np.full((p, U.shape[1]), np.nan)
        Xa = np.full((p, self.d), np.nan)
        G = np.full((p, U.shape[1], self.d), np.nan)
        ok = cell >= 0
        if self.degree == 0:
            Ua[ok] = np.abs(U[cell[ok]])
            Xa[ok] = 0.0
            G[ok] = 0.0
            return Ua, Xa, G
        R = np.asarray(R, float).reshape(p, -1)
        for key, g in self.groups.items():
            pos = np.full(self.n_cells, -1, int)
            pos[g["ids"]] = np.arange(len(g["ids"]))
            sel = np.flatnonzero(ok)
            sel = sel[pos[cell[sel]] >= 0] if len(sel) else sel
            for s0 in range(0, len(sel), chunk):
                ss = sel[s0:s0 + chunk]
                conn = g["conn"][pos[cell[ss]]]                                    # (q, n)
                phi, dphi = IS.shape(key, R[ss])
                aphi = np.abs(phi)
                Ua[ss] = np.einsum("qn,qnc->qc", aphi, np.abs(U[conn]))
                Xa[ss] = np.einsum("qn,qnd->qd", aphi, np.abs(self.X[conn]))
                J = np.einsum("qnd,qnm->qdm", self.X[conn], dphi)
                Gp = np.einsum("qnm,qmd->qnd", dphi, np.linalg.inv(J))
                G[ss] = np.einsum("qnd,qnc->qcd", Gp, U[conn])
        return Ua, Xa, G

    def quadrature(self, U=None, grad=False, chunk=4096, cells_too=False, refs_too=False):
        """The (k+2)-point Gauss rule of the cells: (points (q, d), weights W |J| (q,)), and with U (n, m) the field
        there (q, m), with `grad` its physical gradient too (q, m, d); with `cells_too` then the cell of each point;
        with `refs_too` last each point's reference coordinates in its cell (q, m)."""
        pts, wts, vals, grads, owner, refs = [], [], [], [], [], []
        rows = self.n_cells if self.degree == 0 else len(self.X)
        U = None if U is None else np.asarray(U, float).reshape(rows, -1)
        for key, g in self.groups.items():
            Rq, Wq = IS.gauss_rule(key, self.degree)
            phi, dphi = IS.shape(key, Rq)                                # (q, n), (q, n, m)
            for s in range(0, len(g["conn"]), chunk):
                conn = g["conn"][s:s + chunk]
                Xc = self.X[conn]                                        # (c, n, d)
                J = np.einsum("cnd,qnm->cqdm", Xc, dphi)
                det = np.abs(np.linalg.det(J))
                pts.append(np.einsum("qn,cnd->cqd", phi, Xc).reshape(-1, self.d))
                wts.append((Wq[None, :] * det).reshape(-1))
                owner.append(np.repeat(g["ids"][s:s + chunk], len(Wq)))
                refs.append(np.tile(np.asarray(Rq, float).reshape(len(Wq), -1), (len(conn), 1)))
                if U is not None and self.degree == 0:                # one value per cell, constant on it
                    Ucell = U[g["ids"][s:s + chunk]]                     # (c, m)
                    vals.append(np.repeat(Ucell, len(Wq), axis=0))
                    if grad:
                        grads.append(np.zeros((len(Ucell) * len(Wq), U.shape[1], self.d)))
                elif U is not None:
                    Uc = U[conn]                                         # (c, n, m)
                    vals.append(np.einsum("qn,cnm->cqm", phi, Uc).reshape(-1, U.shape[1]))
                    if grad:
                        Jinv = np.linalg.inv(J)                          # (c, q, m, d)
                        gphi = np.einsum("qnm,cqmd->cqnd", dphi, Jinv)
                        grads.append(np.einsum("cqnd,cnu->cqud", gphi, Uc).reshape(-1, U.shape[1], self.d))
        out = (np.vstack(pts), np.concatenate(wts))
        if U is not None:
            out = out + (np.vstack(vals),)
            if grad:
                out = out + (np.vstack(grads),)
        if cells_too:
            out = out + (np.concatenate(owner),)
        if refs_too:
            out = out + (np.vstack(refs),)
        return out


_NV = {(1, 2): 2, (1, 3): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4, (3, 8): 8, (3, 27): 8}


def on_finest_gauss_points(levels: list, digits=None, located: bool = False) -> tuple:
    """THE LEVELS' OWN FIELDS AT THE (k+2)-POINT GAUSS POINTS OF THE FINEST CELLS (7 Nov 2026; on quadrilaterals and
    hexahedra the grader's quadrature; on triangles openPASO's collapsed Gauss-Legendre points are not the grader's
    Gauss-Jacobi points, though both integrate a nested level change exactly).
    `levels` coarse to fine, each (X, cells, degree, U): a level's points (its dump's nodes, or a degree-0 level's
    vertices), its declared cells, their degree and its nodal values U (n, m) (degree 0: one row per cell). Returns
    (P (q, d), W (q,), [values (q, m) per level], keep (q,) bool): the finest level read at its own Gauss points by its
    own cells; every coarser level read there by ITS OWN cell that holds the point (Elements.evaluate; NaN outside its
    cells); keep marks the points of the finest cells all of whose points every level reads. `located` (batch 10K):
    also, last, where each level read each point, [(cell (q,), reference coordinates (q, m)) per level] (the finest
    level: its own cell and Gauss point), so that a caller forms other quantities at the same points by the same cells
    (Elements.absolute_at: the convergence check's printing floor) without searching for them again.

    WHY THESE POINTS, AND WHY THE NORM IS EXACT ON NESTED MESHES. A Gauss point lies inside its finest cell, and on
    nested meshes (each finest cell inside one cell of every coarser level) inside the one coarser cell that holds that
    cell: every level is single-valued there, for continuous and discontinuous elements alike (no node with several
    values is paired with anything). Restricted to a finest cell, a coarser level's field is a polynomial of the
    finest cell's reference coordinates of its own degree k (an affine simplex map, or the multilinear map of a
    tensor cell restricted to a sub-cell of its reference cell, is the sub-cell's own map), so the difference of two
    levels there is a polynomial of degree k (in each variable on tensor cells), its square of degree 2k, and the
    (k+2)-point Gauss rule integrates it exactly (exact to degree 2k + 3 in each variable on tensor cells, to total
    degree 2k + 2 on triangles and 2k + 1 on tetrahedra: interface_stats.gauss_rule): sum_q W_q |u_l - u_m|^2 is the
    exact square of the L2 norm of the level change over the cells read. Curved (isoparametric) cells: exact on curved
    2-D cells of degree at most 2; on curved 3-D cells the relative error is O(h^4) (interface_stats), a relative
    perturbation that tends to zero. NON-NESTED MESHES: a coarser field has kinks inside the finest cells, so the
    rule is not exact there, and the finest cells not inside every coarser level's cells are left out (keep), so the
    norm is over a subdomain; measured on KR2-like meshes (gmsh disks, P1 interpolants of a smooth function): a bias
    of 0.016 in the observed order (math review of 7 Nov 2026, M3)."""
    X, cells, degree, U = levels[-1]
    Ef = Elements(X, cells, degree, digits)                  # at the coordinate identity of the declared digits
    P, W, Vf, owner, Rf = Ef.quadrature(U, cells_too=True, refs_too=True)
    # one point inside each finest cell (its vertices' mean): on nested meshes the coarser cell that holds it holds
    # every Gauss point of that finest cell, so each coarser level is searched once per finest cell
    C = None
    if Ef.degree:
        C = np.zeros((Ef.n_cells, Ef.d))
        for key, g in Ef.groups.items():
            nv = _NV[key]
            C[g["ids"]] = Ef.X[g["conn"][:, :nv]].mean(axis=1)
    per, where = [], []
    for i, (Xc, cc, dc, Uc) in enumerate(levels):
        if i == len(levels) - 1:
            per.append(np.asarray(Vf, float).reshape(len(P), -1))
            where.append((np.asarray(owner, int), np.asarray(Rf, float)))
        else:
            Ec = Elements(Xc, cc, dc, digits)
            hint = None
            if C is not None and Ec.degree:
                hc, _r = Ec.locate(C)
                hint = hc[owner]
            V, cell, R = Ec.evaluate(Uc, P, hint=hint, located=True)
            per.append(np.asarray(V, float).reshape(len(P), -1))
            where.append((np.asarray(cell, int), np.asarray(R, float)))
    ok = np.all([np.isfinite(a).all(axis=1) for a in per], axis=0)
    bad_cells = np.unique(owner[~ok])
    keep = ~np.isin(owner, bad_cells)
    return (P, W, per, keep, where) if located else (P, W, per, keep)


def _shape_batch(key, R):
    """interface_stats.shape at many reference points."""
    return IS.shape(key, np.asarray(R, float).reshape(-1, key[0]))


def _invert_maps(key, Xc, P, ident):
    """(r (q, d), converged (q,), tol (q,)): THE INVERSE OF EACH CELL'S MAP at its point, x_c(r) = P_c, by Newton's
    method from the reference cell's centre, POINT BY POINT (7 Nov 2026): a point stops when its step is within the
    coordinate identity -- in reference units, `ident` through the inverse Jacobian (its row-sum norm), set by a cell's
    short side, not its long one -- and has then CONVERGED; or when its step does not fall below its previous step, or
    its Jacobian or step is singular or not finite, where Newton is not converging to a preimage (a point outside a
    distorted cell, where the map's extension has no nearby preimage or the iteration cycles): it is not this cell's
    point.
    THE BOUND: at most p + 1 steps, p = sys.float_info.mant_dig (53) the bits of a double's significand. Newton's
    iteration converges quadratically to a regular preimage and linearly at rate 1/2 to a double one, where two
    preimages meet at a singular point of the map (Griewank & Osborne 1983, SIAM J. Numer. Anal. 20, 747-773); a
    reference coordinate holds p bits, so a step that at least halves reaches the identity (2^-p of the reference cell's
    size) from the cell's size within p + 1 steps. A point not converged after p + 1 strictly falling steps converges
    more slowly than Newton does at either, so it is no preimage inside a valid cell (whose map is regular on the whole
    cell) and is not this cell's point (measured: at most 2 steps on the 64 results of the 32 campaign types, two
    draws each, and at most 8 on a quadrilateral mesh jittered by a quarter of its spacing; the bound was never
    reached).
    Until 7 Nov 2026 the loop stopped only when every point had converged or every step had stopped falling at the
    same iteration, which never happened for two points cycling out of phase (measured: a jittered quadrilateral mesh
    read at another level's Gauss points did not finish in 30 minutes), and a point that had not converged was taken
    as inside when its last iterate was; a step that was not a number (NaN) neither converged nor stopped falling."""
    import sys
    q = len(Xc)
    r = np.tile(np.mean(np.asarray(IS.REFERENCE_NODES[key], float), axis=0), (q, 1))
    tol = ident / np.maximum(np.max(np.ptp(Xc, axis=1), axis=1), IS.REL_FLOOR)       # until J is known
    conv = np.zeros(q, bool)
    active = np.ones(q, bool)
    last = np.full(q, np.inf)
    for _step in range(sys.float_info.mant_dig + 1):
        if not active.any():
            break
        a = np.flatnonzero(active)
        phi, dphi = _shape_batch(key, r[a])
        x = np.einsum("qn,qnd->qd", phi, Xc[a])
        J = np.einsum("qnd,qnm->qdm", Xc[a], dphi)
        det = np.linalg.det(J)
        regular = np.isfinite(det) & (det != 0.0)
        active[a[~regular]] = False
        a, J, x = a[regular], J[regular], x[regular]
        if not len(a):
            break
        dr = np.linalg.solve(J, (P[a] - x)[..., None])[..., 0]
        size = np.max(np.abs(dr), axis=1)
        finite = np.isfinite(size)
        active[a[~finite]] = False                     # a step that is not a number: no preimage is approached
        a, J, dr, size = a[finite], J[finite], dr[finite], size[finite]
        if not len(a):
            break
        tol[a] = ident * np.max(np.sum(np.abs(np.linalg.inv(J)), axis=2), axis=1)
        r[a] = r[a] + dr
        done = size <= tol[a]
        conv[a[done]] = True
        active[a[done | (size >= last[a])]] = False
        last[a] = size
    return r, conv, tol


def _inside(key, R, tol):
    tol = np.asarray(tol, float)
    if key in IS._SIMPLEX:
        return (R.min(axis=1) >= -tol) & (R.sum(axis=1) <= 1.0 + tol)
    return np.all((R >= -tol[:, None]) & (R <= 1.0 + tol[:, None]), axis=1)
