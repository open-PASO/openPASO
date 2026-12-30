"""probe_field: the field held by a solver output file, evaluated with that file's own cells at
the caller's points, written to a CSV at the caller's path.

Ruled 2026-10-07: openPASO may write the field held by a solver output file the agent names,
evaluated with that file's own cells at the agent's points, at a path the agent names, and
nothing else it computed.

What is computed: for each point, the cell of the file that contains it, and that cell's own
linear shape functions applied to that cell's own nodal values (line, triangle and
tetrahedron: barycentric; quad and hexahedron: the bilinear / trilinear map inverted by
Newton). Nothing is extrapolated, filled, smoothed or recovered: a point outside every cell
by more than 1e-9 of the cell's size, a non-finite value, two cells that disagree at a shared
point, a cell type with other than linear shape functions, or a node dump without cells is
refused, and nothing is written. A point at most 1e-9 of a cell's size outside it is evaluated
at the cell point its reference coordinates are clamped to, and the file still carries the
caller's coordinates unchanged.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path

import numpy as np

OPERATOR = "evaluation of the named file's field with its own cells at the caller's points"
ROUND_OFF = 1e-9          # in a cell's reference coordinates, i.e. relative to the cell's size
INSIDE = 1e-14            # below this a reference offset is the solve's own noise: inside
WIDEN = 1e-6              # a cell's box for the point search: its nodes' bounds widened by this times its
                          # diameter (a thousand times ROUND_OFF), so no point a cell accepts falls outside
_LINEAR = {"line": 1, "triangle": 2, "quad": 2, "tetra": 3, "hexahedron": 3}
_ONLY_LINEAR = ("this tool evaluates linear cells only (line, triangle, quad, tetra, "
                "hexahedron)")

DOC = """Evaluate the field held by a solver output file at YOUR points, with that file's own cells,
and write the values to a CSV at `output`.

`source`: a mesh file your solver wrote, WITH its cells and nodal (point) data, in a format
meshio reads (VTU, VTK, XDMF, Gmsh MSH, ...); a node list without cells is refused, because
the values between nodes are defined by the cells. `points`: your points, as a list of
coordinate lists or the path of a CSV of them. `coords`: the names of your coordinate columns
in axis order (as many as the points have coordinates; a points CSV with a header is read by
these names). `columns`: the output columns in order: a name from `coords` writes that
coordinate exactly as you gave it; `<array>` writes the file's point-data array of that name;
`<name>=<array>` writes it under another name; `<array>[<i>]` takes component i of a vector
array. `output`: an absolute path inside your working directory; an existing file is
replaced only with overwrite=True.

Each point is evaluated in the cell of the file that contains it, with that cell's own
linear shape functions and nodal values (line, triangle, tetra: barycentric; quad,
hexahedron: the bilinear / trilinear map inverted). Linear cells only. Refused, with nothing
written: a point outside every cell by more than 1e-9 of the cell's size (it is named;
nothing is extrapolated), a non-finite value, two cells that disagree at a shared point, a
missing array, an array stored per cell, a cell type with other than linear shape functions.
The reply says what was evaluated, counts the points that lay outside a cell by at most 1e-9
of its size (they are evaluated at the cell point their reference coordinates are clamped to;
your coordinates are written unchanged), and gives the file's sha256.
"""


class ProbeError(ValueError):
    def __init__(self, reasons):
        self.reasons = [str(r) for r in reasons]
        super().__init__("\n".join(self.reasons))


# ── shape functions ───────────────────────────────────────────────────────────

_QUAD_REF = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
_HEX_REF = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)


def _q_shape(ref, xi):
    """Shape functions and their reference derivatives of a bilinear / trilinear cell."""
    d = ref.shape[1]
    terms = 1.0 + ref * xi                                  # (n, d)
    N = np.prod(terms, axis=1) / 2 ** d
    dN = np.empty_like(ref)
    for a in range(d):
        others = np.prod(np.delete(terms, a, axis=1), axis=1) if d > 1 else 1.0
        dN[:, a] = ref[:, a] * others / 2 ** d
    return N, dN


def _identity(X) -> float:
    """The coordinate identity of a solver output file's nodes X (tools.interface_stats.coord_tol at full precision:
    the file is the solver's own, not a printed table), the distance within which two points are one."""
    from tools.interface_stats import coord_tol
    X = np.asarray(X, float)
    return coord_tol(None, float(np.ptp(X, axis=0).max()) if len(X) else 1.0, X)


def _local(kind, X, p, ident=None):
    """(reference weights for the nodal values, how far outside the cell in reference
    units: 0 when inside), or None when the map cannot be inverted. `ident`: the coordinate identity of the file's
    nodes (_identity; the cell's own when not given), which ends Newton's inversion of a quadrilateral's or
    hexahedron's map."""
    if kind in ("line",):
        L = X[1] - X[0]
        ll = float(L @ L)
        if ll == 0.0:
            return None
        t = float((p - X[0]) @ L / ll)
        off = float(np.linalg.norm(X[0] + t * L - p)) / math.sqrt(ll)   # off the line
        tc = min(max(t, 0.0), 1.0)
        return np.array([1 - tc, tc]), max(abs(t - tc), off)
    if kind in ("triangle", "tetra"):
        T = (X[1:] - X[0]).T
        try:
            lam = np.linalg.solve(T, p - X[0])
        except np.linalg.LinAlgError:
            return None
        bary = np.concatenate([[1 - lam.sum()], lam])
        out = float(max(0.0, -bary.min()))
        if out:
            bary = np.clip(bary, 0.0, None)
            bary = bary / bary.sum()
        return bary, out
    ref = _QUAD_REF if kind == "quad" else _HEX_REF
    xi = np.zeros(ref.shape[1])
    ident = _identity(X) if ident is None else float(ident)
    # NEWTON'S INVERSION OF THE CELL'S MAP, by the bound and the stop rule of core.declared_cells._invert_maps: at most
    # p + 1 steps, p = sys.float_info.mant_dig the bits of a double's significand (Newton converges quadratically to a
    # regular preimage and at rate 1/2 to a double one, Griewank & Osborne 1983, so a step that at least halves reaches
    # the identity within p + 1 steps); the point stops when its step is within the coordinate identity in reference
    # units (`ident` through the inverse Jacobian, its row-sum norm), and has no preimage in this cell (None) when its
    # step does not fall below its previous one, or its Jacobian or its step is singular or not finite. (Until 7 Nov
    # 2026: 30 steps, a step of 1e-15 of |xi|, a divergence at |xi| > 1e3 and an accepted last step of 1e-10, numbers of
    # the tool's own.)
    import sys
    last = math.inf
    for _ in range(sys.float_info.mant_dig + 1):
        N, dN = _q_shape(ref, xi)
        r = N @ X - p
        J = X.T @ dN
        try:
            step = np.linalg.solve(J, r)
            Jinv = np.linalg.inv(J)
        except np.linalg.LinAlgError:
            return None
        size = float(np.abs(step).max())
        if not math.isfinite(size):
            return None
        xi = xi - step
        if size <= ident * float(np.abs(Jinv).sum(axis=1).max()):
            break
        if size >= last:
            return None
        last = size
    else:
        return None
    out = float(max(0.0, np.abs(xi).max() - 1.0))
    if out:
        xi = np.clip(xi, -1.0, 1.0)
    return _q_shape(ref, xi)[0], out


# ── reading ───────────────────────────────────────────────────────────────────

def _read_mesh(source: Path):
    try:
        import meshio
    except ImportError:
        raise ProbeError(["meshio is not installed in the interpreter this server runs"]) from None
    from core.meshio_reader import MeshioCannotRead, read as meshio_read
    try:
        m = meshio_read(source)                          # meshio's print-and-exit is an exception with its reason
    except MeshioCannotRead as e:
        raise ProbeError([f"{source.name} could not be read as a mesh file (meshio: {e.reason[:200]}); give a "
                          f"solver output file with its cells"]) from None
    except (Exception, SystemExit) as e:                 # noqa: BLE001 -- meshio exits on some files
        why = f"{type(e).__name__}: {str(e)[:200]}" if not isinstance(e, SystemExit) else "unreadable"
        raise ProbeError([f"{source.name} could not be read as a mesh file ({why}); give a solver "
                          f"output file with its cells"]) from None
    blocks = [(c.type, np.asarray(c.data)) for c in m.cells if len(c.data)]
    if not blocks:
        raise ProbeError([f"{source.name} holds no cells; the values between nodes are defined "
                          f"by the cells, so a file without them cannot be evaluated"])
    dims = {"vertex": 0, "line": 1, "line3": 1, "triangle": 2, "triangle6": 2, "quad": 2,
            "quad8": 2, "quad9": 2, "tetra": 3, "tetra10": 3, "hexahedron": 3,
            "hexahedron20": 3, "hexahedron27": 3, "wedge": 3, "wedge15": 3, "pyramid": 3}
    top = max(dims.get(t, 3) for t, _ in blocks)
    if top == 0:
        raise ProbeError([f"{source.name} holds no cells, only points; the values between nodes "
                          f"are defined by the cells, so a file without them cannot be evaluated"])
    used = [(t, d) for t, d in blocks if dims.get(t, 3) == top]
    other = sorted({t for t, _ in used if t not in _LINEAR})
    if other:
        raise ProbeError([f"{source.name} has {', '.join(other)} cells; {_ONLY_LINEAR}"])
    return m, used, top


def _read_points(points, coords: list, base: Path, root: Path):
    """[(original coordinate texts, float coordinates)]."""
    d = len(coords)
    if isinstance(points, str) and points.strip().startswith("["):
        try:
            points = json.loads(points)
        except json.JSONDecodeError as e:
            raise ProbeError([f"points are not valid JSON: {e}"]) from None
    rows = []
    if isinstance(points, str):
        from tools.result_audit import resolve_under_cell
        path = resolve_under_cell(points)
        if not path.is_absolute():
            path = base / path
        from core.path_rules import PathRefused, confine
        try:                                  # read only under the read roots (core.path_rules)
            path = confine(path, what="points file")
        except PathRefused as exc:
            raise ProbeError([str(exc)]) from None
        if not path.is_file():
            raise ProbeError([f"no points file at {path}"])
        lines = [ln for ln in path.read_text(errors="replace").splitlines()
                 if ln.strip() and not ln.lstrip().startswith("#")]
        if not lines:
            raise ProbeError([f"{path.name} holds no points"])
        split = ((lambda s: next(csv.reader([s]))) if "," in lines[0]
                 else (lambda s: s.split()))
        head = [h.strip() for h in split(lines[0])]
        idx = list(range(d))
        if not all(_is_number(h) for h in head):
            missing = [c for c in coords if c not in head]
            if missing:
                raise ProbeError([f"{path.name}'s header has no column {', '.join(missing)} "
                                  f"(its columns: {', '.join(head)})"])
            idx = [head.index(c) for c in coords]
            lines = lines[1:]
        for k, ln in enumerate(lines, 1):
            cells = [c.strip() for c in split(ln)]
            try:
                texts = [cells[i] for i in idx]
                vals = [float(t) for t in texts]
            except (IndexError, ValueError):
                raise ProbeError([f"{path.name} row {k}: {ln.strip()[:80]!r} has no {d} numeric "
                                  f"coordinates in the coordinate columns"]) from None
            rows.append((texts, vals))
    elif isinstance(points, (list, tuple)):
        for k, pnt in enumerate(points, 1):
            if (not isinstance(pnt, (list, tuple)) or len(pnt) != d
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pnt)):
                raise ProbeError([f"point {k}: {str(pnt)[:80]} is not a list of {d} numbers "
                                  f"(coords {', '.join(coords)})"])
            rows.append(([repr(float(v)) if isinstance(v, float) else str(v) for v in pnt],
                         [float(v) for v in pnt]))
    else:
        raise ProbeError(["points must be a list of coordinate lists or the path of a CSV"])
    if not rows:
        raise ProbeError(["no points given"])
    bad = [k for k, (_, v) in enumerate(rows, 1) if not all(math.isfinite(x) for x in v)]
    if bad:
        raise ProbeError([f"point {bad[0]} has a non-finite coordinate"])
    return rows


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


_COMPONENT = re.compile(r"^(?P<array>.+?)\[(?P<i>\d+)\]$")


def _parse_columns(columns, coords, m) -> list:
    """[(output name, 'coord', axis) | (output name, 'array', array name, component|None)]."""
    if isinstance(columns, str):
        try:
            columns = json.loads(columns) if columns.strip().startswith("[") else columns.split(",")
        except json.JSONDecodeError as e:
            raise ProbeError([f"columns are not valid JSON: {e}"]) from None
    if not isinstance(columns, (list, tuple)) or not columns:
        raise ProbeError(["columns must list the output columns in order"])
    out, reasons, seen = [], [], set()
    for col in columns:
        col = str(col).strip()
        name, _, spec = col.partition("=")
        name, spec = name.strip(), (spec.strip() or name.strip())
        if not name:
            reasons.append(f"column {col!r} has no name")
            continue
        if name in seen:
            reasons.append(f"column {name} is given twice")
        seen.add(name)
        if spec in coords and "=" not in col:
            out.append((name, "coord", coords.index(spec)))
            continue
        mc = _COMPONENT.match(spec)
        array, comp = (mc.group("array"), int(mc.group("i"))) if mc else (spec, None)
        if array in m.point_data:
            vals = np.asarray(m.point_data[array])
            ncomp = 1 if vals.ndim == 1 else vals.shape[1]
            if comp is None and ncomp > 1:
                reasons.append(f"array {array} has {ncomp} components; name one as "
                               f"{array}[0] ... {array}[{ncomp - 1}]")
            elif comp is not None and comp >= ncomp:
                reasons.append(f"array {array} has {ncomp} component(s); {spec} does not exist")
            out.append((name, "array", array, comp))
        elif array in (m.cell_data or {}):
            reasons.append(f"array {array} is stored per cell, not per node; this tool "
                           f"evaluates nodal fields")
        else:
            reasons.append(f"{source_name(m)} has no point-data array {array!r} (its arrays: "
                           f"{', '.join(sorted(m.point_data)) or 'none'})")
    if reasons:
        raise ProbeError(reasons)
    return out


def source_name(m) -> str:
    return getattr(m, "_probe_source_name", "the file")


# ── evaluation ────────────────────────────────────────────────────────────────

def _column(v, comp):
    """The values of one array column a spec names: a one-dimensional array as it is, the component `comp` of a
    vector, and the one column of an array stored with one component per node where the spec names none (a scalar
    written with NumberOfComponents="1", as DUNE-fem's VTKWriter writes it, reads (n, 1); _parse_columns refuses a
    spec without a component for an array of more than one). Until then such a scalar was indexed v[:, None], and
    its evaluation stopped on a shape mismatch."""
    if v.ndim == 1:
        return v
    return v[:, 0 if comp is None else comp]


def evaluate(source, coords: list, rows: list, arrays: list, mesh=None):
    """values[point][array spec], moved count, max move distance, what was evaluated;
    raises ProbeError. `mesh` is _read_mesh's result when the caller has read it already."""
    from scipy.spatial import cKDTree
    source = Path(source)
    m, used, top = mesh or _read_mesh(source)
    m._probe_source_name = source.name
    d = len(coords)
    P = np.asarray(m.points, float)
    if top != d:
        raise ProbeError([f"{source.name} has {top}-D cells and the points have {d} coordinates "
                          f"({', '.join(coords)}); give one coordinate per axis of the cells"])
    if d < P.shape[1] and np.ptp(P[:, d:], axis=0).max(initial=0.0) > 0:
        span = float(np.ptp(P[:, d:], axis=0).max())
        raise ProbeError([f"{source.name}'s {top}-D cells do not lie in one coordinate plane "
                          f"(their other coordinates span {span:.3e})"])
    X = P[:, :d]
    for name, kind, *rest in arrays:
        if kind != "array":
            continue
        col = _column(np.asarray(m.point_data[rest[0]], float), rest[1])
        bad = int((~np.isfinite(col)).sum())
        if bad:
            raise ProbeError([f"array {rest[0]}{'' if rest[1] is None else f'[{rest[1]}]'} holds "
                              f"{bad} non-finite value(s); nothing is evaluated from it"])
    cells = []
    for t, conn in used:
        for c in conn:
            cells.append((t, c))
    ident = _identity(X)                                   # the coordinate identity of the file's nodes
    centres = np.array([X[c].mean(axis=0) for _, c in cells])
    radius = max(float(np.linalg.norm(X[c] - X[c].mean(axis=0), axis=1).max()) for _, c in cells)
    tree = cKDTree(centres)
    # A CANDIDATE CELL IS ONE WHOSE OWN EXTENT HOLDS THE POINT (F-PROBE, development round 4, 20 Nov 2026): the radius
    # above is the largest cell's, so on a slab one cell thick every point drew every cell whose centre lay within the
    # slab's half thickness, and each was mapped back by its inverse map (measured: 22 and 87 candidates a point,
    # 72.9 s and 312.5 s, where the same cells scaled to a thin slab took 5.6 s and 11.4 s). Each cell's box, its
    # nodes' bounds widened by its own diameter times WIDEN and the coordinate identity, bounds the search: a point a
    # cell accepts (reference offset within ROUND_OFF) lies within ROUND_OFF times a few diameters of the cell's
    # nodes' bounds, far inside the widening, so the cells mapped are the cells that can hold the point and every
    # value is the one the full search gives.
    lo = np.array([X[c].min(axis=0) for _, c in cells])
    hi = np.array([X[c].max(axis=0) for _, c in cells])
    widen = (hi - lo).max(axis=1, keepdims=True) * WIDEN + ident
    lo, hi = lo - widen, hi + widen
    columns = {}
    for name, kind, *rest in arrays:
        if kind == "array":
            columns[(rest[0], rest[1])] = _column(np.asarray(m.point_data[rest[0]], float), rest[1])
    scale = {k: max(float(np.abs(v).max()), 1e-300) for k, v in columns.items()}
    out_vals, outside, discont, moved, max_move = [], [], [], 0, 0.0
    for k, (_, p) in enumerate(rows, 1):
        p = np.asarray(p, float)
        cand = np.array(sorted(tree.query_ball_point(p, r=radius * (1 + 1e-6) + 1e-300)), dtype=int)
        if len(cand):
            cand = cand[np.all((lo[cand] <= p) & (p <= hi[cand]), axis=1)]
        hits = []
        for ci in cand.tolist():
            t, c = cells[ci]
            loc = _local(t, X[c], p, ident)
            if loc is None:
                continue
            w, off = loc
            if off <= ROUND_OFF:
                hits.append((ci, w, off))
        if not hits:
            near = float(tree.query(p)[0])
            outside.append((k, p, near))
            continue
        ci, w, off = min(hits, key=lambda h: (h[2], h[0]))
        if off > INSIDE:
            moved += 1
            t, c = cells[ci]
            max_move = max(max_move, float(np.linalg.norm(w @ X[c] - p)))
        vals = {}
        for key, v in columns.items():
            vs = [float(hw @ v[cells[hci][1]]) for hci, hw, _ in hits]
            if max(vs) - min(vs) > 1e-9 * scale[key]:
                discont.append((k, p, key, min(vs), max(vs)))
            vals[key] = float(w @ v[cells[ci][1]])
        out_vals.append(vals)
    reasons = []
    if outside:
        reasons.append(f"{len(outside)} point(s) lie outside every cell of {source.name} by more "
                       f"than 1e-9 of the cell's size; nothing is extrapolated: " + "; ".join(
                           f"point {k} {tuple(round(float(x), 12) for x in p)} (nearest cell centre "
                           f"{near:.3e} away)" for k, p, near in outside[:8])
                       + (" ..." if len(outside) > 8 else ""))
    if discont:
        reasons.append(f"{len(discont)} point(s) lie where cells of {source.name} disagree, so the "
                       f"field has no single value there: " + "; ".join(
                           f"point {k} {tuple(round(float(x), 12) for x in p)}: "
                           f"{key[0]}{'' if key[1] is None else f'[{key[1]}]'} from {a!r} to {b!r}"
                           for k, p, key, a, b in discont[:5]))
    if reasons:
        raise ProbeError(reasons)
    kinds = {}
    for t, _ in cells:
        kinds[t] = kinds.get(t, 0) + 1
    what = (f"the field held by {source.name}, on its "
            + " and ".join(f"{n} {t} cells" for t, n in kinds.items()))
    return out_vals, moved, max_move, what


# ── the tool ──────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_field(source: str, points, output: str, columns, coords, overwrite: bool = False) -> str:
    from tools.result_audit import resolve_under_cell

    def refuse(reasons, **extra):
        return json.dumps(dict({"written": False, "refused": list(reasons)}, **extra), indent=1)

    cell = os.environ.get("OPENPASO_CELL_WORKDIR")
    root = Path(cell) if cell else Path.home()
    paths = {}
    for label, raw in (("source", source), ("output", output)):
        p = resolve_under_cell(raw)
        if not p.is_absolute():
            return refuse([f"{label}: a relative path cannot be resolved: this server does not "
                           f"know your working directory. Pass the ABSOLUTE path inside it."])
        from core.path_rules import PathRefused, confine
        try:                                  # the source read under the read roots, the output written under the
            p = confine(p, write=(label == "output"), what=label)        # output roots (core.path_rules)
        except PathRefused as exc:
            return refuse([str(exc)])
        paths[label] = p
    src, out = paths["source"], paths["output"]
    if not src.is_file():
        return refuse([f"no file at {src}"])
    if out.resolve() == src.resolve():
        return refuse(["output is the source file itself"])
    if out.exists() and not overwrite:
        return refuse([f"{out.name} exists; pass overwrite=True to replace it"])
    if isinstance(coords, str):
        coords = json.loads(coords) if coords.strip().startswith("[") else coords.split(",")
    coords = [str(c).strip() for c in coords or [] if str(c).strip()]
    if not 1 <= len(coords) <= 3 or len(set(coords)) != len(coords):
        return refuse(["coords must name 1 to 3 distinct coordinate columns, in axis order"])
    try:
        mesh = _read_mesh(src)
        mesh[0]._probe_source_name = src.name
        spec = _parse_columns(columns, coords, mesh[0])
        rows = _read_points(points, coords, out.parent, root)
        vals, moved, max_move, what = evaluate(src, coords, rows, spec, mesh=mesh)
    except ProbeError as e:
        return refuse(e.reasons)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([c[0] for c in spec])
    for (texts, _), v in zip(rows, vals):
        w.writerow([texts[c[2]] if c[1] == "coord" else repr(v[(c[2], c[3])]) for c in spec])
    data = buf.getvalue().encode()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    digest = hashlib.sha256(data).hexdigest()
    src_digest = _sha256(src)
    try:
        from core.session_journal import get_journal
        get_journal().record("tool_success", "probe_field", details={
            "wrote": str(out), "sha256": digest, "rows": len(rows), "source": str(src),
            "source_sha256": src_digest, "columns": [c[0] for c in spec], "operator": OPERATOR})
    except Exception:                                    # noqa: BLE001 -- never fail the write
        pass
    reply = {"written": True, "path": str(out), "rows": len(rows), "evaluated": what,
             "columns": [c[0] for c in spec], "sha256": digest, "source_sha256": src_digest}
    if moved:
        reply["moved_by_round_off"] = {
            "points": moved, "largest_distance": max_move,
            "note": "these points lay outside a cell by at most 1e-9 of its size; each was "
                    "evaluated at the cell point its reference coordinates are clamped to, and "
                    "the file carries your coordinates unchanged"}
    return json.dumps(reply, indent=1)


probe_field.__doc__ = DOC
