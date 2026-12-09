"""The outward conormal flux and the trace of a side's OWN field on its interface cells: one reader for every field.

For a second-order equation in divergence form, -div A(grad u) = f, the natural boundary term on a side's boundary
is the outward conormal flux q = -A(grad u) . n_out (n_out the side's outward unit normal). It is the quantity the
transmission condition q_A + q_B = 0 of a partitioned problem is about (Quarteroni & Valli 1999, sec. 1.2), and it is
the same object for a scalar and for a vector field (`conormal`):

  scalar field u (diffusion, heat conduction):  A(grad u) = K grad u, with K a number or a d x d matrix;
  displacement u (linear elasticity):           A(grad u) = sigma(u) = lambda tr(eps(u)) I + 2 mu eps(u),
                                                 minus beta T I when a thermal load is stated (thermoelasticity);
  displacement u declared at finite strain       A(grad u) = P(u) = F S, the first Piola-Kirchhoff stress of
  (config.json "kinematics": "finite_strain"):   St. Venant-Kirchhoff (F = I + grad u, E = (F^T F - I) / 2,
                                                 S = lambda tr(E) I + 2 mu E), and n_out the outward normal of the
                                                 reference configuration the dump's coordinates are: the traction
                                                 P N of the model the weak form judges such a side by
                                                 (tools.pde_consistency._finite_strain_form; one rule, every check
                                                 of a side judges its declared model; batch 10F, item 1).
  a viscoelastic displacement, at either        no flux here: its stress is the relaxation's on its whole history
  kinematics (config.json "equation":            (sigma_e(g0 u + g1 H) at small strain, H the history integral of the
  "viscoelastic"):                               displacement; the Prony recursion on S at finite strain), formed by
                                                 the recursion over the level's step dumps, while own_quantities
                                                 reads one field; its spec is {"why": reason} (core.catalogue_inputs.
                                                 _flux_kinematics; batch 10H, item 1).

`own_quantities` reads it, with the trace, from the side's own field dump (field_level<k>.csv: x, y[, z] and the
field's columns) through the cells the level DECLARES (cells_level<k>.json beside it; core.declared_cells) at points
of the side's interface cells (core.interface_refinement: the boundary facets of its declared cells on its declared
interface): at each point the value and the gradient of the field from the cell the point's facet bounds (its shape
functions), and that facet's outward unit normal. It does not depend on what the side exchanged or on how its dump
writes fluxes, and nothing is interpolated or differenced between nodes. The interface statistics of two sides
(core.catalogue_inputs.pair_statistics) integrate these over the common refinement of their interface cells.

The rest of this module reads what a side REPORTS in its interface file (reported_rows, reported_flux_columns), and
the weights a result DECLARES for a file's points (weights_file_table: the CSV file config.json "interface_weights"
names; declared_weights), with which a point set is normed (decision D1); no weight is reconstructed from where the
points lie.
"""
from __future__ import annotations

import csv
import functools
import math
import re
from pathlib import Path

import numpy as np

from tools.interface_stats import coord_rel, coord_tol   # the one coordinate identity



def read_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """(header, rows as floats) of a CSV with a one-line header."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = [c.strip() for c in next(r)]
        rows = [[float(c) for c in row] for row in r if row and any(c.strip() for c in row)]
    return head, np.asarray(rows, float).reshape(-1, len(head))


def unread_why(path, need=("x", "y"), least: int = 1) -> str:
    """WHAT KEEPS A PER-LEVEL FILE THAT IS ON DISK FROM BEING READ (read_csv: one line of column names, `need` among them,
    then at least `least` rows of numbers, a comma between two entries): its first line, and the one thing in it or
    under it that is not read. '' where the file is read, and where none is on disk. The one reason of every finding
    that calls such a file absent, unreadable or without its columns. Measured, development round 13 (4 Dec 2026): dumps
    and files of point values whose first line began with "#" were "no dump" and "no x, y columns", and files whose rows
    were separated by spaces "could not be read"; two runs read this, looked at their files and handed them in as they
    were."""
    p = Path(path)
    try:
        if not p.is_file():
            return ""
        try:
            head, got = read_csv(p)
            if set(need) <= set(head) and len(got) >= least:
                return ""
        except (ValueError, StopIteration, csv.Error):
            pass
        lines = p.read_text(errors="replace").splitlines()
    except OSError as exc:
        return f"it cannot be opened ({type(exc).__name__})"
    if not "".join(lines).strip():
        return "it is empty"
    first = lines[0].strip()
    sign = re.match(r"[^\w\"']+(?=[^\W\d])", first)                    # what stands before the first column's name
    bare = first[sign.end():] if sign else first
    names = [c.strip(" \"") for c in bare.split(",")] if "," in bare else re.findall(r"\w+", bare)
    lack = [c for c in need if c not in names]
    rows = [(n, ln.strip()) for n, ln in enumerate(lines[1:], 2) if ln.replace(",", "").strip()]
    # several entries on a line and no comma between them: something else separates them
    apart = [(ln, what) for ln, what in ((bare, "its column names"), (rows[0][1] if rows else "", "the numbers of its "
                                                                                                "rows"))
             if "," not in ln and len(re.findall(r"[\w.+-]+", ln)) > 1]
    keeps = []
    if lack:
        keeps.append(f"that it names no {', '.join(lack)} column{'s' if len(lack) > 1 else ''}")
    else:
        if sign:
            keeps.append(f"the `{ascii(sign.group().strip())[1:-1]}` before its column names")
        if apart:
            by = re.sub(r"[\w.+\-\s]", "", apart[0][0])[:1]
            keeps.append((f"the `{by}`" if by else "the tabs" if "\t" in apart[0][0] else "the spaces") + " between "
                         + " and between ".join(what for _ln, what in apart) + " (a comma separates them)")
    if not keeps and len(rows) < least:
        keeps.append(f"that it holds {len(rows)} rows of numbers" + (f", fewer than {least}" if least > 1 else ""))
    for n, ln in rows if not keeps else ():
        try:
            if len([float(c) for c in next(csv.reader([ln]))]) == len(names):
                continue
        except (ValueError, csv.Error):
            pass
        keeps.append(f"its line {n}, `{ln[:120]}`, which is no row of {len(names)} numbers")     # (120: a display cap)
        break
    return f"its first line is `{first[:240]}`" + (", and what keeps it from being read is " + " and ".join(keeps)
                                                   if keeps else "")                             # (240: a display cap)


def unread_said(said: str, path, need=("x", "y"), least: int = 1) -> str:
    """`said`, the words of a finding that a per-level file is not read, with what keeps it from being read beside them
    where the file is on disk (unread_why)."""
    why = unread_why(path, need, least)
    return f"{said}: {why}" if why else said


# A printed number: its mantissa's digits before and after the point (the sign and the exponent are not digits of it)
_NUMBER = re.compile(r"[-+]?(\d+)\.?(\d*)(?:[eE][-+]?\d+)?")
# SETTINGS that decide no verdict: how much of a file is held in memory at once while its numbers are scanned, and
# how many files' counts are kept while each file is unchanged (its size and modification time)
_SCAN_BLOCK = 1 << 22
_SCANNED_FILES = 256


def printed_digits(path) -> int | None:
    """The significant digits a file prints its numbers with: the most any of its numbers prints, from its first
    non-zero digit to the last digit its mantissa writes (a printed trailing zero counted; what a number CARRIES, to its
    last non-zero digit, is the measure the digits contradiction reads, core.catalogue_inputs.carried_short_of). EVERY number of the file is read (7 Nov 2026: only the first
    400 numbers of its first 20000 characters were, so a file whose first rows print fewer digits than the rest, such
    as zeros and short coordinates on a boundary, was given fewer digits than it prints, and the floors that count
    decides where no print_digits is declared were wider than its printing). None when the file prints no number or
    cannot be read."""
    try:
        st = Path(path).stat()
        return _scan_digits(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)
    except OSError:
        return None


@functools.lru_cache(maxsize=_SCANNED_FILES)
def _scan_digits(path: str, size: int, mtime_ns: int) -> int | None:
    """printed_digits of the file at `path` as it is at (`size`, `mtime_ns`): its text in blocks, each cut at its last
    line end (no number spans two lines), every number of every block counted."""
    best, rest = 0, ""
    with open(path, errors="ignore") as fh:
        while True:
            block = fh.read(_SCAN_BLOCK)
            if not block:
                break
            text, cut = rest + block, (rest + block).rfind("\n")
            text, rest = (text[:cut + 1], text[cut + 1:]) if cut >= 0 else ("", text)
            best = max([best] + [len((a + b).lstrip("0")) for a, b in _NUMBER.findall(text)])
    best = max([best] + [len((a + b).lstrip("0")) for a, b in _NUMBER.findall(rest)])
    return best or None


def digits_of(*paths):
    """The print digits of files; the fewest of the files' (the coarser identity); None (full precision) when none
    says. A file beside a config.json (a side's file) takes that side's print digits by the catalogue's one reader of
    the datum (core.catalogue_inputs.declared_print_digits: the declared print_digits, else full precision, 17; batch
    10Q item 13, 12 Nov 2026: until then the digits the file printed, where none was declared, a second reader). A file
    beside no config.json -- the task's deliverables in the working directory, outside the side folders -- is covered
    by no declaration (print_digits states the files the checks read: the dumps, step and interface files), so the
    digits it prints are counted, the count the contradiction rule makes of a side's files (printed_digits)."""
    import json as _json
    got = []
    for pth in paths:
        pth = Path(pth)
        cfg_path = pth.parent / "config.json"
        dg = None
        if cfg_path.is_file():
            try:
                cfg = _json.loads(cfg_path.read_text() or "{}")
            except (OSError, ValueError):
                cfg = {}
            from core.catalogue_inputs import declared_print_digits
            dg = declared_print_digits(cfg if isinstance(cfg, dict) else {})
        else:
            dg = printed_digits(pth)
        if dg:
            got.append(int(dg))
    return min(got) if got else None


def coord_of(*paths) -> float:
    """The coordinate identity of files relative to its scale (interface_stats.coord_rel of digits_of)."""
    return coord_rel(digits_of(*paths))


def fields_of(header: list[str]) -> dict[str, list[int]]:
    """{field: column indices}: the fields named by the DECLARED column names (tools.interface_stats.field_groups:
    ux, uy[, uz] -> u, T a field of its own; the column count never decides); the coordinates x, y, z and the
    columns named like interface fluxes (q, qn, qx, qy, qz, tx, ty, tz) are not fields."""
    from tools.interface_stats import field_groups
    skip = {"x", "y", "z", "q", "qn", "qx", "qy", "qz", "tx", "ty", "tz"}
    names = [n for n in header if n not in skip]
    return {f: [header.index(c) for c in cols] for f, cols in field_groups(names).items()}


def dim_of(header: list[str], rows: np.ndarray) -> int:
    """3 when the file carries a z column that varies (a three-dimensional side), else 2."""
    if "z" in header and len(rows) and float(np.ptp(rows[:, header.index("z")])) > 0.0:
        return 3
    return 2


def _per_point(v, q: int):
    """A coefficient as a per-point array: a number (or an array of q numbers) -> (q,); None stays None."""
    if v is None:
        return None
    a = np.asarray(v, float)
    return np.full(q, float(a)) if a.ndim == 0 else a.reshape(q)


def _K_per_point(K, q: int, d: int) -> np.ndarray:
    """k as (q, d, d): a number k I, a d x d matrix, or the per-point tensors the one reader gives
    (core.catalogue_inputs.coefficients_at)."""
    K = np.asarray(K, float)
    if K.ndim == 0:
        return float(K) * np.broadcast_to(np.eye(d), (q, d, d))
    if K.ndim == 2:
        return np.broadcast_to(K, (q, d, d))
    return K.reshape(q, d, d)


def finite_strain(spec: dict) -> bool:
    """The displacement's spec declares finite strain (config.json "kinematics": "finite_strain", catalogue_inputs.
    coefficients_at): its stress is St. Venant-Kirchhoff's first Piola-Kirchhoff stress."""
    return spec.get("kinematics") == "finite_strain"


def stress(G: np.ndarray, spec: dict, T=None):
    """The stress of a displacement at points, (q, d, d) from G (q, d, d) [component, derivative]: sigma(u) = lambda
    tr(eps) I + 2 mu eps (minus beta T I with the temperature T (q,) of a stated thermal load); at finite strain
    (finite_strain) the first Piola-Kirchhoff stress P = F S of St. Venant-Kirchhoff, F and S from
    tools.pde_consistency._svk (the one definition the weak form uses)."""
    q, m, d = G.shape
    mu, lam = _per_point(spec["mu"], q), _per_point(spec["lam"], q)
    if finite_strain(spec):
        from tools.pde_consistency import _svk
        F, S = _svk(G, lam, mu)
        return np.einsum("pik,pkj->pij", F, S)
    eps = 0.5 * (G + np.transpose(G, (0, 2, 1)))
    tr = np.trace(eps, axis1=1, axis2=2)
    sig = 2.0 * mu[:, None, None] * eps + (lam * tr)[:, None, None] * np.eye(d)[None]
    beta = _per_point(spec.get("beta"), q)
    if beta is not None and np.any(beta != 0.0) and T is not None:
        sig = sig - (beta * np.asarray(T, float))[:, None, None] * np.eye(d)[None]
    return sig


def conormal(G: np.ndarray, n: np.ndarray, spec: dict, T=None):
    """The outward conormal flux q = -A(grad u) . n at points: G (q, m, d) the field's gradient there, n (q, d) the
    outward unit normal; `spec` {"k": a number, a d x d matrix, or (q, d, d) per point} for a scalar field, {"lam",
    "mu"[, "beta"][, "kinematics"]} (numbers or (q,) per point) for a displacement (T (q,) the temperature of a stated
    thermal load; "kinematics": "finite_strain" the first Piola traction, stress). A scalar's flux is (q,), a
    traction's (q, d); None when the spec does not fit the field."""
    q, m, d = G.shape
    if m == 1 and "k" in spec:
        K = _K_per_point(spec["k"], q, d)
        return -np.einsum("pi,pij,pj->p", n, K, G[:, 0, :])
    if m == d and "lam" in spec and "mu" in spec:
        return -np.einsum("pij,pj->pi", stress(G, spec, T), n)
    return None


def conormal_change(G: np.ndarray, dG: np.ndarray, n: np.ndarray, spec: dict, dT=None):
    """The change of the outward conormal flux for a change dG (q, m, d) of the gradient at G (and dT of a stated
    thermal load's temperature): conormal(dG, n, spec, dT) for a flux linear in the gradient; at finite strain the
    tangent -(dG S + F dS) . n, dS = lambda tr(dE) I + 2 mu dE, dE = (F^T dG + dG^T F) / 2 (tools.pde_consistency.
    _svk_dS: the tangent the weak form's norm uses). None when the spec does not fit the field."""
    q, m, d = G.shape
    if not (m == d and "lam" in spec and "mu" in spec and finite_strain(spec)):
        return conormal(dG, n, spec, dT)
    from tools.pde_consistency import _svk, _svk_dS
    mu, lam = _per_point(spec["mu"], q), _per_point(spec["lam"], q)
    F, S = _svk(G, lam, mu)
    dP = np.einsum("pik,pkj->pij", dG, S) + np.einsum("pik,pkj->pij", F, _svk_dS(F, dG, lam, mu))
    return -np.einsum("pij,pj->pi", dP, n)


def coefficient_norm(spec: dict, d: int, q: int | None = None, G=None):
    """The factor by which a change of the gradient moves the flux: |k| (a matrix: its spectral norm) for a scalar
    field, d |lambda| + 2 |mu| for a stress; per point where the coefficient is given per point (q points). At finite
    strain, at the gradients G (q, d, d), the bound of the tangent (conormal_change) in spectral norms:
    |dP| <= |dG| |S| + |F| |dS|, |dS| <= (d |lambda| + 2 |mu|) |dE| and |dE| <= |F| |dG|, so the factor is
    |S| + (d |lambda| + 2 |mu|) |F|^2 per point (to first order in dG; at F = I, S = 0 the small-strain factor)."""
    if "k" in spec:
        K = np.asarray(spec["k"], float)
        if K.ndim == 0:
            return abs(float(K))
        if K.ndim == 2:
            return float(np.linalg.norm(K, 2))
        return np.linalg.norm(K.reshape(-1, d, d), 2, axis=(1, 2))
    lam, mu = np.asarray(spec.get("lam", 0.0), float), np.asarray(spec.get("mu", 0.0), float)
    if finite_strain(spec) and G is not None:
        from tools.pde_consistency import _svk
        nq = len(G)
        F, S = _svk(np.asarray(G, float), _per_point(lam, nq), _per_point(mu, nq))
        return (np.linalg.norm(S, 2, axis=(1, 2))
                + (d * np.abs(_per_point(lam, nq)) + 2.0 * np.abs(_per_point(mu, nq)))
                * np.linalg.norm(F, 2, axis=(1, 2)) ** 2)
    return d * np.abs(lam) + 2.0 * np.abs(mu)


def own_quantities(S, header: list[str], rows: np.ndarray, field: str, coeff: dict, P, facets, normals=None) -> dict:
    """The side's OWN trace and outward conormal flux of `field` at points P (q, d) of its interface cells S
    (core.interface_refinement.InterfaceCells; `facets` (q,) the facet holding each point), from its dump (`header`,
    `rows`) through the cell each point's facet bounds: {"trace" ((q,) or (q, m)), "flux" ((q,), (q, d), or None
    where `coeff` states no coefficient for the field), "vb" (q,) and "fb" (q,) or None: what rounding each printed
    nodal value by eps of itself moves the trace and the flux by, at most eps times them (sum_a |phi_a| |u_a|, and
    |A| sum_a |grad phi_a| |u_a| plus |beta| times the temperature's), "why" when the field cannot be read}.

    `coeff` states the operator per field, from the side's configuration: {"<scalar field>": {"k": number or dxd},
    "<vector field>": {"lam": lambda, "mu": mu, "beta": beta or None, "temperature": "<scalar field>" or None[,
    "kinematics": "finite_strain"]}}, or {"why": reason} for a field whose declared model's flux is not computed
    (catalogue_inputs.coefficients_at). At finite strain the flux's rounding factor is coefficient_norm's at the
    field's gradients.
    `normals` (q, d): the outward unit normal at each point where it is not its facet's own (a facet on a curved piece
    of Gamma: its isoparametric normal there, core.interface_refinement.at); None: each facet's own normal."""
    from core import interface_refinement as IR
    flds = fields_of(header)
    cols = flds.get(field)
    if cols is None:
        return {"trace": None, "flux": None, "vb": None, "fb": None, "why": f"the dump holds no field {field}"}
    P = np.asarray(P, float)
    facets = np.asarray(facets, int)
    U = rows[:, cols].reshape(len(rows), -1)
    ev = IR.evaluate(S, U, P, facets)
    out = {"trace": ev["value"][:, 0] if U.shape[1] == 1 else ev["value"], "flux": None, "vb": ev["vb"],
           "fb": None, "why": None}
    spec = (coeff or {}).get(field)
    if spec is None:
        return out
    if spec.get("why"):
        out["why"] = spec["why"]
        return out
    T, tb = None, 0.0
    if spec.get("beta") is not None and np.any(np.asarray(spec["beta"], float) != 0.0) and spec.get("temperature"):
        tc = flds.get(spec["temperature"])
        if tc is None or len(tc) != 1:
            out["why"] = f"the thermal load names field {spec['temperature']}, which the dump does not hold"
            return out
        et = IR.evaluate(S, rows[:, tc], P, facets, grad=False)
        T, tb = et["value"][:, 0], et["vb"]
    q = conormal(ev["grad"], S.normal[facets] if normals is None else np.asarray(normals, float), spec, T)
    if q is None:
        return out
    out["flux"] = q
    beta = _per_point(spec.get("beta"), len(P))
    out["fb"] = (coefficient_norm(spec, S.d, G=ev["grad"] if finite_strain(spec) else None) * ev["gb"]
                 + (np.abs(beta) * tb if beta is not None else 0.0))
    return out


def coordinate_slopes(S, header: list[str], rows: np.ndarray, field: str, coeff: dict, P, facets, normals=None,
                      coeff_shift: list | None = None, dx: float | None = None) -> dict:
    """{"trace" (q, d), "flux" (q, d) or None, "coefficient" (q, d) or None, "xb" (q, d), "reach" (q, d), "trace_t"
    (q, d), "trace_n" (q,), "flux_t" (q, d) or None, "flux_n" (q,) or None}: per point of P (q, d) on the side's
    interface cells and per coordinate c, the slopes |d u_h / d x_c| of its own trace (the Euclidean length over the
    field's components) and |d q_h / d x_c| of its own outward conormal flux, xb = sum_a |phi_a| |X_a,c| and the
    distance the inversion reached (interface_refinement.evaluate): what moving the point it is read at moves them by,
    to first order (catalogue_inputs._coordinate_printing). "trace_t" and "flux_t" are the slopes of the tangential
    derivative, D (I - n n^T) per column c, and "trace_n" and "flux_n" the length of the normal derivative D n, n the
    normal below: a move along the facet acts through the first, a move normal to it through the second.
    The trace's slope is its own field's gradient; the flux's, that of its field part, -A(d_c grad u_h) . n from the
    field's second derivatives in the physical coordinates (interface_refinement._physical_hessians; at finite strain
    the tangent's change for d_c grad u_h, conormal_change), plus that of
    its coefficient, (q(A at x + dx e_c) - q(A at x)) / dx with `coeff_shift` the coefficient at the points moved by
    dx along axis c (a forward difference of the declared expression, as the boundary check differentiates its data;
    zero for a coefficient constant over the cell); "coefficient" holds that part's slopes alone (a coefficient is read
    at the physical point, which the printed nodes move where the field's reference point stays). Each slope is the
    whole derivative: a point read moves beside its facet as well as along it, a printed one too (its foot on the
    chord of the facet's printed vertices and that foot's preimage are rounded, and a printed facet bends off the
    chord; until 26 Nov 2026 `along_facet` gave the slopes along the facet, D (I - n n^T), for printed points, which
    left that out). The normal as own_quantities takes it (`normals`, else each facet's own); its own change with the
    point, on a curved facet, is not included (a first-order term there). What the printed nodes change of the
    gradient and the normal at a fixed reference point is printed_node_change's."""
    from core import interface_refinement as IR
    flds = fields_of(header)
    cols = flds.get(field)
    if cols is None:
        return {"trace": None, "flux": None, "xb": None, "reach": None}
    P = np.asarray(P, float)
    facets = np.asarray(facets, int)
    U = rows[:, cols].reshape(len(rows), -1)
    ev = IR.evaluate(S, U, P, facets, hess=True)
    n = S.normal[facets] if normals is None else np.asarray(normals, float)

    Pt = np.eye(S.d)[None] - np.einsum("qi,qj->qij", n, n)      # the projection onto the facet's tangent space

    def slopes(D):                                             # D (q, components, d): its length per column c
        return np.linalg.norm(D, axis=1)

    def along(D):                                              # D (I - n n^T): the tangential derivative, per column c
        return np.linalg.norm(np.einsum("qme,qec->qmc", D, Pt), axis=1)

    def across(D):                                             # D n: the normal derivative, its length
        return np.linalg.norm(np.einsum("qmc,qc->qm", D, n), axis=1)

    out = {"trace": slopes(ev["grad"]), "flux": None, "coefficient": None, "xb": ev["xb"], "reach": ev["reach"],
           "trace_t": along(ev["grad"]), "trace_n": across(ev["grad"]), "flux_t": None, "flux_n": None}
    spec = (coeff or {}).get(field)
    if spec is None or spec.get("why"):
        return out
    T = dT = None
    if spec.get("beta") is not None and np.any(np.asarray(spec["beta"], float) != 0.0) and spec.get("temperature"):
        tc = flds.get(spec["temperature"])
        if tc is None or len(tc) != 1:
            return out
        et = IR.evaluate(S, rows[:, tc], P, facets)
        T, dT = et["value"][:, 0], et["grad"][:, 0, :]
    q0 = conormal(ev["grad"], n, spec, T)
    if q0 is None:
        return out
    q0 = np.asarray(q0, float).reshape(len(P), -1)
    Dq = np.zeros((len(P), q0.shape[1], S.d))                 # d q_h / d x_c: its field part
    Dc = np.zeros((len(P), q0.shape[1], S.d))                 # and its coefficient's
    for c in range(S.d):
        Dq[:, :, c] = np.asarray(conormal_change(ev["grad"], ev["hess"][..., c], n, spec,
                                                 None if dT is None else dT[:, c]), float).reshape(len(P), -1)
        if coeff_shift is not None and dx and coeff_shift[c] is not None:
            qs = conormal(ev["grad"], n, coeff_shift[c], T)
            if qs is not None:
                Dc[:, :, c] = (np.asarray(qs, float).reshape(len(P), -1) - q0) / dx
    out["flux"] = slopes(Dq + Dc)
    out["coefficient"] = slopes(Dc)
    out["flux_t"], out["flux_n"] = along(Dq + Dc), across(Dq + Dc)
    return out


def printed_node_change(S, header: list[str], rows: np.ndarray, field: str, coeff: dict, P, facets,
                        normals=None) -> np.ndarray | None:
    """(q,) or None: THE PRINTED NODES AT A FIXED REFERENCE POINT. Per unit e, a bound of the first-order change of the
    side's own outward conormal flux at each point of P (q, d) on its interface cells (`facets` (q,)) when every node
    coordinate its cell and its facet are printed with moves by at most e of itself, |dX_b,c| <= e |X_b,c|, the
    point held at its reference coordinates in its cell (the own field is read there: own_quantities). None where the
    field's flux is not computed (no coefficient, or a model own_quantities gives no flux for).

    THE GRADIENT. grad u_h = J^-T sum_a u_a grad_xi phi_a with J = sum_b X_b (x) grad_xi phi_b; from
    d(J^-1) = -J^-1 dJ J^-1, a change dX_b of the nodes changes it by d(d_j u_i) = -sum_b d_j phi_b sum_c d_c u_i
    dX_b,c (d_j phi_b the physical shape gradients at the point), so |d(d_j u_i)| <= e g_ij,
    g_ij = sum_b |d_j phi_b| sum_c |d_c u_i| |X_b,c|: of size e |X| / h |grad u_h|. The flux is linear in that change
    through the conormal (conormal_change: K, the stress, or the finite-strain tangent at grad u_h; a thermal load's
    temperature, read at the fixed reference point, does not move), so its component l moves by at most
    e sum_ij |L_l,ij| g_ij, L that map's coefficients.
    THE NORMAL. q = -A n is linear in n (A = K grad u_h, the stress, or the first Piola stress), and a unit normal moves
    perpendicular to itself: dn = (I - n n^T) dn, |dq| <= ||A (I - n n^T)|| |dn| (spectral norm; in 2-D |A t| |dn|, t
    the tangent). A straight facet's normal from its printed vertices (interface_refinement.interface_cells): in 2-D
    from t = V1 - V0, dn = t (n . dt) / |t|^2 and |n . dt| <= e sum_c |n_c| (|V0_c| + |V1_c|); in 3-D from a x b (a
    triangle's edges V1 - V0 and V2 - V0, a quadrilateral's diagonals V2 - V0 and V3 - V1),
    |dn| <= |d(a x b)| / |a x b| <= (|da| |b| + |a| |db|) / |a x b|, |da| <= e || |V_end| + |V_start| ||. A curved
    facet's isoparametric normal J^-T N / |J^-T N| (`normals` given, the facet on an arc of Gamma: interface_refinement.
    _iso_normal): from the same d(J^-1), dn = -(I - n n^T) sum_b grad phi_b (dX_b . n), so |dn| <=
    e sum_b |(I - n n^T) grad phi_b| sum_c |n_c| |X_b,c| (only the facet's own nodes have a tangential gradient on it).
    LEFT OUT: terms of second order in e; the rounding of the inversion of the d x d Jacobian itself (a backward error
    of a few units of roundoff relative to its LU factors, Higham 2002, sec. 14.3), which the e of the caller does not
    count. A point that moves with the printing (a printed point, or one computed from the printed nodes) moves what
    is read there by more: that is the caller's other term (catalogue_inputs._coordinate_printing)."""
    from core import interface_refinement as IR
    flds = fields_of(header)
    cols = flds.get(field)
    spec = (coeff or {}).get(field)
    if cols is None or spec is None or spec.get("why"):
        return None
    P = np.asarray(P, float)
    facets = np.asarray(facets, int)
    q, d = len(P), S.d
    U = rows[:, cols].reshape(len(rows), -1)
    m = U.shape[1]
    n = S.normal[facets] if normals is None else np.asarray(normals, float)
    T = None
    if spec.get("beta") is not None and np.any(np.asarray(spec["beta"], float) != 0.0) and spec.get("temperature"):
        tc = flds.get(spec["temperature"])
        if tc is None or len(tc) != 1:
            return None
        T = IR.evaluate(S, rows[:, tc], P, facets, grad=False)["value"][:, 0]
    Pt = np.eye(d)[None] - np.einsum("qi,qj->qij", n, n)          # the projection onto the facet's tangent space
    curved = set(IR._arc_info(S)) if normals is not None else set()
    G = np.zeros((q, m, d))
    M = np.zeros((q, d, d))                                       # M_jc = sum_b |d_j phi_b| |X_b,c|
    dn = np.zeros(q)                                              # |dn| per unit e
    cell = S.owner[facets]
    by: dict = {}
    for i, c in enumerate(cell):
        by.setdefault(S.keys[int(c)], []).append(i)
    for key, idx in by.items():
        idx = np.asarray(idx, int)
        conn = np.asarray([S.cells[int(c)] for c in cell[idx]], int)
        _phi, gphi = IR._invert(S.X, key, conn, P[idx], S.tol)     # the one inversion, as own_quantities reads
        if gphi is None:                                           # cells of a lower dimension: no gradient
            return None
        Xa = np.abs(S.X[conn])                                     # (s, n, d)
        G[idx] = np.einsum("snd,snm->smd", gphi, U[conn])
        M[idx] = np.einsum("snj,snc->sjc", np.abs(gphi), Xa)
        iso = np.asarray([int(f) in curved for f in facets[idx]], bool)
        if iso.any():
            s = idx[iso]
            tg = np.linalg.norm(np.einsum("sij,snj->sni", Pt[s], gphi[iso]), axis=2)        # |(I - n n^T) grad phi_b|
            dn[s] = np.einsum("sn,sn->s", tg, np.einsum("snc,sc->sn", Xa[iso], np.abs(n[s])))
    flat = np.asarray([int(f) not in curved for f in facets], bool)
    if flat.any():
        per: dict = {}
        for f in sorted(set(int(x) for x in facets[flat])):
            V = S.vertices(f)
            if d == 2:
                per[f] = float(np.abs(S.normal[f]) @ (np.abs(V[0]) + np.abs(V[1]))) / float(np.linalg.norm(V[1] - V[0]))
                continue
            (a0, a1), (b0, b1) = ((0, 1), (0, 2)) if len(V) == 3 else ((0, 2), (1, 3))
            a, b = V[a1] - V[a0], V[b1] - V[b0]
            da = float(np.linalg.norm(np.abs(V[a1]) + np.abs(V[a0])))
            db = float(np.linalg.norm(np.abs(V[b1]) + np.abs(V[b0])))
            per[f] = (da * float(np.linalg.norm(b)) + float(np.linalg.norm(a)) * db) / float(np.linalg.norm(np.cross(a, b)))
        dn[flat] = [per[int(f)] for f in facets[flat]]
    # the gradient's part, through the coefficients of the linear map dG -> dq
    g = np.einsum("qic,qjc->qij", np.abs(G), M).reshape(q, m * d)
    L = []
    for i in range(m):
        for j in range(d):
            E = np.zeros((q, m, d))
            E[:, i, j] = 1.0
            Lij = conormal_change(G, E, n, spec)
            if Lij is None:
                return None
            L.append(np.abs(np.asarray(Lij, float).reshape(q, -1)))
    grad_part = np.linalg.norm(np.einsum("qlk,qk->ql", np.stack(L, axis=2), g), axis=1)
    # the normal's part: the flux's tensor on the tangent space times |dn|
    A = np.stack([np.asarray(conormal(G, np.broadcast_to(np.eye(d)[c], (q, d)), spec, T), float).reshape(q, -1)
                  for c in range(d)], axis=2)                                               # (q, components, d)
    normal_part = np.linalg.norm(np.einsum("qlc,qce->qle", A, Pt), 2, axis=(1, 2)) * dn
    return grad_part + normal_part


# THE FLUX A SIDE REPORTS: the interface file's contract (flux_study/REPORT.md, DESIGN_v6 section 10). A scalar field
# u has its outward conormal flux q = -A(grad u) . n_out in column q (or qn); a displacement (ux, uy) its traction
# sigma(u) n_out in tx, ty, which is -q (or qx, qy, which is q). Each is the side's OWN flux, taken in an element of its
# own that contains the point, with its own outward normal; the reported-vs-own statistics compare what the side reports
# with its own field's (core.catalogue_inputs).
_SCALAR_FLUX = ("q", "qn")


def reported_flux_columns(header: list[str], ncomp: int):
    """(column indices, sign that makes them the outward conormal flux q) of the flux a side reports for a field of
    `ncomp` components, or (None, None) when the file reports none."""
    if ncomp == 1:
        c = next((header.index(n) for n in _SCALAR_FLUX if n in header), None)
        return ([c], 1.0) if c is not None else (None, None)
    ax = "xyz"[:ncomp]
    if all(f"t{a}" in header for a in ax):
        return [header.index(f"t{a}") for a in ax], -1.0
    if all(f"q{a}" in header for a in ax):
        return [header.index(f"q{a}") for a in ax], 1.0
    return None, None


def reported_rows(path, d: int) -> tuple:
    """(points (n, d), {field: (trace (n, m), outward conormal flux (n, m) or None where the file reports none)}, None)
    of what a side REPORTS in its interface file at `path` (its own header names the columns: fields_of,
    reported_flux_columns), or (None, None, why) when the file cannot be read as a d-dimensional one."""
    try:
        hi, I = read_csv(Path(path))
    except (OSError, StopIteration, ValueError) as e:
        return None, None, unread_said(f"{Path(path).name} cannot be read ({type(e).__name__})", path)
    axes = ("x", "y", "z")[:d]
    if not set(axes) <= set(hi) or not len(I):
        return None, None, unread_said(f"{Path(path).name} has no {', '.join(axes)} columns or no rows", path, axes)
    if not np.isfinite(I).all():
        return None, None, f"{Path(path).name} holds non-finite numbers"
    P = I[:, [hi.index(c) for c in axes]]
    out = {}
    for name, cols in fields_of(hi).items():
        fc, sg = reported_flux_columns(hi, len(cols))
        out[name] = (I[:, cols], None if fc is None else sg * I[:, fc])
    return P, out, None


WEIGHTS_FILE_SAYS = "the name of a CSV file beside config.json, header x, y(, z), w, one row per point"


def weights_file_table(folder, cfg, key: str):
    """The table a result DECLARES under config.json `key` ("solution_weights", "interface_weights", "<kind>_weights"):
    the key NAMES a CSV file (relative to `folder`, the folder of that config.json) with the header x, y(, z), w and
    one row per point, its coordinates and its weight. None when config.json has no such key. ValueError naming what
    cannot be read: a value that is not a file name (one format: rows inline in config.json are refused), a missing
    file, another header, an entry that is not a finite number."""
    if not isinstance(cfg, dict) or cfg.get(key) is None:
        return None
    name = cfg[key]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"\"{key}\" must be {WEIGHTS_FILE_SAYS}, not the rows themselves")
    path = Path(folder) / name.strip()
    try:
        head, rows = read_csv(path)
    except OSError:
        raise ValueError(f"\"{key}\" names {name.strip()}, which cannot be read beside config.json")
    except (ValueError, StopIteration):
        raise ValueError(f"{path.name} is not a header line and rows of numbers of its width")
    want = [["x", "y", "w"], ["x", "y", "z", "w"]]
    if [h.lower() for h in head] not in want:
        raise ValueError(f"{path.name} has the header {', '.join(head)}; its header must be x, y, w or x, y, z, w")
    if not len(rows) or not np.isfinite(rows).all():
        raise ValueError(f"{path.name} lists no rows" if not len(rows) else f"{path.name} holds a non-finite number")
    return rows


def declared_weights(P, table, digits=None, key: str = "interface_weights"):
    """The weights a result DECLARES for its interface points (the table of the CSV file config.json
    "interface_weights" names, weights_file_table: rows x, y(, z), w, the weights of the quadrature its task
    prescribes at those points, e.g. the Gauss weights times the segment length or face area) at the points P (n, d),
    each matched to the declared point within the coordinate identity of `digits` print digits (interface_stats.
    coord_tol over the declared points; None: full precision). ValueError naming a point with no declared weight."""
    from scipy.spatial import cKDTree
    T = np.asarray(table, float)
    P = np.atleast_2d(np.asarray(P, float))
    if T.ndim != 2 or T.shape[1] != P.shape[1] + 1:
        raise ValueError(f"{key}: rows of {P.shape[1]} coordinates and a weight are needed")
    ext = float(np.ptp(T[:, :-1], axis=0).max()) or 1.0
    d, j = cKDTree(T[:, :-1]).query(P)
    tol = coord_tol(digits, ext, T[:, :-1])
    far = d > tol
    if np.any(far):
        # A FAILED LOOKUP IS SAID AT ITS IDENTITY (H1, 18 Nov 2026): the point, how far its nearest declared point lies
        # and the coordinate identity it was looked up at
        i = int(np.argmax(far))
        raise ValueError(f"{key} declares no weight at the point {P[i].tolist()}: its nearest declared point lies "
                         f"{float(d[i]):.3g} away, beyond the coordinate identity {tol:.3g} of "
                         + (f"{int(digits)} significant digits" if digits else "full precision")
                         + f" ({int(np.sum(far))} of the {len(P)} points find none)")
    return T[j, -1]


def plane_strain_lame(E: float, nu: float) -> tuple[float, float]:
    """(lambda, mu) from Young's modulus and Poisson's ratio (the plane-strain constants are the 3-D ones)."""
    return E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), E / (2.0 * (1.0 + nu))


def _finite(x) -> bool:
    return x is not None and math.isfinite(float(x))
