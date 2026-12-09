"""
General-purpose simulation quality checks.

These checks provide warnings about common issues. They do NOT prescribe
specific numbers — the agent must determine appropriate resolution, time
steps, etc. based on the physics of each specific problem.
"""

import logging
import math
import sys
from typing import Optional

logger = logging.getLogger("openpaso.quality")


def check_time_step(
    dt: float,
    h: float,
    wave_speed: Optional[float] = None,
    diffusivity: Optional[float] = None,
    scheme: str = "explicit",
) -> list[str]:
    """Check time step stability (CFL, Fourier number).

    These are mathematical stability conditions, not guidelines —
    violating them WILL cause the simulation to blow up.
    """
    warnings = []

    if scheme == "explicit":
        if wave_speed is not None and wave_speed > 0:
            cfl = dt * wave_speed / h
            if cfl > 1.0:
                warnings.append(
                    f"CFL = {cfl:.2f} > 1.0 — UNSTABLE for explicit scheme. "
                    f"Reduce dt to below {h / wave_speed:.2e}."
                )

        if diffusivity is not None and diffusivity > 0:
            fourier = dt * diffusivity / (h * h)
            if fourier > 0.5:
                warnings.append(
                    f"Fourier number = {fourier:.2f} > 0.5 — UNSTABLE for explicit diffusion. "
                    f"Reduce dt to below {0.5 * h * h / diffusivity:.2e}."
                )

    return warnings


def check_material_consistency(
    E: Optional[float] = None,
    nu: Optional[float] = None,
    density: Optional[float] = None,
) -> list[str]:
    """Check material parameter sanity — catches obvious errors."""
    warnings = []

    if nu is not None:
        if nu >= 0.5:
            warnings.append(
                f"Poisson ratio nu={nu} >= 0.5 — incompressible material. "
                f"Standard displacement formulations will lock. Use mixed method."
            )
        if nu < 0:
            warnings.append(f"Negative Poisson ratio nu={nu} — verify this is intended (auxetic).")
        if nu < -1.0 or nu > 0.5:
            warnings.append(f"Poisson ratio nu={nu} is outside physical range [-1, 0.5].")

    if E is not None and E <= 0:
        warnings.append(f"Non-positive Young's modulus E={E} — this is unphysical.")

    if density is not None and density <= 0:
        warnings.append(f"Non-positive density={density} — this is unphysical.")

    return warnings


def check_output_configured(solver: str, input_content: str) -> list[str]:
    """Check that the simulation will produce viewable output files."""
    warnings = []

    if solver == "fourc":
        if "IO/RUNTIME VTK OUTPUT" not in input_content:
            warnings.append(
                "No IO/RUNTIME VTK OUTPUT section found. "
                "Without it, no ParaView-readable output will be produced."
            )

    return warnings


# ── output-side validators (physics-agnostic; consume RESULTS, not setup) ──────
# Philosophy: catch silent-wrong results with checks that need NO physics knowledge
# and NO benchmark answer — finiteness, convergence honesty, conservation balance,
# and (when available) consistency against an independent monolithic re-solve.
# These feed the critic / result payload as warnings; they never hardcode a number
# tied to one physics (no Biot, no k*dt — those are problem-specific anchors).
import numpy as _np


def check_finite(values, label: str = "result") -> list[str]:
    """Flag NaN/Inf in a result array — a universal broken-run signal."""
    w = []
    a = _np.asarray(values, float)
    if a.size and not _np.all(_np.isfinite(a)):
        n = int((~_np.isfinite(a)).sum())
        w.append(f"{label}: {n}/{a.size} non-finite (NaN/Inf) values — result is invalid.")
    return w


# A NOTE OF THE RUN GATE, NOT A FINDING: the run tools keep every string that starts with these words out of the
# verdict and show it with the run's validation (tools/consolidated.py); the finiteness scan's notes start with them.
FINITENESS_NOT_ASSERTED = "finiteness not asserted"


def components_not_carried(values) -> list[int]:
    """THE COMPONENTS A FILE DOES NOT CARRY (8 Nov 2026, batch 10H item 3): the indices of the components of a field
    of two or more components (the columns of an array of n points, or cells, by m components) that are non-finite
    (NaN or Inf) at every one of its points while every other component is finite at every point. A code writes such a
    column for a degree of freedom its nodes do not have: 4C writes NaN for the z displacement of a 2-D structure
    (measured on 10 recorded run folders of a coupled 2-D structure: 640 of 1920 values, the z column, at every node
    of both output files). Such a column holds no value of the result, so the run gate names it in a note, not as a non-finite
    finding; the rule holds for every code and every field. [] (the finding stands) for a field of one component, a
    component non-finite at some of its points only, a field non-finite in every component, or a component left
    non-finite beside another that is non-finite somewhere."""
    a = _np.asarray(values, float)
    if a.ndim < 2 or a.shape[0] == 0:
        return []
    a = a.reshape(a.shape[0], -1)
    if a.shape[1] < 2:
        return []
    fin = _np.isfinite(a)
    gone = ~fin.any(axis=0)                     # non-finite at every point
    if not gone.any() or gone.all() or not fin[:, ~gone].all():
        return []
    return [int(j) for j in _np.flatnonzero(gone)]


def not_carried_note(values, label: str, gone: list[int]) -> str:
    """The note for the components a file does not carry (components_not_carried), one per field."""
    a = _np.asarray(values, float)
    n, m = int(a.shape[0]), int(a.reshape(a.shape[0], -1).shape[1])
    which = ", ".join(str(j + 1) for j in gone)
    return (f"{FINITENESS_NOT_ASSERTED} for {label} component{'s' if len(gone) > 1 else ''} {which} of {m}: "
            f"{'they are' if len(gone) > 1 else 'it is'} non-finite (NaN/Inf) at every one of its {n} points while "
            f"its other components are finite at every point, so the file does not carry "
            f"{'them' if len(gone) > 1 else 'it'} (a code writes such a column for a degree of freedom its nodes do "
            f"not have); the other components are judged and finite.")


def _finite_or_not_carried(values, label: str) -> list[str]:
    """check_finite, or the note for the components a file does not carry (components_not_carried)."""
    gone = components_not_carried(values)
    return [not_carried_note(values, label, gone)] if gone else check_finite(values, label=label)


# Field/mesh formats meshio reads ROBUSTLY and that carry numeric solution data.
# .xdmf/.xmf are deliberately excluded: meshio's XDMF reader can raise SystemExit
# on multi-grid files (killing the process), and solvers that emit XDMF also emit
# a companion .vtu here, so nothing is lost by scanning the .vtu instead.
_FINITE_SCANNABLE = (".vtu", ".vtk", ".vtp", ".pvtu", ".msh", ".vtkhdf")


_VTK_XML_SUFFIXES = (".vtu", ".pvtu", ".vtp", ".pvtp", ".vts", ".pvts", ".vtr", ".pvtr", ".vti", ".pvti", ".pvd")


def _vtk_xml_type(path) -> str:
    """The type attribute of a VTK XML file's VTKFile element, read from its first bytes ("" for any other file)."""
    import re as _re
    try:
        with open(str(path), "rb") as fh:
            head = fh.read(1024)
    except OSError:
        return ""
    m = _re.search(rb'<VTKFile[^>]*\btype="([^"]+)"', head)
    return m.group(1).decode("ascii", "replace") if m else ""


def vtk_index_entries(path) -> list:
    """The files a VTK XML index lists, resolved against the index's own folder: a parallel file's Piece Source
    attributes (.pvtu and the other parallel types) or a collection's DataSet file attributes (.pvd, or a collection
    written under another suffix, as dolfinx's VTKFile writes one under the name it is given).

    An index holds no data of its own ("The parallel file formats do not actually store any data in the file.
    Instead, the data is broken into pieces, each of which is stored in a serial XML file"; a collection lists the
    data files of a series; VTK File Formats, in The VTK User's Guide, 11th ed., Kitware 2010). meshio has no reader
    for an index (meshio 5.3: "Could not deduce file format" for .pvtu), so the gates read what it lists. Raises
    ValueError when the file is not such an index or lists no file.
    """
    import xml.etree.ElementTree as _ET
    from pathlib import Path as _P
    p = _P(str(path))
    try:
        root = _ET.parse(str(p)).getroot()
    except (_ET.ParseError, OSError) as exc:
        raise ValueError(f"{p.name}: not a readable VTK index ({exc})") from exc
    if root.get("type") == "Collection":
        listed = [el.get("file") for el in root.iter() if el.tag == "DataSet" and el.get("file")]
    else:
        listed = [el.get("Source") for el in root.iter() if el.tag == "Piece" and el.get("Source")]
    if not listed:
        raise ValueError(f"{p.name}: a VTK index that lists no file")
    return [p.parent / s for s in listed]


def _is_vtk_index(p) -> bool:
    """A .pvtu, or a VTK XML file whose type is a collection or a parallel type (PUnstructuredGrid, PPolyData, ...)."""
    if p.suffix.lower() == ".pvtu":
        return True
    if p.suffix.lower() not in _VTK_XML_SUFFIXES:
        return False
    t = _vtk_xml_type(p)
    return t == "Collection" or (t.startswith("P") and t[1:] in ("UnstructuredGrid", "PolyData", "StructuredGrid",
                                                                  "RectilinearGrid", "ImageData"))


def expand_result_files(paths) -> tuple[list, list]:
    """(files, problems): the run's output files with every VTK index replaced by the files it lists (an index may
    list another: a collection lists .pvtu files), each file once, in order; and (index, reason) for each index that
    cannot be read and each listed file that does not exist. An index itself is not returned: it holds no data
    (vtk_index_entries)."""
    from pathlib import Path as _P
    files, problems, seen = [], [], set()

    def _key(q):
        try:
            return q.resolve()
        except OSError:
            return q

    def _visit(q, depth):
        key = _key(q)
        if key in seen:
            return
        seen.add(key)
        if not _is_vtk_index(q):
            files.append(q)
            return
        try:
            listed = vtk_index_entries(q)
        except ValueError as exc:
            problems.append((q, f"{exc}"))
            return
        for r in listed:
            if not r.is_file():
                problems.append((q, f"{r.name}, a file {q.name} lists, does not exist"))
            elif depth < 2:                          # a collection of parallel files is the deepest VTK nesting
                _visit(r, depth + 1)
            else:
                problems.append((q, f"{r.name}, listed by {q.name}, nests VTK indices deeper than a collection of "
                                    "parallel files"))

    for p in list(paths):
        _visit(p if hasattr(p, "suffix") else _P(str(p)), 0)
    return files, problems


def _read_with_vtk(path):
    """(point_data, cell_data) read by VTK's own reader (pyvista) for a file meshio cannot read (meshio 5.3 refuses
    VTU file version 2.2, which dolfinx's VTKFile writes for Lagrange cells); None when VTK cannot read it either or
    reads no point. The artefact gate's reader (mesh_independence.read_nodal_mesh) falls back the same way."""
    try:
        import pyvista as _pv
        g = _pv.read(str(path))
        if not int(getattr(g, "n_points", 0) or 0):
            return None
        return ({k: g.point_data[k] for k in g.point_data.keys()},
                {k: [g.cell_data[k]] for k in g.cell_data.keys()})
    except BaseException:
        return None


def _scan_bp_finite(path) -> tuple[list[str], bool]:
    """Best-effort finiteness scan of an ADIOS2 .bp dataset (dolfinx VTXWriter).

    Mac stress audit 2026-07-18: an all-NaN field written ONLY via VTXWriter
    (.bp) was stamped VERIFIED because meshio cannot read .bp — the exact
    'fabricated result' the gate exists to catch (dolfinx Stokes/Taylor-Hood
    templates emit .bp exclusively). Scans via adios2 when importable.
    Returns (warnings, scanned?) — scanned=False when adios2 is unavailable
    so the caller can report that finiteness was NOT asserted.
    """
    try:
        import adios2
        import numpy as _np2
    except Exception:
        return [], False
    w = []
    try:
        with adios2.FileReader(str(path)) as f:
            for name in list(f.available_variables() or {}):
                try:
                    arr = _np2.asarray(f.read(name), float)
                except (ValueError, TypeError):
                    continue  # non-numeric variable (labels, connectivity strings)
                w += check_finite(arr, label=f"{getattr(path, 'name', path)}:{name}")
        return w, True
    except BaseException:
        # adios2 IS present but could not read the dataset: that is a CORRUPT
        # result file, not an unscannable format — report it as hard evidence
        # failure (verdict-flipping), unlike the missing-adios2 case above.
        return [
            f"{getattr(path, 'name', path)}: unreadable/corrupt result file — "
            "the gate could not read it to assert finiteness; the output "
            "cannot serve as verified run evidence."
        ], False


def check_result_files_finite(paths) -> list[str]:
    """Best-effort finiteness scan of a run's OUTPUT files, EVERY ONE of them.

    Attestation binds a claim to run evidence, but "a file exists" is not enough:
    a solve can exit 0 and write an output full of NaN/Inf — a fabricated-looking
    result. This reads each result file with meshio (plus adios2 for .bp) and
    flags non-finite values in any point/cell data, so the verification gate can
    reject it. If NONE of the output files could be scanned, that is reported
    too — a VERIFIED verdict must not silently imply a finiteness check that
    never ran. This never raises.

    EVERY FILE IS READ (7 Nov 2026, math review second pass, D): it read the first 25, a number of its own, so a NaN
    in a 26th file was not seen. Measured on the recorded run folder with the most output files (118 files, 20.8
    MB): 0.30 s for the first 25, 1.08 s for all; on four 66-file 4C folders 0.01-0.02 s against 0.04 s, and 33
    findings instead of 14.

    A VTK INDEX IS READ THROUGH THE FILES IT LISTS, AND A FILE MESHIO CANNOT READ GOES TO VTK'S OWN READER (7 Nov
    2026): meshio cannot read a .pvtu index, so every .pvtu was named "unreadable/corrupt" (1469 findings on the 379
    recorded folders that hold one, 377 of them 4C's runtime output), and it refuses the VTU 2.2 files dolfinx's
    VTKFile writes. An index holds no data, and what it lists is read instead (expand_result_files); 22 findings
    stand, each now with its reason: 21 listed pieces that do not exist and 1 truncated index.

    NOTES, NOT FINDINGS (8 Nov 2026, batch 10H items 3 and 4), each starting with FINITENESS_NOT_ASSERTED, which the
    run tools keep out of the verdict: a component a file does not carry (components_not_carried: non-finite at every
    point while the field's other components are finite; 4C's z displacement of a 2-D structure), and a .msh file
    meshio cannot read (a mesh, not a result). A field non-finite at some of its points, or in every component, keeps
    its finding, and so does every other file no reader can read.
    """
    w = []
    scannable_format_seen = False
    considered = 0
    try:
        import meshio  # noqa: F401
        from core.meshio_reader import read as meshio_read
    except Exception:
        return w
    # A .pvtu index is read through the pieces it lists (pvtu_pieces); an index that cannot be read, or a listed piece
    # that does not exist, is named like any unreadable result file.
    files, problems = expand_result_files(paths)
    for index, why in problems:
        considered += 1
        w.append(
            f"{index.name}: unreadable/corrupt result file ({why}) — the gate could not read it to assert "
            "finiteness; the output cannot serve as verified run evidence.")
    for p in files:
        suffix = p.suffix.lower()
        if suffix == ".bp":
            considered += 1
            bp_w, bp_scanned = _scan_bp_finite(p)
            w += bp_w
            # .bp counts as scannable only when adios2 actually read it —
            # without adios2 the format is unscannable in this environment.
            scannable_format_seen = scannable_format_seen or bp_scanned
            continue
        considered += 1
        if suffix not in _FINITE_SCANNABLE:
            continue
        try:
            m = meshio_read(p)                       # (core.meshio_reader: meshio's print-and-exit is an exception)
            point_data, cell_data = getattr(m, "point_data", {}), getattr(m, "cell_data", {})
        except BaseException:
            # A best-effort scan must NEVER take down the run — some meshio
            # readers even raise SystemExit on malformed input. A file meshio
            # cannot read goes to VTK's own reader (_read_with_vtk); a file with
            # a SCANNABLE suffix that neither reads is a CORRUPT result file,
            # not an unscannable format (stress audit F1: a garbage-only .vtu
            # was stamped VERIFIED with the honesty note relegated to
            # 'validation'). Report it as a hard, verdict-flipping finding —
            # a result the gate cannot read is not verified run evidence.
            got = _read_with_vtk(p) if suffix in _VTK_XML_SUFFIXES else None
            if got is None and suffix == ".msh":
                # A .MSH FILE IS A MESH, NOT A RESULT (8 Nov 2026, batch 10H item 4): Gmsh's format, which a run
                # writes or reads as its mesh; one meshio cannot read is not a corrupt result (measured: the 13
                # recorded .msh files meshio cannot read were each named "unreadable/corrupt result file", which
                # refused their runs' evidence). It is named in a note, and no value in it is judged.
                w.append(f"{FINITENESS_NOT_ASSERTED} for {p.name}: meshio cannot read it, and a .msh file is a "
                         "mesh, not a result, so it is not called corrupt; no value in it is judged.")
                continue
            if got is None:
                w.append(
                    f"{p.name}: unreadable/corrupt result file — the gate could "
                    "not read it to assert finiteness; the output cannot serve as "
                    "verified run evidence.")
                continue
            point_data, cell_data = got
        # Only mark as scanned AFTER a successful read — otherwise an unreadable
        # .vtu would suppress the honesty note without any check having run.
        scannable_format_seen = True
        # a component non-finite at every point beside finite ones is a component the file does not carry: a note,
        # not a finding (components_not_carried; 8 Nov 2026, batch 10H item 3)
        for name, arr in list(point_data.items()):
            w += _finite_or_not_carried(arr, f"{p.name}:{name}")
        for name, blocks in list(cell_data.items()):
            for i, arr in enumerate(blocks):
                w += _finite_or_not_carried(arr, f"{p.name}:{name}[{i}]")
    if considered and not scannable_format_seen and not w:
        # `not w`: when a hard corrupt-file finding was already emitted, the
        # note below would be misleading (the format IS scannable here — the
        # file is corrupt) and redundant (the hard finding flips the verdict).
        # Not a NaN finding — an honesty note: no output file was in a
        # format scannable in this environment (e.g. only .xplt, or .bp
        # without adios2), so finiteness is NOT asserted by the gate.
        w.append(
            "finiteness not asserted: none of the output files are in a "
            "scannable format (meshio: "
            + ", ".join(_FINITE_SCANNABLE)
            + "; .bp needs the adios2 python package) — verify field values "
            "independently.")
    return w


def _walk_nonfinite(obj, label: str) -> list[str]:
    import math
    w = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            w += _walk_nonfinite(v, f"{label}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            w += _walk_nonfinite(v, f"{label}[{i}]")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            w.append(f"{label}: non-finite value ({obj}) — result is invalid.")
    return w


# stdout NaN/Inf only where it clearly denotes a numeric RESULT (after = or :,
# optionally bracketed), so prose/paths can't trigger a false downgrade.
import re as _re
# Also matches arrow ("max(u) -> nan") and copula ("residual is nan") headline
# forms (stress audit F2) — still anchored to a result-introducing token so
# prose ("infinite domain", "information") cannot false-trigger.
_STDOUT_NONFINITE = _re.compile(
    r"(?:[=:]|->|→|\bis\b)\s*[\[(]?\s*[+-]?(?:nan|inf|infinity)\b", _re.I)


def check_summary_finite(work_dir, stdout_text: str = "") -> list[str]:
    """Scan a run's HEADLINE numbers — results_summary.json and stdout — for
    NaN/Inf. The mesh-file scan alone misses these: a summary can report
    ``"max_value": Infinity`` (the number the user actually reads) while the VTU
    field stays finite. json.loads parses bare Infinity/NaN to floats, which the
    walk then catches. Never raises.
    """
    import json as _json
    from pathlib import Path as _P
    w = []
    try:
        wd = _P(work_dir)
        for js in sorted(wd.rglob("results_summary.json")):
            try:
                w += _walk_nonfinite(_json.loads(js.read_text()), js.name)
            except Exception:
                continue
    except Exception:
        pass
    if stdout_text and _STDOUT_NONFINITE.search(stdout_text):
        w.append("stdout reports a non-finite (NaN/Inf) numeric result.")
    return w


def check_convergence(converged: bool, residual: float, tol: float) -> list[str]:
    """A non-converged coupled/iterative solve must NOT be reported as a result.
    The single most general silent-wrong guard."""
    w = []
    if not converged:
        w.append(
            f"NOT CONVERGED (residual {residual:.3e} > tol {tol:.1e}) — the reported "
            f"quantities are NOT trustworthy and must not be treated as a solution."
        )
    return w


# ── THE INTERFACE OF A 2-D SIDE IS A CURVE, AND A CURVE MAY BEND ──────────────
# Measured on an exactly balanced exchange across a two-leg seam, each side
# sampling it at its own points: a 2-D point set on a polyline has two nonzero
# singular values, so it was read as a SURFACE and given Delaunay area weights
# (the triangles fill the region between the two legs), and the balance read
# 26.9% -> 28.2% -> 28.8% "NOT balanced", not shrinking. The same straight-line
# reading took one normal, one plane and one axis for a whole bent interface in
# the audit's interface checks. A curve is ordered along itself and measured
# along its own length, leg by leg.


def _in_plane(c):
    """(uv, None): the points as two coordinates, or (None, why). Two columns are
    taken as given; three only when one column is constant (a 2-D problem
    written with a z column), and that column is left out."""
    if c.shape[1] == 2:
        return c, None
    if c.shape[1] == 3:
        span = float(_np.max(_np.ptp(c, axis=0))) or 1.0
        flat = [j for j in range(3) if float(_np.ptp(c[:, j])) <= _coord_tol(None, span, c)]
        if flat:
            return c[:, [j for j in range(3) if j != flat[-1]]], None
        return None, "the points do not lie in a plane of constant x, y or z"
    return None, f"the points have {c.shape[1]} coordinates"


def _leg_endpoints(leg):
    """(P0, P1) of one declared leg, given as ("x"|"y", position, from, to) -- the
    leg x = position (or y = position) running from `from` to `to` -- or as
    ((x0, y0), (x1, y1))."""
    if isinstance(leg, (list, tuple)) and len(leg) == 4 and str(leg[0]).lower() in ("x", "y"):
        pos, a, b = float(leg[1]), float(leg[2]), float(leg[3])
        if str(leg[0]).lower() == "x":
            return _np.array([pos, a]), _np.array([pos, b])
        return _np.array([a, pos]), _np.array([b, pos])
    p0, p1 = leg
    return _np.asarray(p0, float)[:2], _np.asarray(p1, float)[:2]


def interface_curve(coords, legs=None, allow_gaps=False, digits=None):
    """The interface points as ONE curve in their plane: (curve, None), or (None, why).

    The interface of a 2-D side is a curve whatever its shape: a straight line,
    a polyline of straight legs (one subdomain's corner cut out of the other), or
    an arc. Its points are ordered along it -- by the declared `legs` when the
    caller has them, else along the chain of nearest points -- and each gets its
    distance along the curve, measured through any corner a step cuts.

    `curve` holds: "uv" (the points as two coordinates), "order" (point indices
    along the curve), "s" (each point's distance along it), "length", "closed" and
    "close" (only declared legs that end where they began close; a chain of
    points is read as open), and "legs": one entry per straight run, with "idx"
    (its points, a corner point in both legs it joins), "t" (unit direction along
    the curve), "n" (t turned by +90 degrees), "c" (its centre), "length" and
    "straight".

    Only a point set that plainly is one curve is returned as one. Two rows of a
    surface strip, or a zig-zag through one, also chain into a path, so a chain
    that comes back within a spacing or two of itself far along the curve, or
    that turns at most of its points, is refused (a corner turns once, and its
    two legs part as they leave it).

    A chain with a step many spacings long in it falls apart and is refused, unless
    `allow_gaps`: then the pieces either side of such a step are read as the one
    curve with a stretch left unsampled (probe points that leave out the part of
    the interface near a corner are this shape), no leg crosses the gap, and
    curve["gaps"] lists each gap as the chain positions it joins. Only callers that
    read the legs ask for this; an integral over the gap would be a guess.
    """
    try:
        c = _np.asarray(coords, float)
    except (TypeError, ValueError) as e:
        return None, f"coordinates are not numeric ({e})"
    if c.ndim != 2 or len(c) < 2 or not _np.all(_np.isfinite(c)):
        return None, "coordinates are not an (N, dim) array of finite numbers"
    uv, why = _in_plane(c)
    if uv is None:
        return None, why
    span = float(_np.max(_np.ptp(uv, axis=0)))
    if span <= 0:
        return None, "every point is at the same location"
    crel = _coord_rel(digits)                       # dimensionless: a direction within it of an axis is that axis
    ident = _coord_tol(digits, span, c)             # the coordinate identity (a distance, the one definition)
    if legs:
        return _curve_on_legs(uv, legs, span, (digits, c))
    # NO DECLARATION: the points are one straight line when every point lies on the line through the two farthest
    # apart to the coordinate identity; a bent interface is read only along the legs the result declares (config.json
    # "interface_legs": [[axis, position, from, to], ...]); nothing is inferred
    i0 = int(_np.argmin(uv @ (uv[_np.argmax(_np.linalg.norm(uv - uv.mean(axis=0), axis=1))] - uv.mean(axis=0))))
    d0 = _np.linalg.norm(uv - uv[i0], axis=1)
    i1 = int(_np.argmax(d0))
    t = (uv[i1] - uv[i0]) / max(d0[i1], 1e-300)
    off = _np.abs((uv - uv[i0]) @ _np.array([-t[1], t[0]]))
    if float(off.max()) > ident:
        return None, ("the points do not lie on one straight line and the interface's legs are not declared "
                      "(config.json \"interface_legs\": [[axis, position, from, to], ...], one per straight leg)")
    ax = int(_np.argmin(_np.abs(t))) if min(abs(t[0]), abs(t[1])) <= crel else None
    if ax is not None:
        al = 1 - ax
        lo, hi = float(uv[:, al].min()), float(uv[:, al].max())
        return _curve_on_legs(uv, [("xy"[ax], float(_np.median(uv[:, ax])), lo, hi)], span, (digits, c))
    # an oblique straight line: one leg from the first point to the last
    order = _np.argsort((uv - uv[i0]) @ t, kind="stable")
    s_ = (uv - uv[i0]) @ t
    n_ = _np.array([-t[1], t[0]])
    leg = {"idx": order.tolist(), "t": t, "n": n_, "c": uv.mean(axis=0), "length": float(s_.max()),
           "straight": True}
    return {"uv": uv, "order": order, "s": s_, "length": float(s_.max()), "closed": False, "close": 0.0,
            "legs": [leg], "gaps": []}, None


def _curve_on_legs(uv, legs, span, ident=None):
    """interface_curve along DECLARED legs: each point is placed on the nearest
    leg, and its distance along the curve is the lengths of the legs before it
    plus its distance from that leg's start. Consecutive legs need not meet: the
    distance between them is no part of the interface."""
    try:
        ends = [_leg_endpoints(lg) for lg in legs]
    except (TypeError, ValueError) as e:
        return None, f"the declared legs are not (axis, position, from, to) ({e})"
    lens = _np.array([float(_np.linalg.norm(b - a)) for a, b in ends])
    if not len(lens) or _np.any(lens <= 0):
        return None, "a declared leg has no length"
    base = _np.concatenate([[0.0], _np.cumsum(lens)])
    _dg, _X = ident if ident is not None else (None, uv)      # (print digits, the points' coordinates)
    tol = _coord_tol(_dg, max(float(base[-1]), span), _X)
    dist = _np.empty((len(uv), len(ends)))
    tpar = _np.empty((len(uv), len(ends)))
    for j, (a, b) in enumerate(ends):
        t = _np.clip(((uv - a) @ (b - a)) / lens[j] ** 2, 0.0, 1.0)
        dist[:, j] = _np.linalg.norm(uv - (a + t[:, None] * (b - a)), axis=1)
        tpar[:, j] = t
    near = _np.argmin(dist, axis=1)
    dmin = dist[_np.arange(len(uv)), near]
    if _np.any(dmin > tol):
        i = int(_np.argmax(dmin))
        return None, (f"the point ({uv[i][0]:.4g}, {uv[i][1]:.4g}) lies {dmin[i]:.3g} from "
                      f"every declared leg")
    s = base[near] + tpar[_np.arange(len(uv)), near] * lens[near]
    order = _np.argsort(s, kind="stable")
    closed = float(_np.linalg.norm(ends[-1][1] - ends[0][0])) <= tol and len(ends) > 1
    recs = []
    for j, (a, b) in enumerate(ends):
        idx = [int(i) for i in order if dist[i, j] <= tol]
        t = (b - a) / lens[j]
        recs.append({"idx": idx, "t": t, "n": _np.array([-t[1], t[0]]), "c": 0.5 * (a + b),
                     "length": float(lens[j]), "straight": True})
    close = (float(base[-1] - s[order[-1]] + s[order[0]]) if closed else 0.0)
    return {"uv": uv, "order": order, "s": s, "length": float(base[-1]),
            "closed": bool(closed), "close": close, "legs": recs}, None


# ── WHICH ROWS OF TWO SIDES ARE THE SAME POINT ────────────────────────────────
# Two sides list their interface points each in its own order: one along the
# interface, another in its solver's dof order. Paired by row, or by a sort on one
# coordinate (which on a bent interface interleaves its two legs), different points
# were compared. Measured on coupled runs across a two-leg interface: a side that
# exported its imports to round-off was told its trace differed by 100 % and 73 %;
# the pointwise flux check said "the two sides do not export the same interface
# points" of two sides that exported the same points in another order, and stayed
# silent on a flux applied by row index that it reads as 143 % -> 128 % -> 118 %
# once the rows are paired by where they are; a conforming seam was called
# NON-MATCHING. Rows are paired here by position alone.
from tools.interface_stats import coord_rel as _coord_rel, coord_tol as _coord_tol
# THE COORDINATE IDENTITY OF EXPORTS: exports.json carries its numbers at full precision, the ROUND-TRIP DIGITS of a
# double, 1 + ceil(53 log10 2) = 17 (the significant digits that always read back as the same double; IEEE 754-2008,
# 5.12.2; sys.float_info.mant_dig = 53), so two codes' copies of one point agree to the floating-point zero, as a
# distance interface_stats.coord_tol(17, extent, points); derived, not chosen
_PAIR_DIGITS = 1 + math.ceil(sys.float_info.mant_dig * math.log10(2.0))


def _points(c):
    """An (N, d) array of finite coordinates, or None. A flat list is N points on a line."""
    if c is None:
        return None
    try:
        a = _np.asarray(c, float)
    except (TypeError, ValueError):
        return None
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2 or not len(a) or not _np.all(_np.isfinite(a)):
        return None
    return a


def _shared_columns(A, B):
    """(A, B) in the columns both have, when every column only one of them has is
    constant (a 2-D side written with a z column); None when such a column varies."""
    if A.shape[1] == B.shape[1]:
        return A, B
    w = A if A.shape[1] > B.shape[1] else B
    k = min(A.shape[1], B.shape[1])
    sc = float(_np.max(_np.ptp(w, axis=0))) or 1.0
    if k < 1 or float(_np.max(_np.ptp(w[:, k:], axis=0))) > _coord_tol(None, sc, w):
        return None
    return A[:, :k], B[:, :k]


def _nearest_rows(P, Q):
    """(distance, row of Q) of the nearest row of Q to each row of P."""
    try:
        from scipy.spatial import cKDTree
        d, j = cKDTree(Q).query(P)
        return _np.asarray(d, float), _np.asarray(j, int)
    except ImportError:
        d, j = _np.empty(len(P)), _np.empty(len(P), int)
        for a in range(0, len(P), 256):
            D = _np.linalg.norm(P[a:a + 256, None, :] - Q[None, :, :], axis=2)
            j[a:a + 256] = _np.argmin(D, axis=1)
            d[a:a + 256] = D[_np.arange(len(D)), j[a:a + 256]]
        return d, j


def _distinct_rows(P, tol):
    """The first row at each distinct location of P, in row order; rows within `tol`
    of each other are one location (a point a side lists twice is one point)."""
    n = len(P)
    root = list(range(n))

    def _find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    try:
        from scipy.spatial import cKDTree
        pairs = cKDTree(P).query_pairs(tol, output_type="ndarray") if n > 1 else []
    except ImportError:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if float(_np.linalg.norm(P[i] - P[j])) <= tol]
    for i, j in pairs:
        ri, rj = _find(int(i)), _find(int(j))
        if ri != rj:
            root[max(ri, rj)] = min(ri, rj)
    return sorted({_find(i) for i in range(n)})


def pair_interface_points(ca, cb, digits: int = _PAIR_DIGITS):
    """Which rows of two interface point lists are the SAME point, whatever order
    each side lists them in. A dict, or None when the coordinates cannot be read:

      "ia", "ib"      the paired rows (A's row ia[k] is B's row ib[k]), in A's order
      "reps_a/b"      the first row at each distinct location of each side
      "only_a/b"      the distinct rows that have no partner point
      "tol"           the distance within which two points are one

    A row of A and a row of B pair when each is the other's nearest point and they
    lie within the coordinate identity of `digits` (interface_stats.coord_tol): a
    neighbour never stands in for a missing partner, since it lies beyond the
    identity, and two points within it are one point at the stated precision. Row
    order, and a sort on any one coordinate, play no part."""
    A, B = _points(ca), _points(cb)
    if A is None or B is None:
        return None
    got = _shared_columns(A, B)
    if got is None:
        return None
    A, B = got
    ext = float(_np.max(_np.ptp(_np.vstack([A, B]), axis=0)))
    if ext <= 0:
        return None
    tol = _coord_tol(digits, ext, _np.vstack([A, B]))
    _z = _coord_tol(None, ext, _np.vstack([A, B]))
    ra, rb = _distinct_rows(A, _z), _distinct_rows(B, _z)
    Ar, Br = A[ra], B[rb]
    dab, jab = _nearest_rows(Ar, Br)
    _dba, jba = _nearest_rows(Br, Ar)
    ia, ib = [], []
    for i, (d, j) in enumerate(zip(dab, jab)):
        if d <= tol and int(jba[j]) == i:
            ia.append(ra[i])
            ib.append(rb[int(j)])
    pa, pb = set(ia), set(ib)
    return {"ia": ia, "ib": ib, "reps_a": ra, "reps_b": rb, "tol": tol,
            "only_a": [r for r in ra if r not in pa], "only_b": [r for r in rb if r not in pb]}


def interface_correspondence(ca, cb, digits: int = _PAIR_DIGITS) -> dict:
    """How two sides' interface points correspond, read by where they are.

    "kind" is
      "same"       every point either side lists, the other lists too;
      "common"     the points both list pair up, and each point only one side lists
                   lies beyond the other side's first or last point along the
                   interface (one side leaves out the interface's end points, as a
                   side whose end nodes keep the outer value does);
      "different"  a point one side lists inside the other's extent has no partner
                   point: two samplings of the interface;
      None         the coordinates could not be read ("why" says how).
    The pairs of pair_interface_points ride along ("ia", "ib", "only_a", "only_b")."""
    p = pair_interface_points(ca, cb, digits)
    if p is None:
        return {"kind": None, "why": "the coordinates of the two sides could not be read as "
                                     "points in the same coordinates"}
    out = dict(p)
    if not p["only_a"] and not p["only_b"]:
        out.update(kind="same", why=None)
        return out
    if len(p["ia"]) < 2:
        out.update(kind="different", why=None)
        return out
    A, B = _shared_columns(_points(ca), _points(cb))
    U = _np.vstack([A[p["reps_a"]], B[p["only_b"]]])
    if U.shape[1] == 1:
        cur, why = {"s": U[:, 0] - U[:, 0].min(), "length": float(_np.ptp(U[:, 0]))}, None
    elif U.shape[1] in (2, 3):
        cur, why = interface_curve(U)
    else:
        cur, why = None, "they are not a curve in a plane"
    if cur is None:
        out.update(kind="different",
                   why=f"the points one side alone lists could not be placed along the interface ({why})")
        return out
    s = cur["s"]
    na = len(p["reps_a"])
    s_of_a = dict(zip(p["reps_a"], s[:na]))
    s_a = s[:na]
    s_b = _np.concatenate([[s_of_a[i] for i in p["ia"]], s[na:]])
    eps = _coord_tol(None, float(cur["length"]), cur["uv"])        # the coordinate identity (the one definition)
    beyond_b = all(v < s_b.min() - eps or v > s_b.max() + eps for v in (s_of_a[r] for r in p["only_a"]))
    beyond_a = all(v < s_a.min() - eps or v > s_a.max() + eps for v in s[na:])
    out.update(kind="common" if (beyond_a and beyond_b) else "different", why=None)
    return out


from tools.interface_stats import REL_FLOOR as _ROUNDOFF   # the one relative zero floor


def check_interfaces_are_the_same_surface(export_a, export_b, label_a="A",
                                          label_b="B", legs=None) -> tuple[list[str], list[str]]:
    """Are the two participants even talking about the same piece of geometry?

    Non-matching discretisation is routine. Two interfaces that do not OVERLAP
    at all are not a discretisation difference — they are two different surfaces,
    and every number exchanged between them is meaningless. Nothing else here
    looks at where the interface is: a B whose interface sat five metres away
    from A's was coupled, converged and stamped trustworthy.

    This can only see what the participants declare. A participant that reports
    the right coordinates for the wrong surface is beyond any check at this level
    — that is what the monolithic comparison is for.
    """
    def _co(e):
        c = e.get("coordinates") if isinstance(e, dict) else getattr(e, "coordinates", None)
        return None if c is None else _np.atleast_2d(_np.asarray(c, float))

    ca, cb = _co(export_a), _co(export_b)
    # The limit belongs in the SERVED coverage, not only in this docstring: an
    # agent reads the verdict, never the source. Stating it on every run is the
    # point — it is unconditional, and a reader who is told the interfaces
    # overlap would otherwise take that for "the right surface was used".
    _WRONG_SURFACE_LIMIT = (
        "interface identity: openPASO compared the coordinates the two participants "
        "REPORTED and they describe the same region of space. It cannot check "
        "that those coordinates are the surface each participant actually "
        "applied its boundary condition on — a participant that reports the "
        "right coordinates for the wrong surface is not detectable at this "
        "level, by any check here. Only the `monolithic` comparison can catch "
        "it.")
    if ca is None or cb is None or ca.size == 0 or cb.size == 0:
        return [], ["interface geometry: coordinates were not exported, so "
                    "whether the two sides describe the same surface is unknown"]
    if ca.shape[1] != cb.shape[1]:
        # A COORDINATE ONE SIDE ADDS AND HOLDS CONSTANT CARRIES NO GEOMETRY: a 2-D
        # side written as (x, y, 0) and its partner written as (x, y) describe the
        # same interface, and the column count alone read "not the same surface".
        # The two are compared in the columns they share when every extra column
        # is constant; an extra column that varies is a different dimension.
        _w, _n = (ca, cb) if ca.shape[1] > cb.shape[1] else (cb, ca)
        _extra = _w[:, _n.shape[1]:]
        _sc = float(_np.max(_np.ptp(_w, axis=0))) or 1.0
        if _n.shape[1] < 1 or float(_np.max(_np.ptp(_extra, axis=0))) > _coord_tol(None, _sc, _w):
            return ([f"Interface geometry mismatch: {label_a} exports "
                     f"{ca.shape[1]}-D coordinates and {label_b} exports "
                     f"{cb.shape[1]}-D. These are not the same surface."], [])
        ca, cb = ca[:, :_n.shape[1]], cb[:, :_n.shape[1]]
    lo_a, hi_a = ca.min(axis=0), ca.max(axis=0)
    lo_b, hi_b = cb.min(axis=0), cb.max(axis=0)
    span = _np.maximum(hi_a - lo_a, hi_b - lo_b)
    # two boxes are disjoint when they are apart by more than the coordinate identity (interface_stats.coord_rel of a
    # full-precision export) of the interface's extent
    tol = _coord_tol(None, float(_np.max(span) or 1.0), _np.vstack([ca, cb]))
    gap = _np.maximum(lo_a - hi_b, lo_b - hi_a)      # >0 in a disjoint direction
    if _np.any(gap > tol):
        d = int(_np.argmax(gap - tol))
        return ([f"Interfaces do NOT overlap: along axis {d}, {label_a} spans "
                 f"[{lo_a[d]:.4g}, {hi_a[d]:.4g}] and {label_b} spans "
                 f"[{lo_b[d]:.4g}, {hi_b[d]:.4g}] — a gap of {gap[d]:.4g}. These "
                 "are two different surfaces, so every value exchanged between "
                 "them was mapped onto geometry it does not belong to."], [])
    # OVERLAPPING BOXES ARE NOT ONE INTERFACE. On a bent interface the box of one
    # leg lies inside the box of both, so a side that listed one leg of two passed
    # (measured on two recorded sides). Where the interface is a curve, each
    # side's points are measured against the other's curve, both ways.
    cov_f, cov_n = _curve_coverage(ca, cb, label_a, label_b, legs)
    if cov_f:
        return cov_f, []
    return [], cov_n + [_WRONG_SURFACE_LIMIT]


def _off_curve(cx, cur_y):
    """The largest distance of X's points from the lines of Y's legs (each leg's line through its centre)."""
    X = _np.asarray(cx, float)[:, :2] if cx.shape[1] >= 2 else cx
    best = _np.full(len(X), _np.inf)
    for g in cur_y["legs"]:
        if g.get("t") is None:
            continue
        n = _np.asarray(g["n"], float)
        best = _np.minimum(best, _np.abs((X - _np.asarray(g["c"], float)) @ n))
    return float(best.max()) if _np.isfinite(best).all() else None


def _curve_coverage(ca, cb, label_a, label_b, legs=None):
    """(findings, not_checked): each side's points against the other's curve.

    Runs where the interface is a curve in a plane of the coordinates (a 2-D
    side, or a 3-D one written with a constant coordinate); a surface keeps the
    box test above alone. Coordinates of a 2-D side that do not form one curve
    are said to be unchecked, never passed."""
    plain_2d = ca.shape[1] == 2
    if ca.shape[1] == 3:
        # one frame for both: leave out a coordinate only where BOTH hold it constant
        both = _np.vstack([ca, cb])
        sc = float(_np.max(_np.ptp(both, axis=0))) or 1.0
        flat = [j for j in range(3) if float(_np.ptp(both[:, j])) <= _coord_tol(_PAIR_DIGITS, sc, both)]
        if not flat:
            return [], []
        keep = [j for j in range(3) if j != flat[-1]]
        ca, cb = ca[:, keep], cb[:, keep]
    elif ca.shape[1] != 2:
        return [], []
    cur_a, why_a = interface_curve(ca, legs=legs)
    cur_b, why_b = interface_curve(cb, legs=legs)
    if cur_a is None or cur_b is None:
        if plain_2d:
            who, why = (label_a, why_a) if cur_a is None else (label_b, why_b)
            return [], [f"interface coverage: {who}'s interface points do not form "
                        f"one curve ({why}), so whether each side lists the whole "
                        f"interface was not checked"]
        return [], []
    out = []
    # ONE CURVE: each side's points lie on the lines of its partner's legs to the coordinate identity (exports carry
    # full precision); how far along them each side's points reach is not inferred (the catalogue reads a partner's
    # values within its own span and weights the whole interface)
    span = float(_np.max(_np.ptp(_np.vstack([ca, cb]), axis=0))) or 1.0
    for (lx, cx, kx), (ly, cy, ky) in (((label_a, ca, cur_a), (label_b, cb, cur_b)),
                                       ((label_b, cb, cur_b), (label_a, ca, cur_a))):
        dmax = _off_curve(cx, ky)
        if dmax is not None and dmax > _coord_tol(_PAIR_DIGITS, span, _np.vstack([ca, cb])):
            out.append(
                f"The two sides' interfaces are not one curve: {lx}'s interface points lie up to {dmax:.4g} off "
                f"the line(s) of {ly}'s interface. The two sides of one coupling list points of the same "
                f"interface, every leg of a bent one.")
    return out, []


# (The unit-ratio hint, _unit_ratio_hint with its table of suspicious factors and a 2 % match of its own, was called
# by nothing; removed 7 Nov 2026 with its number, math review second pass, D.)


def check_monolithic_consistency(coupled_qoi: float, monolithic_qoi: float, qoi: str = "QoI") -> list[str]:
    """The coupled and the monolithic answers to the same problem are two COMPUTED PEERS: their difference is
    measured relative to their pooled norm (tools/interface_stats.peer_relative) and judged by the convergence
    rule over the levels (it must fall at the formal order minus TAU_P; core.consistency.peer_comparison), never
    against a threshold of its own. On one level nothing is judged; only a value that is not finite is a finding,
    because nothing can then be compared."""
    if monolithic_qoi is None or coupled_qoi is None:
        return []
    if not (_np.isfinite(coupled_qoi) and _np.isfinite(monolithic_qoi)):
        return [f"{qoi}: coupled={coupled_qoi} vs monolithic re-solve="
                f"{monolithic_qoi} — a non-finite value, so the two could not be "
                "compared and the coupled result is not corroborated."]
    return []


# ── coupling-machinery checks (consume the driver's recorded evidence) ────────
# Each one answers a question a partitioned coupling can otherwise get wrong
# while reporting a clean convergence. They return (findings, not_checked):
# findings flip the verdict, not_checked is reported so that "this check could
# not look at anything" is never silently indistinguishable from "this check
# looked and was happy".

def check_coupling_directionality(graph: dict, max_iter: int = 0
                                  ) -> tuple[list[str], list[str]]:
    """Is the coupling wired the way the caller thinks it is?

    A partitioned coupling is a directed graph, and the two ways it goes wrong
    are silent: a participant that declares no partner at all, and an edge to a
    partner whose name is misspelled. Both make the iteration a one-way transfer
    that converges quickly and looks excellent — the residual really is zero,
    because nothing is feeding back.

    A deliberate one-way transfer is declared by asking for a single pass
    (max_iter=1). Iterating a one-way graph is the confusion this catches.
    """
    findings: list[str] = []
    not_checked: list[str] = []
    names = list(graph.get("participants") or [])
    edges = dict(graph.get("declared_edges") or {})
    if not names or not edges:
        return findings, ["coupling directionality: the participant graph was "
                          "not recorded, so one-way/two-way could not be checked"]
    unknown = {n: [s for s in srcs if s not in names] for n, srcs in edges.items()}
    unknown = {n: u for n, u in unknown.items() if u}
    if unknown:
        findings.append(
            f"Coupling graph names unknown participants: {unknown} — those edges "
            f"carry no data. Known participants: {names}.")
    isolated = [n for n in names if not edges.get(n)]
    if isolated and max_iter != 1:
        findings.append(
            f"ONE-WAY coupling: {isolated} import from nobody, so no information "
            "flows back to them and iterating to 'convergence' is meaningless — "
            "the residual falls to zero because nothing changes, not because the "
            "coupled problem was solved. If one-way IS intended, ask for a single "
            "pass (max_iter=1), which declares it; otherwise set imports_from on "
            "both sides.")
    elif isolated:
        not_checked.append(
            f"two-way convergence: {isolated} import from nobody and this was run "
            "as a declared single pass, so nothing was iterated and no coupled "
            "fixed point was established")
    return findings, not_checked


def unresponsive_clause(name: str, detail: dict | None, sensitivity: dict | None = None) -> str:
    """'' unless the driver saw `name`'s imports change only in some columns: then what
    the export's byte-identity does and does not say, in the columns' own names -- and,
    where the driver's probe nudged every number `name` imports, what that measured."""
    d = (detail or {}).get(name) or {}
    changed, same = list(d.get("changed") or []), list(d.get("unchanged") or [])
    if not changed and same:
        return (f"{name}'s imports changed only at round-off of their own scale "
                f"({', '.join(same)}): nothing it was given moved, so its byte-identical "
                f"export says nothing about whether it reads them")
    if not (changed and same):
        return ""
    recv = d.get("received")
    if recv is not None and any(c in recv for c in changed):
        return ""                         # what it receives moved and its export did not: the whole finding
    head = (f"{name}'s export stayed byte-identical while its imports changed only in "
            f"{', '.join(changed)}; {', '.join(same)} arrived the same at every one of those "
            f"iterations. ")
    if recv is not None:
        head += f"{name} receives {', '.join(recv)} (what it declares), which did not change. "
    # THE PROBE HAS ALREADY ASKED THE SIDE ITSELF. Measured: this clause sent a run to its
    # partner's export while the probe had measured that the side ignored every number it
    # was sent (its export moved 7.6e-13 under the nudge).
    rec = (sensitivity or {}).get(name) if isinstance(sensitivity, dict) else None
    S = rec.get("S") if isinstance(rec, dict) else None
    if isinstance(S, (int, float)) and S == S:
        # the sensitivity check's own rule (check_interface_sensitivity): a zero response is S at most the relative zero
        # floor over the probe's perturbation delta (signal / S; 1e-3, the probe's, when the signal is not given), or
        # a signal no larger than the repeat noise
        _noise = rec.get("noise") if isinstance(rec.get("noise"), (int, float)) else None
        _sig = rec.get("signal") if isinstance(rec.get("signal"), (int, float)) else None
        _delta = (_sig / S) if (_sig and S and S > 0) else 1e-3
        if S <= _ROUNDOFF / _delta or (_noise is not None and _sig is not None and _sig <= _noise):
            return head + (f"The driver's probe nudged every number {name} imports and its export "
                           f"moved by {S:.1e} of the nudge: {name} itself does not apply what it is "
                           f"sent, whatever its partner exports. Its own script is where to look")
        return head + (f"The driver's probe nudged every number {name} imports and its export "
                       f"responded ({S:.2g} of the nudge), so {name} reads its imports; the column that "
                       f"never changed comes from the partner, and the partner's export is where to look")
    if recv is not None:
        return head + (f"What {name} applied never changed, and the partner's export is where to look")
    return head + (f"A side applies one of them (a Neumann side its partner's "
                   f"normal_fluxes, a Dirichlet side its values): if {name} applies an unchanged one, "
                   f"what it applied never changed, and the partner's export is where to look")


def check_participant_responsiveness(responsiveness: dict,
                                     detail: dict | None = None,
                                     sensitivity: dict | None = None) -> tuple[list[str], list[str]]:
    """Did every participant's answer actually depend on what it was given?

    This is the check for the participant that exits 0 having done nothing: it
    re-emits its initial condition (or a cached first answer) every iteration, so
    the export-vector change is exactly zero at iteration 2 and the coupling
    reports converged with a residual of 0.0 and no other complaint. A real solve
    handed different boundary data does not return byte-identical output.

    WHAT IT DOES NOT CATCH, stated plainly: the test is byte-identity, so a
    participant whose output depends on its imports only negligibly — a stale
    field with a token dependence added, or a solver whose interface condition is
    applied with a near-zero coefficient — reads as responsive. Byte-identity is
    what the ACCIDENTAL failures look like (a script that never opens
    imports.json, a cached result re-served); a deliberately disguised one needs
    the monolithic comparison, not this.
    """
    findings: list[str] = []
    not_checked: list[str] = []
    if not responsiveness:
        return findings, ["participant responsiveness: the driver recorded no "
                          "per-iteration trace, so a do-nothing participant "
                          "could not be ruled out"]
    dead = [n for n, s in responsiveness.items() if s == "unresponsive"]
    frozen = [n for n, s in responsiveness.items() if s == "imports never changed"]
    once = [n for n, s in responsiveness.items() if s == "imports arrived once"]
    partial = [n for n in dead if unresponsive_clause(n, detail, sensitivity)]
    whole = [n for n in dead if n not in partial]
    if partial:
        findings.append(
            "; ".join(unresponsive_clause(n, detail, sensitivity) for n in partial)
            + ". Any convergence reported here is the coupling standing still, not a "
            "solution.")
    if whole:
        findings.append(
            f"Participant(s) {whole} produced byte-identical output while the data "
            "handed to them CHANGED — their answer does not depend on their "
            "imports. Ways measured to get here: the script never reads "
            "imports.json; it re-serves a cached or initial result; or it reads "
            "them and its solve never uses them (an interface held at one fixed "
            "value, imported values written where the solve does not look). Any "
            "convergence reported here is the coupling standing still, not a "
            "solution.")
    if frozen:
        not_checked.append(
            f"participant responsiveness for {frozen}: the data handed to them "
            "never changed during the run, so whether they read it could not be "
            "established")
    if once:
        not_checked.append(
            f"participant responsiveness for {once}: their export did not change when "
            "their imports first arrived, and their imports did not change after that; "
            "their first export was made before any import, from their own initial "
            "guess, so one exchange cannot tell whether they read their imports or "
            "received what they had guessed")
    return findings, not_checked


def check_interface_meshes(export_a, export_b, label_a="A", label_b="B",
                           digits: int | None = None) -> tuple[list[str], list[str]]:
    """Compare the two sides' interface discretisations.

    Non-matching interface meshes are legitimate and routine, so this is NOT an
    error — but it changes what the other numbers mean. Every exchange then goes
    through an interpolation that is lossy and does not conserve the integrated
    quantity unless the mapping was built to, and a converged residual is
    completely silent about that. Nothing here can inspect the caller's mapping,
    so the honest report is: say the interfaces do not match, and say that
    conservation across them is established by the flux balance or not at all.
    That belongs in the coverage list, not in the findings — reporting the
    geometry as a failure would be as wrong as reporting nothing.
    """
    findings: list[str] = []
    not_checked: list[str] = []

    def _co(e):
        c = e.get("coordinates") if isinstance(e, dict) else getattr(e, "coordinates", None)
        return None if c is None else _np.atleast_2d(_np.asarray(c, float))

    ca, cb = _co(export_a), _co(export_b)
    if ca is None or cb is None or ca.size == 0 or cb.size == 0:
        return findings, ["interface mesh conformity: one or both participants "
                          "exported no interface coordinates, so matching / "
                          "non-matching discretisation could not be checked"]
    na, nb = len(ca), len(cb)
    if na == nb and ca.shape == cb.shape:
        span = float(_np.max(_np.ptp(_np.vstack([ca, cb]), axis=0))) or 1.0     # the extent of the interface
        if float(_np.max(_np.abs(ca - cb))) <= _coord_tol(_PAIR_DIGITS if digits is None else digits, span,
                                                          _np.vstack([ca, cb])):
            return findings, not_checked          # matching, node-for-node
    # MATCHING IS A MATTER OF WHERE THE POINTS ARE, NOT OF THEIR ORDER OR COUNT. The
    # same nodes listed in another order, or one side leaving out the interface's two
    # end points that its partner lists, is a conforming seam (measured: both were
    # called NON-MATCHING, and one run's hand-in listed the row order as a key issue).
    _raw = [e.get("coordinates") if isinstance(e, dict) else getattr(e, "coordinates", None)
            for e in (export_a, export_b)]
    if interface_correspondence(*_raw).get("kind") in ("same", "common"):
        return findings, not_checked
    note = (f"conservation across a NON-MATCHING interface ({label_a} exports {na} "
            f"point(s), {label_b} exports {nb}): every exchange passes through an "
            "interpolation, which is lossy and does not conserve the integrated "
            "quantity unless the mapping was built to — a nearest-neighbour or "
            "plain linear map is not. ")
    note += ("Whether the two sides' fluxes cancel is judged over the levels by "
             "couple_levels' interface check on each side's own field; the "
             "residual is silent about it.")
    return findings, [note]


def check_returncodes(returncodes: dict) -> tuple[list[str], list[str]]:
    """Every participant's LAST run must have exited 0.

    A solver that diverges commonly writes its last iterate and then aborts; the
    file handshake sees a perfectly well-formed exports.json and couples on it.
    """
    findings: list[str] = []
    if not returncodes:
        return findings, ["participant exit codes: none were recorded"]
    bad = {n: rc for n, rc in returncodes.items() if rc != 0}
    if bad:
        findings.append(
            f"Participant(s) exited non-zero: {bad} — the exchanged data on that "
            "iteration is the output of a FAILED solve, whatever the residual says.")
    return findings, []



def is_stub_output(content: str) -> str | None:
    """Detect a placeholder/stub generator output that advertises physics but does
    NOT produce a runnable, solving deck. Returns a reason string if stub, else None.

    Catches the silent-wrong catalog landmines the audits found across backends:
    deal.II print-and-exit placeholders, Kratos availability-probe stubs, 4C one-line
    comment templates, and `<...>`-placeholder decks. Turning these into a LOUD refusal
    (rather than fake output that passes validation) is the paper's own principle applied
    to openPASO itself.
    """
    if content is None:
        return "empty generator output"
    c = content.strip()
    if not c:
        return "empty generator output"
    low = c.lower()
    # one-line / comment-only templates (4C stubs like "# Membrane template — use ...")
    non_comment = [ln for ln in c.splitlines()
                   if ln.strip() and not ln.strip().startswith("#")]
    if not non_comment:
        return "template is comment-only — not a runnable deck (stub)"
    # explicit placeholder markers
    markers = [
        "see deal.ii tutorial for full implementation",  # dealii print-and-exit
        "placeholder: implement",                        # dealii NS / others
        "# placeholder", "// placeholder", "placeholder template",
        "not pip-installable", "not installed",          # kratos probe stubs
        '"note": "not installed"', "format template",     # kratos rom/iga/topology
        "use this as a starting point — not a self-contained",  # reduced_lung
    ]
    for m in markers:
        if m in low:
            return f"placeholder marker present ('{m}') — generator is a stub, not a real solve"
    # unfilled angle-bracket scalar placeholders (4C <...> YAML templates that abort).
    # Skip for XML (FEBio tags like <time_steps>) and C++ (deal.II templates <double>).
    # THE COUNT 3 IS A SETTING (stated, not derived; main's F7, 7 Nov 2026): it decides only the "STUB" mark beside a
    # template in prepare_simulation's reply (consolidated._stub_template_tag), a display; no run is refused and no
    # verdict is decided by it.
    import re
    is_xml = c.startswith("<") or "<?xml" in low or "</" in c
    is_cpp = "#include" in low or "int main" in low
    if not is_xml and not is_cpp and len(re.findall(r"<[a-z]+_[a-z_]+>", low)) >= 3:
        return "contains unfilled <...> placeholders — deck would not run (stub)"
    return None


def _block_sizes(name, exports):
    """{block: its largest |number|} of `name`'s OWN export, each block named as the driver's probe names it
    (core.coupling_driver._field_pairs: "values" and "normal_fluxes", or "<array>[<field>]" per declared physical
    field); {} without the export."""
    e = exports.get(name) if isinstance(exports, dict) else None
    if e is None:
        return {}
    try:
        from core.coupling_driver import _field_pairs, _stack
        from core.field_transfer import InterfaceData
        d = e if isinstance(e, dict) else e.to_dict()
        ifd = InterfaceData(coordinates=_np.atleast_2d(_np.asarray(d["coordinates"], float)),
                            values=_np.asarray(d["values"], float), field_name=str(d.get("field_name") or ""),
                            normal_fluxes=(None if d.get("normal_fluxes") is None
                                           else _np.asarray(d["normal_fluxes"], float)),
                            components=d.get("components"), flux_components=d.get("flux_components"))
        raw = _stack(ifd)
        pairs = _field_pairs(ifd, raw, raw, int(_np.asarray(ifd.values).size))
        return {k: (float(_np.max(_np.abs(a))) if a.size else 0.0) for k, (a, _b) in pairs.items()}
    except Exception:                                    # noqa: BLE001
        return {}


def _imported_size(name, exports, graph):
    """The largest |number| `name`'s partners export to it (values and fluxes); None without the data."""
    if not isinstance(exports, dict) or not isinstance(graph, dict):
        return None
    partners = [p for p in ((graph.get("declared_edges") or {}).get(name) or []) if p in exports]
    nums = []
    for p in partners:
        e = exports[p] if isinstance(exports[p], dict) else {}
        for key in ("values", "normal_fluxes"):
            stack = [e.get(key)]
            while stack:
                v = stack.pop()
                if isinstance(v, (list, tuple)):
                    stack.extend(v)
                elif isinstance(v, (int, float)) and v == v:
                    nums.append(abs(float(v)))
    return max(nums) if nums else None


def check_interface_sensitivity(sensitivity: dict, floor: float | None = None,
                                noise_margin: float = 1.0,
                                noise_floor: float | None = None,
                                exports: dict | None = None,
                                graph: dict | None = None
                                ) -> tuple[list[str], list[str]]:
    """Did each participant's answer measurably depend on what it was handed?

    Consumes core.coupling_driver.probe_interface_sensitivity, which re-runs each
    participant twice after the coupling settles: once on exactly the imports it
    last had (NOISE — a solver that is a function of its boundary data returns
    the same answer) and once on those imports nudged by a known relative amount
    (SIGNAL). Two things are then decidable that watching the iteration cannot
    decide:

      * SIGNAL indistinguishable from NOISE: the participant's answer moves as
        much when nothing changed as when its boundary data did. It carries
        hidden state, or it is stochastic. Either way a fixed-point iteration
        over it has not converged to a coupled solution — and a participant that
        never opens imports.json while advancing a counter looks perfectly
        responsive during the iteration, which is how one was stamped
        trustworthy.

      * S = SIGNAL / perturbation at the relative zero floor (`floor`, default
        tools/interface_stats.REL_FLOOR): the export does not respond to the
        import in floating point.

    SIGNAL is indistinguishable from NOISE when it is at most NOISE (`noise_margin`
    1: the response does not exceed the run-to-run drift); no number of its own.

    `exports` (participant -> its export) and `graph` (the driver's, with
    "declared_edges") let the NOT COUPLED branch see a round-off import; without
    them the probe's numbers are all there is.
    """
    _given_floor = floor
    from tools.interface_stats import REL_FLOOR as _RF
    findings: list[str] = []
    not_checked: list[str] = []
    if not sensitivity:
        return findings, [
            "interface sensitivity: NOT probed. Nothing established that the "
            "participants' answers depend on the data they were handed — a "
            "solver that never opens imports.json converges and passes every "
            "other check in this list."]
    for name, rec in sorted(sensitivity.items()):
        rec = rec if isinstance(rec, dict) else {}
        noise, signal, S = rec.get("noise"), rec.get("signal"), rec.get("S")
        # THE ZERO RESPONSE: the relative change of the export (signal) at the relative zero floor, i.e. S = signal /
        # delta at most REL_FLOOR / delta, delta the probe's relative perturbation (S / signal = 1 / delta)
        floor = _given_floor if _given_floor is not None else (
            _RF * (S / signal) if (S and signal and S == S and signal > 0) else _RF / 1e-3)
        why = rec.get("detail") or "the probe could not be carried out"
        if S is None:
            not_checked.append(
                f"interface sensitivity for {name}: NOT measured ({why}), so "
                "whether its answer depends on its partner is unknown")
            continue
        if noise is not None and noise > 0 and signal is not None \
                and signal <= noise * noise_margin:
            # THIS BRANCH CANNOT TELL ITS TWO CAUSES APART, and its own message
            # says so: "hidden state between calls, OR it is stochastic". When
            # the caller has DECLARED the coupling stochastic and the driver has
            # MEASURED a non-zero residual floor, the second cause is not a
            # suspicion — it is the established fact the run was judged against,
            # and a Monte-Carlo participant re-run on identical imports moves by
            # construction. Reported as coverage there, because it is exactly a
            # question this instrument could not answer; still a FINDING with no
            # floor in play, where "it is stochastic" would be an unevidenced
            # excuse. Measured before this split: a correct noisy pair converged
            # at a floor of 8.3e-03 with the probe reporting noise 2.29e-02
            # against signal 9.63e-03, and the finding stamped it NOT VERIFIED.
            # ...but ONLY when there is a response to be ambiguous about. A
            # participant whose export does not move AT ALL when its imports are
            # perturbed is not coupled to anything, and no amount of sampling
            # noise makes that acceptable — measured: with signal exactly 0 the
            # first guard alone routed it to coverage and the zero-response
            # finding below was never reached. So fall through to it.
            if noise_floor and S == S and S >= floor:
                not_checked.append(
                    f"interface sensitivity for {name}: NOT SEPARABLE. Re-running "
                    f"it on the SAME data moved its answer by {noise:.2e} "
                    f"relative and perturbing the data moved it by {signal:.2e}, "
                    f"which this probe cannot tell apart. With a measured "
                    f"residual noise floor of {noise_floor:.2e} that is what a "
                    f"sampled estimator looks like and is expected — but it is "
                    f"ALSO what a participant carrying hidden state looks like, "
                    f"and nothing here separates them. Compare the ANSWER "
                    f"against a reference (`monolithic`, or an independent "
                    f"solve) if you need that distinction. Note the response is "
                    f"still non-zero, so the participant is not ignoring its "
                    f"imports outright — that half is checked below.")
                continue
            findings.append(
                f"Participant {name} is NOT A FUNCTION of its imports: re-running "
                f"it on the SAME data moved its answer by {noise:.2e} relative, "
                f"and perturbing the data moved it by {signal:.2e} — the response "
                "cannot be told apart from its own run-to-run drift. It carries "
                "hidden state between calls, or it is stochastic. A partitioned "
                "fixed-point iteration over such a participant has not converged "
                "to a coupled solution, whatever the residual history shows. If "
                "a participant really is a sampled estimator, say so with "
                "`noise_replicates` — the driver then MEASURES its floor and "
                "this becomes a coverage note instead of a finding.")
            continue
        if not (S == S) or S < floor:
            # A ROUND-OFF IMPORT IS NUDGED ON A REAL SCALE. Nudged by a fraction of itself, a
            # flux at round-off never really moved, and a side that applied it could not
            # answer (measured: a Neumann side that did integrate its 1e-17 import was called
            # NOT COUPLED). Since 29 Sep 2026 the driver's probe nudges such a flux by delta
            # times the size of the interface trace (core.coupling_driver.
            # probe_interface_sensitivity), so a side that applies its flux answers the nudge,
            # and one that does not answer it is not coupled, whatever its flux's size.
            findings.append(
                f"Participant {name} is NOT COUPLED to its partner: perturbing "
                f"every number handed to it moved its answer by a relative "
                f"{S:.2e} of the perturbation. Its output does not depend on its "
                "imports to any precision double arithmetic can express, so the "
                "iteration converged to whatever it produces on its own — not to "
                "a coupled solution.")
            continue
        # A participant can respond in one block and be frozen in another: hold
        # the physics at a stale constant while echoing an imported quantity
        # back. The total then responds fully and the frozen half is invisible.
        blocks = rec.get("blocks") or {}
        dead = sorted(k for k, v in blocks.items()
                      if v is not None and v == v and v < floor)
        if not (dead and len(dead) < len(blocks)):
            continue
        # EVERY NUMBER HANDED TO IT IS ROUND-OFF AGAINST THE BLOCK'S OWN SIZE: at most REL_FLOOR times the block's
        # largest number (tools/interface_stats.REL_FLOOR, the floating-point zero), so the probe's nudge of them,
        # delta times each, is zero in floating point against that block, and its silence decides nothing. Relative,
        # as every zero is: until 7 Nov 2026 the bar was an absolute 1e-14 on the imports, which excused the case it
        # was measured on (FEBio's small-residual exit returned the same traction bit for bit on 1e-17 imports, its
        # fields and both channels about 1e-17, and doubled it when a 1e-3 import doubled); an exchange at that scale
        # is now judged at its own scale, where that block did not respond.
        _tiny = _imported_size(name, exports, graph)
        _own = _block_sizes(name, exports)
        # (imports exactly zero are nudged by delta on a scale of 1, not by round-off: they are not excused)
        quiet = [k for k in dead if _tiny and _own.get(k) is not None and _tiny <= _RF * _own[k]]
        loud = [k for k in dead if k not in quiet]
        if quiet:
            not_checked.append(
                f"interface sensitivity of {name}'s blocks {quiet}: NOT measured. Every number it imports is at "
                f"round-off against the block's own size (at most {_tiny:.1e}, not above REL_FLOOR = {_RF:g} times "
                f"the block's largest number, {min(_own[k] for k in quiet):.1e}), so the probe's nudge was round-off "
                f"too.")
        if loud:
            findings.append(
                f"Participant {name} exports block(s) {loud} that do NOT respond "
                "to its imports at all, while the rest of its export does. That "
                "part of its answer is a constant or a stale field carried "
                "through the iteration — the coupling converged around it "
                "without ever solving it.")
    # The frontier of this check, in the SERVED coverage rather than only in the
    # docstring above. Measured, not assumed: a participant whose export is
    # WRONG_CONSTANT + eps*import passes every check here for eps down to the
    # floor, because S is then eps and eps > floor. At eps=1e-6 and at eps=1e-8 a
    # participant frozen at a 50%-wrong value came back with no finding at all;
    # only at eps=1e-10 did the per-block test fire. A response that is real but
    # tiny is what stiff physics looks like, so no local measurement can separate
    # the two — the un-split `monolithic` comparison is the only thing that can.
    if any(isinstance(r, dict) and r.get("S") is not None
           for r in sensitivity.values()):
        not_checked.append(
            f"interface sensitivity FRONTIER: a measured response above the "
            f"floor ({floor:.0e}) establishes only that the export moves when "
            "the imports move — NOT that it moves by the right amount. A "
            "participant frozen at a badly wrong value that adds a token "
            "multiple of its import responds just enough to pass, and a genuinely "
            "stiff participant responds just as little, so the two are not "
            "separable by any measurement made here. Pass `monolithic` if you "
            "need that distinction.")
    return findings, not_checked
