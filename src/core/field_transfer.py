"""
Field transfer between FEM solvers via VTU/numpy/interpolation.

Foundation for cross-solver coupling: reads VTU output from any backend,
extracts field data at interface nodes, interpolates between non-matching
meshes, and formats data for the target solver.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import sys

import numpy as np

logger = logging.getLogger("openpaso.field_transfer")


@dataclass
class InterfaceData:
    """Field values at an interface between subdomains."""
    coordinates: np.ndarray   # (N, dim) — interface node positions
    values: np.ndarray        # (N,) or (N, n_comp) — field values
    field_name: str
    normal_fluxes: Optional[np.ndarray] = None  # (N,) or (N, n_comp) — outward flux/traction per point; both shapes round-trip (measured)
    components: Optional[list] = None       # the declared name of each column of values (T, ux, uy), optional
    flux_components: Optional[list] = None  # the declared name of each column of normal_fluxes (q, tx, ty), optional
    degree: Optional[int] = None            # the Lagrange degree of the exported data on their cells (required by
                                            # the coupling driver; participant_lib.apply_trace reads it)
    cells: Optional[list] = None            # the cells of the exported points: node index lists into coordinates, in
                                            # VTK order (required by the coupling driver: the stop test's weights)
    cell_dim: Optional[int] = None          # the cells' dimension (d - 1 on an interface, d for a body field)

    def to_dict(self) -> dict:
        d = {
            "field_name": self.field_name,
            "n_points": len(self.coordinates),
            "coordinates": self.coordinates.tolist(),
            "values": self.values.tolist(),
        }
        if self.normal_fluxes is not None:
            d["normal_fluxes"] = self.normal_fluxes.tolist()
        if self.components:
            d["components"] = list(self.components)
        if self.flux_components:
            d["flux_components"] = list(self.flux_components)
        if self.degree is not None:
            d["degree"] = int(self.degree)
        if self.cells is not None:
            d["cells"] = [list(map(int, c)) for c in self.cells]
        if self.cell_dim is not None:
            d["cell_dim"] = int(self.cell_dim)
        return d

    def to_json(self, path: Path):
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "InterfaceData":
        d = json.loads(path.read_text())
        coords = np.array(d["coordinates"])
        values = np.array(d["values"])
        fluxes = np.array(d["normal_fluxes"]) if "normal_fluxes" in d else None
        return cls(
            coordinates=coords,
            values=values,
            field_name=d["field_name"],
            normal_fluxes=fluxes,
            components=d.get("components"),
            flux_components=d.get("flux_components"),
            degree=d.get("degree"),
            cells=d.get("cells"),
            cell_dim=d.get("cell_dim"),
        )


# A VTU's cells by (VTK cell type, node count), as the meshio block names core.declared_cells reads (VTK node order):
# the linear and quadratic cells, and the VTK Lagrange cells of degree 1 and 2, whose nodes VTK lists in the same
# order (their parametric coordinates in VTK 9.6, which reads a file of an older Lagrange order into this one)
_VTK_CELLS = {(5, 3): "triangle", (22, 6): "triangle6", (69, 3): "triangle", (69, 6): "triangle6",
              (9, 4): "quad", (28, 9): "quad9", (70, 4): "quad", (70, 9): "quad9",
              (10, 4): "tetra", (24, 10): "tetra10", (71, 4): "tetra", (71, 10): "tetra10",
              (12, 8): "hexahedron", (29, 27): "hexahedron27", (72, 8): "hexahedron", (72, 27): "hexahedron27"}


def extract_interface_from_vtu(
    vtu_path: Path,
    field_name: str,
    interface_coord: float,
    interface_axis: int = 0,
    tol: float | None = None,
) -> InterfaceData:
    """Extract field values at an interface plane from a VTU file.

    VOLUME MODE (`interface_axis = -1`). A surface coupling exchanges a field on
    a plane, and slicing one out is what this function was written for. A FIELD
    coupling does not: in thermo-structural interaction both participants own
    the WHOLE body and exchange volume fields — temperature one way, volumetric
    strain the other — so there is no plane to slice and the plane-slicing
    signature cannot express the exchange at all. With `interface_axis = -1`
    every point in the file is taken and `interface_coord` is ignored. The
    returned object is the same InterfaceData the `couple` driver moves; nothing
    downstream needs to know which mode produced it.

    Args:
        vtu_path: Path to VTU result file.
        field_name: Name of the field to extract (e.g. "temperature").
        interface_coord: Coordinate value defining the interface plane.
            Ignored when interface_axis is -1.
        interface_axis: Axis perpendicular to interface (0=x, 1=y, 2=z), or -1
            for the WHOLE VOLUME (field coupling; see above).
        tol: the distance within which a node lies on the plane; None (the default): the coordinate identity of
            the file's points (interface_stats.coord_tol) at the significant digits the type the file stores its
            points in carries (a float32 VTU 7, a float64 one 16, where the floating-point zero is the floor),
            never a fixed distance.

    Returns:
        InterfaceData with coordinates, values, and optionally fluxes.
    """
    from core.post_processing import read_mesh

    mesh = read_mesh(vtu_path)
    points = np.asarray(mesh.points)

    if interface_axis == -1:
        mask = np.ones(len(points), dtype=bool)
    else:
        # Find nodes at the interface: at the coordinate identity of the file's points
        if tol is None:
            from tools.interface_stats import coord_tol
            # the significant decimal digits the stored type carries: 1 + floor(-log10(machine epsilon))
            _dg = (1 + int(-np.log10(float(np.finfo(points.dtype).eps)))
                   if np.issubdtype(points.dtype, np.floating) else None)
            tol = coord_tol(_dg, float(np.ptp(points, axis=0).max()) or 1.0, points)
        mask = np.abs(points[:, interface_axis] - interface_coord) <= tol
    if not np.any(mask):
        raise ValueError(
            f"No nodes found at {['x','y','z'][interface_axis]}={interface_coord} "
            f"(tol={tol}). Range: [{points[:, interface_axis].min():.6f}, "
            f"{points[:, interface_axis].max():.6f}]"
        )

    interface_points = points[mask]
    indices = np.where(mask)[0]

    # Extract field values
    if field_name in mesh.point_data:
        arr = np.asarray(mesh.point_data[field_name])
        interface_values = arr[indices]
    else:
        available = list(mesh.point_data.keys()) + list(mesh.cell_data.keys())
        raise ValueError(f"Field '{field_name}' not found. Available: {available}")

    # Sort for a consistent, reproducible ordering. The driver relaxes export
    # vectors ENTRY BY ENTRY, so the order a participant exports in must be the
    # same on every iteration or relaxation is meaningless.
    if interface_axis == -1:
        # lexicographic over all coordinates — there is no tangential direction
        order = np.lexsort(tuple(interface_points[:, i]
                                 for i in reversed(range(points.shape[1]))))
        logger.info(f"Extracted {len(indices)} volume nodes (field coupling)")
    else:
        tangential_axes = [i for i in range(points.shape[1]) if i != interface_axis]
        sort_key = interface_points[:, tangential_axes[0]]
        order = np.argsort(sort_key)
        logger.info(
            f"Extracted {len(indices)} interface nodes at "
            f"{['x','y','z'][interface_axis]}={interface_coord}"
        )

    # THE CELLS OF THE EXTRACTED POINTS, read from the file's own cells (core.declared_cells: VTK order): the faces
    # of its volume cells that lie on the interface (all its volume cells in volume mode), their nodes renumbered to
    # the extracted points; the cells' dimension the interface's (d - 1) or the body's (d)
    cells_out = degree = cell_dim = None
    try:
        from core.declared_cells import facets, from_meshio
        dim = points.shape[1] if float(np.ptp(points[:, -1])) > 0 or points.shape[1] == 2 else 2
        # the file's own cells, read from the grid loaded above (its point order): each cell named by its VTK type
        # and node count (_VTK_CELLS), grouped as meshio-named blocks
        types, offs = np.asarray(mesh.celltypes), np.asarray(mesh.offset)
        conn = np.asarray(mesh.cell_connectivity)
        grouped: dict = {}
        for t, a, b in zip(types, offs[:-1], offs[1:]):
            name = _VTK_CELLS.get((int(t), int(b - a)))
            if name:
                grouped.setdefault(name, []).append(conn[a:b])
        blocks = [(k, np.asarray(v, int)) for k, v in grouped.items()]
        cl, deg = from_meshio(blocks, dim)
        pos = -np.ones(len(points), int)
        pos[indices[order]] = np.arange(len(order))
        if interface_axis == -1:
            cells_out, degree, cell_dim = [[int(pos[i]) for i in c] for c in cl], deg, dim
        else:
            on = np.zeros(len(points), bool)
            on[indices] = True
            F = facets(points[:, :dim], cl, deg, on)
            if not F:
                raise ValueError("no face of its cells lies on the interface plane")
            cells_out, degree, cell_dim = [[int(pos[i]) for i in c] for c in F], deg, dim - 1
    except Exception as exc:                                 # noqa: BLE001 -- said, the cells stay undeclared
        logger.info(f"no interface cells read from {Path(vtu_path).name}: {exc}")

    return InterfaceData(
        coordinates=interface_points[order],
        values=interface_values[order],
        field_name=field_name,
        cells=cells_out, degree=degree, cell_dim=cell_dim,
    )


def _on_embedded_cells(S, cells, degree, m, U, T):
    """Values (p, c) of the nodal field U (n, c) on declared cells of dimension m (node index lists into S (n, d) in
    VTK order, m < d: the line cells of a 2-D interface, the face cells of a 3-D one) at the points T (p, d), each by
    the shape functions of a cell that holds it, located in that cell's OWN geometry: the reference point r of the
    cell's isoparametric map x(r) nearest to the point (Newton steps in the cell's tangent space, J^T J dr = J^T (p -
    x(r)), exact in one step on a straight or flat cell, until the correction is at the coordinate identity or stops
    falling), the point on the cell when |x(r) - p| is at the coordinate identity and r inside the reference cell.
    Nothing is read from the other cells or fitted to the points; NaN where no cell holds a point."""
    import tools.interface_stats as IS
    from core.declared_cells import _inside
    S, T = np.asarray(S, float), np.asarray(T, float)
    U = np.asarray(U, float).reshape(len(S), -1)
    ident = IS.coord_tol(None, float(np.ptp(S, axis=0).max()) or 1.0, S)        # the coordinate identity
    V = np.full((len(T), U.shape[1]), np.nan)
    groups: dict = {}
    for c in cells:
        groups.setdefault(IS.cell_type(m, len(c), degree), []).append([int(i) for i in c])
    for key, conn in groups.items():
        conn = np.asarray(conn, int)
        Xc = S[conn]                                                     # (c, n, d)
        lo, hi = Xc.min(axis=1) - ident, Xc.max(axis=1) + ident
        r0 = np.mean(np.asarray(IS.REFERENCE_NODES[key], float), axis=0)
        for pi in np.flatnonzero(np.isnan(V[:, 0])):
            for ci in np.flatnonzero(np.all((T[pi] >= lo) & (T[pi] <= hi), axis=1)):
                X = Xc[ci]
                tol = ident / max(float(np.ptp(X, axis=0).max()), IS.REL_FLOOR)   # until J is known
                r, last = r0.copy(), None
                # at most p + 1 steps (p the bits of a double's significand): Newton converges quadratically to a
                # regular preimage and at rate 1/2 to a double one, so a step that at least halves reaches the
                # identity within p + 1 steps (core.declared_cells._invert_maps); a step that is not a number, or
                # that does not fall, ends it (the point is then judged by its residual below, as any other)
                for _step in range(sys.float_info.mant_dig + 1):
                    phi, dphi = IS.shape(key, r[None, :])
                    J = X.T @ dphi[0]                                    # (d, m), the cell's tangent vectors
                    try:
                        G = np.linalg.solve(J.T @ J, J.T)                # (m, d): the map's inverse on the cell
                        dr = G @ (T[pi] - phi[0] @ X)
                    except np.linalg.LinAlgError:
                        break
                    if not np.all(np.isfinite(dr)):
                        break
                    tol = ident * float(np.max(np.sum(np.abs(G), axis=1)))   # the identity in reference units
                    r = r + dr
                    size = float(np.max(np.abs(dr)))
                    if size <= tol or (last is not None and size >= last):
                        break
                    last = size
                phi, _dphi = IS.shape(key, r[None, :])
                if np.linalg.norm(phi[0] @ X - T[pi]) <= ident and _inside(key, r[None, :], np.asarray([tol]))[0]:
                    V[pi] = phi[0] @ U[conn[ci]]
                    break
    return V


def interpolate_to_points(
    source: InterfaceData,
    target_coords: np.ndarray,
    method: str = "own",
    degree: int = 1,
) -> np.ndarray:
    """The source's interface data at the target coordinates, read by the source's OWN declared cells (its "cells",
    "degree" and "cell_dim"): each target point by the shape functions of a source cell that holds it, located in that
    cell's own geometry (core.declared_cells.Elements for cells of the points' dimension, _on_embedded_cells for the
    cells of an interface; no plane or line is fitted to the points). Targets at the source's own points (the coordinate identity)
    take its values. Vector fields component by component: the returned shape matches `source.values` in its trailing
    dimension. ValueError when the source declares no cells or a target lies in none of them (nothing is
    interpolated linearly, extrapolated or read from the nearest point). `method` and `degree` are not used (kept for
    callers).

    Returns:
        Values at target coordinates: (M,) for a scalar source, (M, n_comp) for a vector one.
    """
    from tools.interface_stats import coord_tol
    src_coords = np.atleast_2d(np.asarray(source.coordinates, float))
    raw = np.asarray(source.values, float)
    vector = raw.ndim >= 2 and raw.shape[-1] > 1
    src_values = raw.reshape(len(src_coords), -1) if raw.size else raw.reshape(0, 1)
    target_coords = np.atleast_2d(np.asarray(target_coords, float))

    def _shape(a):
        return a if vector else a.ravel()

    if len(src_coords) == 0:
        raise ValueError("the source carries no points")
    shared = min(src_coords.shape[1], target_coords.shape[1])
    S, T = src_coords[:, :shared], target_coords[:, :shared]
    ext = float(np.ptp(np.vstack([S, T]), axis=0).max()) or 1.0
    ident = coord_tol(None, ext, np.vstack([S, T]))
    from scipy.spatial import cKDTree
    dist, j = cKDTree(S).query(T, p=np.inf)                 # the coordinate identity, not a nearest-point reading
    if np.all(dist <= ident):
        return _shape(src_values[j])
    if source.cells is None or source.degree is None or source.cell_dim is None:
        raise ValueError("the source declares no cells (exports \"cells\", \"degree\", \"cell_dim\"): its data are "
                         "read only by its own elements")
    from core.declared_cells import Elements
    m = int(source.cell_dim)
    if m == 0:                                              # vertex cells: the data are at the source's points only
        raise ValueError(f"{int(np.sum(dist > ident))} target point(s) lie in no cell of the source "
                         f"(its cells are its points)")
    if m == shared:                                         # cells of the points' own dimension (a body field)
        V = Elements(S, source.cells, int(source.degree)).evaluate(src_values, T)
    else:                                                   # interface cells: each read in its own geometry
        V = _on_embedded_cells(S, source.cells, int(source.degree), m, src_values, T)
    if not np.all(np.isfinite(V)):
        raise ValueError(f"{int(np.sum(~np.isfinite(V).all(axis=1)))} target point(s) lie in no cell of the source")
    return _shape(V)


def format_for_fenics(
    interface_data: InterfaceData,
    bc_type: str = "dirichlet",
    interface_axis: int = 0,
    interface_coord: float = 0.5,
) -> str:
    """Format interface data as a FEniCS Python code snippet that applies them at this side's interface.

    bc_type 'dirichlet' (data this side imposes) gives `bc_interface`, a dirichletbc on the interface dofs;
    'neumann' (data entering as a functional) gives `_fn` and `ds_iface` for the load `L += inner(_fn, v) * ds_iface`.

    THE TRANSFER PRINCIPLE (openpaso_interface.apply_trace, on both sides' declared cells): the snippet carries the
    source's own field, its "degree" on its declared "cells", onto the FEniCS space's own interface nodes: evaluated
    there for Dirichlet data, the L2 projection onto the space's trace on its own interface cells for Neumann data
    (the integrals exact on the common refinement of the two sides' cells); a source of degree 0 (one value per cell)
    is projected for both. This side's interface cells are the faces of V's cells (in VTK order, vtk_permutation of
    its element's reference points) whose nodes all lie on the interface (OwnElements.facets). Positions are the
    coordinates along the interface: the axes other than `interface_axis` (one on a line interface of a 2-D space,
    the two in-plane ones on a plane of a 3-D space). Nothing is interpolated linearly, extrapolated or read from the
    nearest point. The snippet imports openpaso_interface (the participant library, on a participant's import path
    under couple and couple_levels) and reads V (the function space), domain, fdim, fem, mesh (dolfinx.mesh), np and,
    for a Neumann load, ufl.

    SCALAR AND VECTOR fields: for a vector field (a displacement, a velocity, a traction) the FEniCSx space is
    BLOCKED: one row of `tabulate_dof_coordinates()` per NODE, and component c of node n at scalar index `n*bs + c`.
    Writing `func.x.array[i]` with `i` a node index fills component 0 of node i and leaves every other component at
    zero, so the snippet loops over components and indexes `n*bs + c`.

    Args:
        interface_data: the source's interface data: `values` (N,) or (N, n_comp) (one row per cell at degree 0),
            its declared `cells` and `degree`.
        bc_type: 'dirichlet' or 'neumann'.
        interface_axis: Axis of the interface (0=x, 1=y, 2=z).
        interface_coord: Coordinate of the interface.

    Returns:
        Python code snippet for FEniCS. ValueError when the data declare no cells or degree (they are read only by
        their own elements), or for a volume field (interface_axis -1: no interface to apply them at).
    """
    if interface_data.cells is None or interface_data.degree is None:
        raise ValueError("the interface data declare no cells (\"cells\", \"degree\"): they are carried onto the "
                         "FEniCS side only by their own elements")
    if int(interface_axis) < 0:
        raise ValueError("a volume field (interface_axis -1) has no interface plane to apply it at")
    coords = np.atleast_2d(np.asarray(interface_data.coordinates, float))
    raw = np.asarray(interface_data.values, float)
    vector = raw.ndim >= 2 and raw.shape[-1] > 1
    values = raw.reshape(raw.shape[0], -1) if raw.size else raw.reshape(0, 1)
    ncomp = values.shape[1]
    field_vals = (values.tolist() if vector else values.ravel().tolist())
    cells = [[int(i) for i in c] for c in interface_data.cells]
    deg = int(interface_data.degree)

    axis_name = ['x', 'y', 'z'][interface_axis]
    kind = ("Dirichlet BC" if bc_type == "dirichlet"
            else "Neumann BC (flux/traction)")
    header = f"""\
# Interface {kind} from coupled solver
# the source: {len(coords)} points at {axis_name}={interface_coord}, its {len(cells)} cells of degree {deg}, \
{ncomp} component(s)
from openpaso_interface import OwnElements, apply_trace, coord_tol, vtk_permutation
_src_xyz = np.array({coords.tolist()})
_src_vals = np.array({field_vals})
_src_cells = {cells}
_src_degree = {deg}
# THE COORDINATE IDENTITY of this side's mesh (openPASO's coord_tol at full precision): a node is on the interface
# plane when its coordinate is the plane's within it
_ident = coord_tol(None, float(np.ptp(domain.geometry.x, axis=0).max()), [[float(np.abs(domain.geometry.x).max())]])

def interface_marker(x):
    return np.abs(x[{interface_axis}] - {interface_coord}) <= _ident

interface_facets = mesh.locate_entities_boundary(domain, fdim, interface_marker)
_iface_nodes = fem.locate_dofs_topological(V, fdim, interface_facets)
"""
    # ONE assignment body for both the scalar and the vector case: `bs` is the
    # space's own block size, so the scalar case (bs == 1) reduces to
    # `array[n]`.
    fill = f"""\
# THIS SIDE'S INTERFACE CELLS: V's cells in VTK order, their faces whose nodes all lie on the interface, as
# positions in _iface_nodes; the positions along the interface: the axes other than {interface_axis}
_bs = V.dofmap.index_map_bs
_gdim = domain.geometry.dim
_deg = V.element.basix_element.degree
_X = V.tabulate_dof_coordinates()[:, :_gdim]
_perm = vtk_permutation(V.element.basix_element.points.tolist())
_on = {{int(_d) for _d in _iface_nodes}}
_vcells = [[int(_c[_i]) for _i in _perm] for _c in np.asarray(V.dofmap.list)
           if sum(int(_d) in _on for _d in _c) >= _gdim]
_at = {{int(_d): _i for _i, _d in enumerate(_iface_nodes)}}
_iface_cells = [[_at[_n] for _n in _f] for _f in OwnElements(_X.tolist(), _vcells, _deg).facets(lambda _n: _n in _on)]
_tan = [_a for _a in range(_gdim) if _a != {interface_axis}]
_x = (_X[_iface_nodes][:, _tan] if len(_tan) > 1 else _X[_iface_nodes, _tan[0]]).tolist()
_xp = (_src_xyz[:, _tan] if len(_tan) > 1 else _src_xyz[:, _tan[0]]).tolist()

# THE SOURCE'S FIELD AT THIS SIDE'S INTERFACE NODES, by the transfer principle (component by component)
_vals = np.asarray(apply_trace(_x, _xp, _src_vals.tolist(), _deg, _src_degree, {bc_type == "dirichlet"},
                               _iface_cells, _src_cells), float).reshape(len(_x), -1)
_fn = fem.Function(V)
_ncomp = {ncomp}
for _i, _n in enumerate(_iface_nodes):
    for _c in range(min(_ncomp, _bs)):
        _fn.x.array[_n * _bs + _c] = _vals[_i, _c]
"""
    if bc_type == "dirichlet":
        return header + f"""
{fill}
bc_interface = fem.dirichletbc(_fn, _iface_nodes)
"""
    return header + f"""
facet_tags = mesh.meshtags(domain, fdim, np.sort(interface_facets),
                            np.full(len(interface_facets), 99, dtype=np.int32))
ds_iface = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)(99)

{fill}
# Add to RHS:  L += ufl.inner(_fn, v) * ds_iface     (vector)
#              L += _fn * v * ds_iface               (scalar)
"""


def read_interface_cells(spec) -> dict:
    """{"coordinates" (n, d), "cells", "degree", "cell_dim"} of a side's interface as it DECLARES it: an InterfaceData,
    a dict, or the path of a JSON file holding them (a side's exports.json declares its interface nodes, cells, degree
    and cell dimension). ValueError naming what is missing; nothing is inferred from the coordinates."""
    if isinstance(spec, InterfaceData):
        d = {"coordinates": spec.coordinates, "cells": spec.cells, "degree": spec.degree, "cell_dim": spec.cell_dim}
    elif isinstance(spec, dict):
        d = spec
    else:
        try:
            d = json.loads(Path(str(spec)).read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"the interface file {spec} cannot be read as JSON ({exc})") from exc
    missing = [k for k in ("coordinates", "cells", "degree") if d.get(k) is None]
    if missing:
        raise ValueError(f"the interface declares no {', '.join(missing)}: its nodes, cells (node index lists in VTK "
                         f"order) and degree are read as declared, never inferred")
    return {"coordinates": np.atleast_2d(np.asarray(d["coordinates"], float)),
            "cells": [[int(i) for i in c] for c in d["cells"]], "degree": int(d["degree"]),
            "cell_dim": int(d["cell_dim"]) if d.get("cell_dim") is not None else None}


def _in_plane_axes(points: np.ndarray, normal_axis, m: int) -> list:
    """The m coordinate axes an interface's points spread along, its normal axis excluded (one along a line, two in
    a plane); ValueError when they do not number m."""
    axes = [a for a in range(points.shape[1]) if a != normal_axis and float(np.ptp(points[:, a])) > 0.0]
    if len(axes) != m:
        raise ValueError(f"the interface's points spread along {len(axes)} axes, its cells are {m}-dimensional")
    return axes


def _hat_funct(s: np.ndarray, cells: list, q: np.ndarray, var: str) -> str:
    """A 4C SYMBOLIC_FUNCTION_OF_SPACE_TIME (no table: an expression) of the piecewise-linear function with nodal
    values q at the positions s along a line, on the degree-1 line `cells` (node index pairs): the sum of q_j times
    the hat function of node j, max(0, min((t - s_l)/(s_j - s_l), (s_r - t)/(s_r - s_j))) with its own neighbours
    s_l, s_r (one side only at an end node), written with fabs (min(a, b) = (a + b - |a - b|)/2, max(0, t) =
    (t + |t|)/2): exact at every node and linear on every cell."""
    nb: dict = {}
    for a, b in cells:
        lo, hi = (a, b) if s[a] < s[b] else (b, a)
        nb.setdefault(hi, {})["l"] = lo
        nb.setdefault(lo, {})["r"] = hi
    terms = []
    for j, n in sorted(nb.items()):
        if float(q[j]) == 0.0:
            continue
        parts = []
        if "l" in n:
            parts.append(f"(({var}) - ({s[n['l']]:.17e}))/({s[j] - s[n['l']]:.17e})")
        if "r" in n:
            parts.append(f"(({s[n['r']]:.17e}) - ({var}))/({s[n['r']] - s[j]:.17e})")
        m = parts[0] if len(parts) == 1 else f"0.5*({parts[0]} + {parts[1]} - fabs({parts[0]} - {parts[1]}))"
        terms.append(f"({float(q[j]):.17e})*0.5*({m} + fabs({m}))")
    return " + ".join(terms) if terms else "0.0"


def format_for_4c_neumann(
    interface_data: InterfaceData,
    line_id: int = 3,
    target=None,
    interface_axis: Optional[int] = None,
    funct_id: int = 1,
) -> str:
    """The source's interface data `values` (a flux density, or a traction by its components, on the source's own
    declared cells: "cells", "degree") as a 4C Neumann condition on the 4C side's OWN interface cells (`target`: its
    interface "coordinates", "cells" in VTK order, "degree", "cell_dim", e.g. its exports.json; read_interface_cells).

    Natural data are carried by the consistent L2 projection (the transfer principle; participant_lib apply_trace):
    q_h in the 4C side's degree-k trace space with int q_h phi_j = int q phi_j for every one of its test functions
    phi_j, the integrals exact on the common refinement of the two sides' cells, so the load 4C assembles is the
    source's flux integrated against 4C's own test functions and its total is the source's total. On a degree-1 line
    q_h itself is written as a FUNCT (its piecewise-linear expression, exact on every cell) on DESIGN LINE `line_id`,
    one FUNCT per component numbered from `funct_id`; otherwise (degree 2, or a face of a 3-D side) the consistent
    nodal loads (M q_h)_j, M the target's interface mass matrix, as DESIGN POINT NEUMANN, E the design point of the
    4C side's interface node j (1-based, in the order of the target's coordinates). ValueError when either side
    declares no cells or degree: a flux is never replaced by its mean or read between points."""
    from participant_lib.openpaso_interface import apply_trace
    from tools.interface_stats import mass_matrix
    if interface_data.cells is None or interface_data.degree is None:
        raise ValueError("the source declares no cells or degree (\"cells\", \"degree\"): its flux is carried only "
                         "by the L2 projection on both sides' declared cells")
    if target is None:
        raise ValueError("the 4C side's interface cells are not given (target_interface: a JSON file with its "
                         "interface \"coordinates\", \"cells\" in VTK order, \"degree\" and \"cell_dim\", e.g. its "
                         "exports.json): the flux is L2-projected onto them, never replaced by its mean")
    tg = read_interface_cells(target)
    T, tcells, tk = tg["coordinates"], tg["cells"], tg["degree"]
    S = np.atleast_2d(np.asarray(interface_data.coordinates, float))
    m = tg["cell_dim"] or interface_data.cell_dim or 1
    if interface_data.cell_dim is not None and int(interface_data.cell_dim) != m:
        raise ValueError(f"the source's cells are {interface_data.cell_dim}-dimensional, the 4C side's {m}-dimensional")
    d = min(S.shape[1], T.shape[1])
    axes = _in_plane_axes(np.vstack([S[:, :d], T[:, :d]]), interface_axis, m)
    raw = np.asarray(interface_data.values, float)
    rows = raw.reshape(len(S), -1)
    ncomp = rows.shape[1]
    pos = (lambda P: P[:, axes[0]].tolist()) if m == 1 else (lambda P: [tuple(p) for p in P[:, axes].tolist()])
    q = np.asarray(apply_trace(pos(T), pos(S), rows.tolist(), tk, int(interface_data.degree), False, tcells,
                               [[int(i) for i in c] for c in interface_data.cells]), float).reshape(len(T), -1)
    total = mass_matrix(T[:, axes], tcells, tk, m) @ q                       # (M q_h)_j = int q phi_j
    head = (f"# {interface_data.field_name}: the source's flux on its {len(interface_data.cells)} cells of degree "
            f"{interface_data.degree}, L2-projected onto the 4C side's {len(tcells)} interface cells of degree {tk}\n"
            f"# (int q_h phi_j = int q phi_j for every 4C test function; total of each component: "
            + ", ".join(f"{float(v):.10e}" for v in total.sum(axis=0)) + ")\n")
    ones = ", ".join(["1"] * ncomp)
    if tk == 1 and m == 1:
        var = "xyz"[axes[0]]
        s = T[:, axes[0]]
        ids = [funct_id + c for c in range(ncomp)]
        out = (head + "DESIGN LINE NEUMANN CONDITIONS:\n"
               f"  - E: {line_id}\n    NUMDOF: {ncomp}\n    ONOFF: [{ones}]\n"
               f"    VAL: [{', '.join(['1.0'] * ncomp)}]\n    FUNCT: [{', '.join(str(i) for i in ids)}]\n")
        for c, fid in enumerate(ids):
            out += (f"FUNCT{fid}:\n  - SYMBOLIC_FUNCTION_OF_SPACE_TIME: "
                    f"\"{_hat_funct(s, tcells, q[:, c], var)}\"\n")
        return out
    out = head + ("# E: the design point of the 4C side's interface node j (1-based, in the order of its "
                  "coordinates)\nDESIGN POINT NEUMANN CONDITIONS:\n")
    for j, row in enumerate(total):
        out += (f"  - E: {j + 1}\n    NUMDOF: {ncomp}\n    ONOFF: [{ones}]\n"
                f"    VAL: [{', '.join(f'{float(v):.17e}' for v in row)}]\n    FUNCT: [{', '.join(['0'] * ncomp)}]\n")
    return out


def extract_full_field_from_vtu(
    vtu_path: Path,
    field_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract field values at ALL nodes from a VTU file.

    Unlike extract_interface_from_vtu which filters to an interface plane,
    this returns the complete field for full-domain comparison or transfer.

    Args:
        vtu_path: Path to VTU result file.
        field_name: Name of the field to extract (e.g. 'displacement', 'temperature').
            Also tries prefix matching (e.g. 'disp' matches 'displacement').

    Returns:
        Tuple of (coordinates, values) where coordinates is (N, 3) and
        values is (N,) for scalar or (N, n_comp) for vector fields.
    """
    from core.post_processing import read_mesh

    mesh = read_mesh(vtu_path)
    points = np.asarray(mesh.points)

    if field_name in mesh.point_data:
        values = np.asarray(mesh.point_data[field_name])
    else:
        # Try prefix match
        available = list(mesh.point_data.keys())
        for key in available:
            if key.startswith(field_name) or field_name.startswith(key):
                values = np.asarray(mesh.point_data[key])
                logger.info(f"Field '{field_name}' matched as '{key}'")
                break
        else:
            raise ValueError(
                f"Field '{field_name}' not found in {vtu_path.name}. "
                f"Available: {available}"
            )

    logger.info(f"Extracted {len(points)} nodes, field shape {values.shape}")
    return points, values
