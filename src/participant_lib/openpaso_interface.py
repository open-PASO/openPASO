"""Write a side's per-level interface file: its own trace and its own outward conormal flux at the interface points.

THE CONTRACT (the one flux quantity openPASO's checks and the task's files carry). At each interface point x_i the
side reports its OWN discrete field u_h(x_i) and its OWN outward conormal flux, taken from an element of its OWN mesh
that contains the point, with its OWN outward unit normal n:

    scalar field u (diffusion):        q = -(K grad u_h) . n          columns  x, y, u, q
    displacement (ux, uy) (elasticity): t = sigma(u_h) n,               columns  x, y, ux, uy, tx, ty
                                        sigma = lam tr(eps) I + 2 mu eps (- beta T I with a thermal load);
                                        declared finite strain ("kinematics": "finite_strain"): t = P N, the
                                        first Piola traction of St. Venant-Kirchhoff (first_piola_traction)

Not the flux it received, not a reaction, not a nodal average or a projection: the gradient of the element's own
shape functions. For a Lagrange element the nodal values define the element's field, so the gradient is computed
here from the side's nodes, its cells and its nodal values -- the same numbers whatever code solved for them.

Cells: lists of node indices in VTK node order, with their Lagrange degree (the cell type follows from the node
count, the degree and the nodes' dimension: 2-D 3/6 P1/P2 triangles, 4/9 Q1/Q2 quadrilaterals; 3-D 4/10 P1/P2
tetrahedra, 8/27 Q1/Q2 hexahedra; a line 2/3). vtk_permutation puts a code's own node order into VTK order from the
reference coordinates its element defines; lattice_cells builds the cells of a structured lattice; write_cells writes
a level's cells file (cells_level<k>.json beside field_level<k>.csv). Nothing is read from the node positions.

The points: those config.json prescribes ("interface_points": the list of the points a task prescribes, each [x, y]
([x, y, z] in 3-D), or the name of a CSV file beside config.json whose columns x, y(, z) hold them, e.g. the Gauss
points of the finest cells, whose weights the CSV file "interface_weights" names;
declared_interface_points, the one reader, refuses any other value by name), else the side's own interface nodes
(`facet_nodes`: every node of its interface cells, each once), where the file is a field on those cells (the checks
read it by their shape functions, with no weights to declare). `interface_points(p0, p1, n)` gives the n cell midpoints
p0 + (i + 1/2)(p1 - p0)/n of a straight interface from p0 to p1 to a caller that asks for them; config.json's count is
never read as points.

Standard library only (this directory is put on a participant's import path):
    from openpaso_interface import OwnElements, interface_points, write_interface_file, write_cells
"""
from __future__ import annotations

import ast
import bisect
import math
import sys

# THE COORDINATE IDENTITY (openPASO's tools.interface_stats.coord_rel and coord_tol, restated: this library is
# standard-library only): two copies of one coordinate printed with `digits` significant digits differ by at most
# 10^(1 - digits) of its magnitude, never below the floating-point zero 1e-14; digits None (coordinates this side
# computed in double precision) gives the floor. As a distance it is coord_rel(digits) x max(extent, max
# |coordinate|) (coord_tol, the one definition): a point is inside a cell, on a leg or on a face to it.
_REL_FLOOR = 1e-14
REL_FLOOR = _REL_FLOOR      # the relative zero floor (openPASO's floating-point zero) the served self-checks read


def coord_rel(digits=None):
    return max(10.0 ** (1 - int(digits)) if digits else 0.0, _REL_FLOOR)


def coord_tol(digits, extent, X=None):
    """THE COORDINATE IDENTITY AS A DISTANCE: coord_rel(digits) x max(extent, max |coordinate of X|) (X: points, or
    numbers), openPASO's interface_stats.coord_tol restated."""
    mag = 0.0
    for p in (X if X is not None else []):
        for c in (p if hasattr(p, "__len__") else (p,)):
            a = abs(float(c))
            if a > mag and math.isfinite(a):
                mag = a
    return coord_rel(digits) * max(float(extent), mag)


# THE n = 1 CASE OF THE SAME CONTRACT: a side whose config.json declares no interface is a
# single-code result run through the same served contract. It imports nothing and exports nothing; its export
# self-check does not apply and says so (NO_INTERFACE); it writes its field_level<k>.csv and cells_level<k>.json at
# every level as a coupled side does, and every other self-check runs as for a coupled side.
INTERFACE_KEYS = ("interface", "iface", "interface_legs")
NO_INTERFACE = ("EXPORT SELF-CHECK: no interface: not applicable (this side's config.json declares none, so it is "
                "the n = 1 case: it imports nothing and exports nothing)")
# AN EXPORT WITH NO INTERFACE NODE IS REFUSED (one rule, every served contract): a coupled side hands the exports.json it
# is about to write through refuse_empty_interface. An interface lookup that found none of the side's own nodes leaves
# empty arrays, which every other check passes (measured: the shipped DUNE file on a horizontal interface exported none
# and returned 0), and the coupling then has no trace and no flux to exchange.
EMPTY_INTERFACE = ("EXPORT SELF-CHECK: no interface node: this side's export holds none of its own nodes on the "
                   "interface config.json declares (\"coordinates\" is empty), so it carries no trace and no flux, and "
                   "the checks before it pass on empty arrays. The interface lookup reads the declared interface at the "
                   "coordinate identity of the print digits: check that this side's mesh has nodes on it and that the "
                   "lookup reads the axis (or the face) the declaration fixes. Nothing was exported")


def refuse_empty_interface(payload):
    """The one rule of every served export: `payload`, the exports.json a coupled side is about to write, returned
    unchanged when its "coordinates" hold at least one interface node; a stop (SystemExit, EMPTY_INTERFACE) when they
    hold none."""
    co = payload.get("coordinates") if isinstance(payload, dict) else None
    if co is None or len(co) == 0:
        raise SystemExit(EMPTY_INTERFACE)
    return payload


# A SOLVED FIELD THAT IS NOT FINITE IS REFUSED (one rule, with one code and with several): the check needs no interface,
# so a side hands its solved field through refuse_non_finite right after its solve, before anything is recovered,
# written or exported, in every served contract but the three deal.II wrappers (their program stops such a solution
# itself), the particle gas (it solves no field) and the nine that always couple, the thermo-mechanical sides and the
# fluid-structure walls (their export self-check reads what they export). (Measured: with no interface declared, FEniCSx
# contracts whose solve held nothing wrote a field file of non-finite values and ended with exit code 0; their check for
# such values read the interface's arrays and ran on a coupled side only.)
NON_FINITE_FIELD = ("FIELD: {n} of the {m} values of the solved field are not finite: the solve did not produce a "
                    "usable field, so no field file of this level was written and nothing was exported")


def refuse_non_finite(values):
    """The one rule of the sides named above: `values`, the solved field's values (a dof vector, rows of components, the
    vectors of several fields: any nesting of numbers and, where the caller has imported NumPy, of its arrays),
    returned unchanged when every one is finite; a stop (SystemExit, NON_FINITE_FIELD) when one is not."""
    np = sys.modules.get("numpy")
    n, m, stack = 0, 0, [values]
    while stack:
        v = stack.pop()
        if np is not None and isinstance(v, np.ndarray) and v.dtype != object:
            n, m = n + int((~np.isfinite(v)).sum()), m + int(v.size)
        elif hasattr(v, "__iter__"):
            stack.extend(v)
        else:
            n, m = n + (not math.isfinite(v)), m + 1
    if n:
        raise SystemExit(NON_FINITE_FIELD.format(n=n, m=m))
    return values


def interface_nodes(points, tol, axis=0, value=None, span=None, legs=(), along=None, boundary=None, dim=2):
    """THE INTERFACE NODES, SERVED: which nodes of a side's space lie on the interface config.json declares is the
    coupling's bookkeeping, not the solve's, so the served contracts read them here from their space's own nodes, after
    the hole that built the space (as the deal.II program serves "the interface dofs in order along it"). (rows,
    positions): the rows of `points` (every node of the space, [x, y] or [x, y, z], in the space's own numbering) on the
    declared interface, in order along it:
      the line (dim 2) or plane (dim 3) x[axis] = value: every row within `tol` of it; in 2-D sorted along the other
        coordinate, the positions that coordinate; in 3-D in the rows' own order, the positions their points (the
        contract orders a plane);
      legs, (("x"|"y", position, from, to), ...) of a bent interface: every row of `boundary` (the nodes on the mesh's
        boundary; every row where None) within `tol` of a leg, sorted by along(their [x, y]), the distance along the
        legs, the positions their [x, y].
    A 2-D side whose nodes do not run along the declared interface from end to end, once (span: the line's ends along
    it; the legs: their whole length), or a 3-D side with no node on the plane, stops: SystemExit("INTERFACE NODES: ..."),
    the mesh to mend. (Measured: lists built from a mesh's vertices missed the edge midpoints at degree 2, and lists
    built by place carried other nodes' values under the interface's coordinates.)"""
    pts = [[float(c) for c in p] for p in points]
    if legs:
        rows = list(range(len(pts))) if boundary is None else sorted({int(r) for r in boundary})

        def _on(p):
            for ax, pos, a, b in legs:
                c = 0 if ax in ("x", 0) else 1
                if abs(p[c] - pos) <= tol and min(a, b) - tol <= p[1 - c] <= max(a, b) + tol:
                    return True
            return False
        rows = [r for r in rows if _on(pts[r])]
        s = [float(v) for v in along([pts[r][:2] for r in rows])] if rows else []
        order = sorted(range(len(rows)), key=lambda i: s[i])
        rows, s = [rows[i] for i in order], [s[i] for i in order]
        total = sum(abs(b - a) for _ax, _pos, a, b in legs)
        twice = any(t - u <= 0 for u, t in zip(s, s[1:]))
        if len(rows) < 2 or twice or abs(s[0]) > tol or abs(s[-1] - total) > tol:
            said = ", ".join(f"{'xy'[0 if ax in ('x', 0) else 1]} = {pos:g} from {a:g} to {b:g}" for ax, pos, a, b in legs)
            raise SystemExit(f"INTERFACE NODES: the interface is the legs {said} ({total:g} long), and this side's mesh "
                             f"has {len(rows)} boundary node(s) on them"
                             + (f", from {s[0]:g} to {s[-1]:g} along them" if rows else "")
                             + (", two of them at one point" if twice else "")
                             + ": the mesh's boundary does not run along the declared interface from end to end, once. "
                               "Build the mesh on the region config.json declares. Nothing was exported.")
        return rows, [pts[r][:2] for r in rows]
    rows = [r for r, p in enumerate(pts) if abs(p[axis] - value) <= tol]
    if dim == 3:
        if not rows:
            raise SystemExit(f"INTERFACE NODES: the interface is the plane {'xyz'[axis]} = {value:g}, and this side's "
                             "space has no node on it: the mesh does not reach the declared interface. Build the mesh "
                             "on config.json's box. Nothing was exported.")
        return rows, [pts[r] for r in rows]
    al = 1 - axis
    rows.sort(key=lambda r: pts[r][al])
    pos = [pts[r][al] for r in rows]
    lo, hi = span
    twice = any(t - u <= 0 for u, t in zip(pos, pos[1:]))
    if len(rows) < 2 or twice or abs(pos[0] - lo) > tol or abs(pos[-1] - hi) > tol:
        raise SystemExit(f"INTERFACE NODES: the interface is the line {'xy'[axis]} = {value:g} from {lo:g} to {hi:g}, and "
                         f"this side's space has {len(rows)} node(s) on it"
                         + (f", from {min(pos):g} to {max(pos):g}" if rows else "")
                         + (", two of them at one point" if twice else "")
                         + ": the mesh does not cover the declared interface from end to end, once. Build the mesh on "
                           "config.json's box. Nothing was exported.")
    return rows, pos


def interface_declared(cfg) -> bool:
    """True when a side's config.json declares an interface: "interface" (in the format of "boundary": segments and
    arcs, or 3-D planar faces), "iface" (a face of its box) or "interface_legs" (bent legs), the keys openPASO's
    checks read. False is the n = 1 case (INTERFACE_KEYS, NO_INTERFACE)."""
    if not isinstance(cfg, dict):
        return False
    return any(cfg.get(k) not in (None, "", [], {}) for k in INTERFACE_KEYS)


# THE ELEMENT A SIDE DECLARES (openPASO's core.catalogue_inputs._declared_element and tools.vv_standards.element_orders,
# restated: this library is standard-library only). Every contract reads its degree here, with no default, and stops
# before solving when config.json declares none.
NO_ELEMENT = ("its config.json declares no element: \"element\" (an id, e.g. Q2_quad, TH_tri, MORLEY_tri) or "
              "\"degree\" (a Lagrange degree)")
_CELL_DEGREE = {("HEX", 8): 1, ("HEX", 20): 2, ("HEX", 27): 2, ("QUAD", 4): 1, ("QUAD", 8): 2, ("QUAD", 9): 2,
                ("TRI", 3): 1, ("TRI", 6): 2, ("TET", 4): 1, ("TET", 10): 2, ("TETRA", 4): 1, ("TETRA", 10): 2,
                ("WEDGE", 6): 1, ("WEDGE", 15): 2, ("WEDGE", 18): 2}


def element_field_order(element):
    """The formal order of the field of a declared element id (vv_standards.element_orders' "field"): a Taylor-Hood
    pair 3, Morley 2, an EAS hexahedron 2, SIPG of degree k k + 1, a cell named by its node count (HEX8, QUAD9, TRI6,
    ...) its Lagrange degree plus one, P<k> / Q<k> k + 1; None for an id the table does not know."""
    import re as _re
    e = str(element or "").strip().upper().replace("-", "_")
    if not e:
        return None
    if e.startswith("TH") or "TAYLOR" in e:
        return 3
    if "MORLEY" in e or "EAS" in e:
        return 2
    m = _re.search(r"SIPG_?[PQ]?(\d)", e)
    if m:
        return int(m.group(1)) + 1
    m = _re.match(r"(HEX|QUAD|TRI|TET|TETRA|WEDGE)(\d+)", e)
    if m:
        k = _CELL_DEGREE.get((m.group(1), int(m.group(2))))
        if k:
            return k + 1
    m = _re.match(r"[PQ](\d)", e)
    return int(m.group(1)) + 1 if m else None


def declared_degree(cfg):
    """(degree, None) or (None, why): THE LAGRANGE DEGREE A SIDE'S config.json DECLARES, as openPASO's checks read it
    (core.catalogue_inputs._declared_element): "element" first, an id whose field order the table gives
    (element_field_order), the degree that order less one; else "degree", a positive integer. Why: the element has no
    formal order in the table, or neither is declared (NO_ELEMENT)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    el = cfg.get("element")
    if isinstance(el, str) and el.strip():
        p = element_field_order(el)
        if p is None:
            return None, (f"its config.json \"element\" {el!r} has no formal order in the table "
                          f"(vv_standards.element_orders)")
        return int(p) - 1, None
    deg = cfg.get("degree")
    if isinstance(deg, int) and not isinstance(deg, bool) and deg > 0:
        return int(deg), None
    return None, NO_ELEMENT


# AN ELEMENT WHOSE ESSENTIAL DATA ARE NOT HELD ON THE DOFS OF ONE SPACE is none a served contract's lines can read:
# they read what a solve holds from the dofs its conditions hold (held_boundary_reason) and recover the flux from the
# rows of one space. An element that imposes its boundary data weakly holds no dof, and the conditions of a mixed space
# index that space. Told from the id config.json declares (declared, never inferred), before anything is solved.
_NOT_ON_ONE_SPACE = (
    (lambda e: "SIPG" in e, "an interior-penalty discontinuous Galerkin element, which imposes its boundary data "
                            "weakly and holds no dof"),
    (lambda e: e.startswith("TH") or "TAYLOR" in e, "a Taylor-Hood pair, solved in a mixed space of two fields whose "
                                                    "conditions index that space"),
)


def unserved_element(cfg):
    """'' or WHY THE ELEMENT config.json DECLARES IS NONE THIS CONTRACT'S SERVED LINES CAN READ, one sentence with the
    route that remains: the declared id is of a method whose essential data are not held on the dofs of one space
    (_NOT_ON_ONE_SPACE). declared_degree reads the same id's formal order, as the checks do, and is not changed."""
    el = (cfg if isinstance(cfg, dict) else {}).get("element")
    e = str(el or "").strip().upper().replace("-", "_")
    for is_it, what in _NOT_ON_ONE_SPACE:
        if e and is_it(e):
            return (f"config.json declares the element {el!r}, {what}. This contract's served lines read what a solve "
                    f"holds from the dofs of one space, so it does not serve that element: write this side from the "
                    f"code's own template, as a side no served contract solves (prepare_simulation gives it)")
    return ""


def refuse_unserved_element(cfg):
    """The one refusal of such an element: a stop (SystemExit) with unserved_element's sentence, before anything is
    solved, where config.json declares one; nothing otherwise."""
    why = unserved_element(cfg)
    if why:
        raise SystemExit(f"ELEMENT: {why}. Nothing was solved")


# ── THE PROBLEM'S DATA, ONE NAME PER DATUM (PROBLEM_FILE_v1.md) ─────────────────────────────────────────
# A side's config.json is its problem file plus its own declarations, and a served contract reads every datum of the
# problem under the problem file's own key and in its form (PROBLEM_FILE_v1.md sections 4 to 6; coupling_knowledge
# section 3c): nothing is translated, and no key of a contract's own states a datum a second time. RETIRED_KEYS are
# the names a datum was once read under. A config.json that states one is refused with the problem file's key for that
# datum (retired_stop), never read and never silently ignored: measured, a second key for the outer data left the end
# faces natural while the problem held them.
RETIRED_KEYS = {
    "full_outer_dirichlet": ("\"outer\" (\"T_outer\", \"u_outer\") per piece: {piece: its value, or null for a "
                             "natural piece}"),
    "udx": "\"u_outer\"", "udy": "\"u_outer\"", "UX_outer": "\"u_outer\"", "UY_outer": "\"u_outer\"",
    "ux_outer": "\"u_outer\"", "uy_outer": "\"u_outer\"",
    "outer_expr": "\"outer\" (a number or an expression)",
    "source_const": "\"source_expr\" (a number is an expression; \"0\" states that there is none)",
    "rho_c": "\"rhoc\"", "t_start": "\"t0\"", "lambda": "\"lam\"", "lmbda": "\"lam\"",
    # the catalogue's other names of a datum (core.catalogue_inputs.OTHER_NAMES)
    "velocity": "\"b\"", "source": "\"source_expr\"", "kxx": "\"k\" (a d x d matrix)", "kxy": "\"k\" (a d x d matrix)",
    "kyx": "\"k\" (a d x d matrix)", "kyy": "\"k\" (a d x d matrix)", "nt": "\"n_steps\"",
}


def retired_stop(cfg):
    """None, or THE STOP OF A config.json THAT STATES A DATUM UNDER A RETIRED NAME (RETIRED_KEYS): it names each such
    key with the problem file's key for its datum, and the contract stops with it before anything is solved. A datum
    in a retired form stops the same way: "initial" other than {"<field>": a number, an expression or a list}, and "k"
    as numbers in one row (the matrix is nested, one row per coordinate: [[kxx, kxy], [kyx, kyy]])."""
    if not isinstance(cfg, dict):
        return None
    said = [f"\"{k}\" (the problem file states this datum as {RETIRED_KEYS[k]})" for k in cfg if k in RETIRED_KEYS]
    if cfg.get("initial") is not None and not isinstance(cfg["initial"], dict):
        said.append("\"initial\" as a bare value (the problem file states it per field: {\"u\": a number, an "
                    "expression or a list})")
    if isinstance(cfg.get("k"), (list, tuple)) and cfg["k"] and not isinstance(cfg["k"][0], (list, tuple)):
        said.append("\"k\" as numbers in one row (the problem file states a matrix nested, one row per coordinate: "
                    "[[kxx, kxy], [kyx, kyy]])")
    if not said:
        return None
    return ("RETIRED KEY: config.json states " + "; ".join(said) + ". One name per datum: a second name could state "
            "another problem, so no served contract reads one. Write the datum under the problem file's key. Nothing "
            "was solved")


_EXPR_FUNCTIONS = ("sin", "cos", "tan", "exp", "log", "sqrt", "tanh", "sinh", "cosh", "abs")


def expression_fn(value, names=("x", "y"), where="config.json"):
    """ONE SCALAR DATUM AS A FUNCTION of the coordinates `names` (x, y[, z][, t]), from the problem file's form
    (PROBLEM_FILE_v1.md section 1): a number, or an expression string in Python syntax (`^` read as `**`) with pi and
    sin, cos, tan, exp, log, sqrt, tanh, sinh, cosh (and abs); a Python function of the coordinates (an EDIT-block
    body) is taken as it is. Where the caller has imported NumPy (this library stays standard-library only), it
    evaluates with NumPy's functions, on arrays and numbers alike, and returns the coordinates' shape; else by math. A
    number's function carries it as .constant, an expression's its text as .text. ValueError when the value is none of
    these, or names anything else."""
    if callable(value):
        return value
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{where} = {value!r} is not a number or an expression")
    if not isinstance(value, str):
        v = float(value)

        def const(*a):
            return _zero_like(*_symbolic(a)) + v
        const.constant = v
        return const
    try:
        tree = ast.parse(value.replace("^", "**"), f"<{where}>", "eval")
    except SyntaxError as exc:
        raise ValueError(f"{where} = {value!r} is not an expression ({exc.msg})")
    # a unary plus is the identity and is taken out of the tree: NGSolve's CoefficientFunction has none (measured:
    # +x raises there)
    code = compile(ast.fix_missing_locations(_NoUnaryPlus().visit(tree)), f"<{where}>", "eval")
    unknown = [n for n in code.co_names if n not in names and n not in _EXPR_FUNCTIONS and n != "pi"]
    if unknown:
        raise ValueError(f"{where} = {value!r} names {', '.join(unknown)}: an expression here reads "
                         f"{', '.join(names)}, pi and {', '.join(_EXPR_FUNCTIONS)}")

    def f(*a):
        kind, sym = _symbolic(a)
        env = _expression_functions(kind)
        env.update(zip(names, a))
        return eval(code, {"__builtins__": {}}, env) + _zero_like(kind, sym)
    f.text = value
    return f


class _NoUnaryPlus(ast.NodeTransformer):
    def visit_UnaryOp(self, node):
        self.generic_visit(node)
        return node.operand if isinstance(node.op, ast.UAdd) else node


def _symbolic(coords):
    """(kind, coordinate) of the first of `coords` that is a code's own symbolic object: "ngsolve" (a
    CoefficientFunction: NGSolve's x, y, a GridFunction) or "ufl" (a UFL expression: a component of SpatialCoordinate,
    or a dolfinx Function, which is a UFL coefficient), told by the modules of the classes of its type; ("",
    coords[0]) where every coordinate is a number or an array. The first symbolic coordinate decides for all of them:
    a number beside a symbol is a constant of that code's expression."""
    for c in coords:
        for k in type(c).__mro__:
            root = (getattr(k, "__module__", "") or "").split(".")[0]
            if root in ("ngsolve", "ufl"):
                return root, c
    return "", coords[0]


def _zero_like(kind, coordinate):
    """A zero of the coordinate's kind (_symbolic) and shape, the term that gives a constant datum the coordinates'
    shape. UFL folds 0.0 * x to its Zero, which carries no domain and absorbs a test function, so a form of a datum that
    is zero was refused ("This integral is missing an integration domain", measured on dolfinx 0.10); x - x stays an
    expression of x there, exactly zero, and changes no value (measured: the loads of four data bit for bit). Numbers,
    NumPy arrays and NGSolve's coordinates keep 0.0 * x. A STATED LIMIT: a UFL coordinate that is itself a constant
    carries no domain, and neither does the datum made of it."""
    return coordinate - coordinate if kind == "ufl" else 0.0 * coordinate


# WHERE tanh IS -1 OR 1 IN BINARY64, a derived bound: 1 - tanh(u) = 2 exp(-2u) / (1 + exp(-2u)) falls below 2^-54, half
# the spacing of the numbers below 1, above u = 19.07 (measured: math.tanh is 1.0 from 19.0616 on), and cosh overflows
# above 710. A cut at 20 lies between the two: beyond it tanh is -1 or 1, and sinh(20) / cosh(20) is 1.0 (measured);
# below it the quotient is tanh to rounding (measured against NumPy's tanh at 2014 arguments: within 3.4e-16)
_TANH_IS_ONE = 20.0


def _expression_functions(kind) -> dict:
    """The functions an expression is evaluated with: THOSE OF THE KIND OF ITS COORDINATES (_symbolic), one rule.
    Numbers and NumPy arrays take NumPy's (math's where the caller has not imported NumPy); a code's own symbolic
    coordinates take that code's symbolic functions, so that the datum evaluated on them is the code's own symbolic
    expression of it: NGSolve's x, y (a CoefficientFunction) take ngsolve's, UFL's spatial coordinates (FEniCSx,
    DUNE-fem) take ufl's. The library imports neither: the caller that holds such a coordinate has. Until this rule a
    datum's function called on NGSolve's x, y raised for every expression with a function in it (np.sin of a
    CoefficientFunction). STATED LIMITS on NGSolve's symbols: abs(u) is IfPos(u, u, -u), whose value at 0 is -0.0 (the
    sign of a zero only); tanh(u) is sinh(v) / cosh(v) with v the argument cut to [-_TANH_IS_ONE, _TANH_IS_ONE], where
    tanh is -1 or 1 in binary64 beyond the cut (uncut, cosh overflows above 710 and the quotient is not finite)."""
    if kind == "ngsolve":
        ng = sys.modules["ngsolve"]
        # each called from a frame of this module: ngsolve's functions import on their first call, by the builtins of
        # the frame that calls them, and the expression is evaluated without builtins
        env = {n: (lambda u, _f=getattr(ng, n): _f(u)) for n in ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh",
                                                                 "cosh")}
        def _tanh(u, _c=_TANH_IS_ONE):
            v = ng.IfPos(u - _c, _c, ng.IfPos(-_c - u, -_c, u))
            return ng.sinh(v) / ng.cosh(v)
        env["tanh"] = _tanh
        env["abs"] = lambda u: ng.IfPos(u, u, -u)
        env["pi"] = math.pi
        return env
    if kind == "ufl":
        ufl = sys.modules["ufl"]
        env = {n: getattr(ufl, n) for n in ("sin", "cos", "tan", "exp", "sqrt", "tanh", "sinh", "cosh")}
        env["log"], env["abs"], env["pi"] = ufl.ln, abs, math.pi
        return env
    np = sys.modules.get("numpy")
    if np is not None:
        env = {n: getattr(np, n) for n in _EXPR_FUNCTIONS}
        env["pi"] = np.pi
        return env
    env = {n: getattr(math, n) for n in _EXPR_FUNCTIONS if n != "abs"}
    env["abs"], env["pi"] = abs, math.pi
    return env


def _datum_fn(value, ncomp, names, where):
    """A function of the coordinates for one stated datum of a field of ncomp components: a scalar (ncomp 1) by
    expression_fn; a vector by a list of ncomp numbers or expressions (one per component), one number for every
    component, or a Python function returning the ncomp components."""
    if ncomp == 1 or callable(value):
        return expression_fn(value, names, where)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        c = expression_fn(value, names, where)

        def every(*a):
            return tuple(c(*a) for _j in range(ncomp))
        every.constant = (float(value),) * ncomp
        return every
    if isinstance(value, (list, tuple)) and len(value) == ncomp:
        comps = [expression_fn(v, names, f"{where}[{j}]") for j, v in enumerate(value)]

        def per_component(*a):
            return tuple(g(*a) for g in comps)
        if all(hasattr(g, "constant") for g in comps):
            per_component.constant = tuple(g.constant for g in comps)
        return per_component
    raise ValueError(f"{where} = {value!r} is not a list of {ncomp} numbers or expressions (one per component)")


def outer_data(value, pieces, ncomp=1, names=("x", "y"), key="outer", interface=()):
    """THE OUTER DATA IN THE PROBLEM FILE'S FORMS (PROBLEM_FILE_v1.md section 5), the one reader every served contract
    uses: {piece: f or None} for each of the side's outer `pieces` (box_pieces: its outer boundary less its interface).
    `value` is config.json's `key` ("outer" for the field u, "<field>_outer" for a named field such as "T_outer",
    "u_outer" for a displacement), else the EDIT block's constant for the same datum. A number or an expression (a
    vector: a list of ncomp numbers or expressions, or one number for every component) holds every outer piece; per
    piece, {piece: value or None}: None states the piece natural (zero conormal flux, not held) and maps to None. A
    piece of the `interface` may be named there and is not read. f maps the coordinates `names` to the data: an array
    (ncomp 1) or a tuple of ncomp arrays. ValueError, the contract's stop, naming a piece the per-piece object does not
    name (it has no datum, and nothing is guessed), a name that is no piece of the side, or a value it cannot read."""
    pieces, interface = [str(p) for p in pieces], [str(p) for p in interface]
    if value is None:
        raise ValueError(f"OUTER DATA: config.json states no \"{key}\": a number or an expression for every outer piece "
                         f"({', '.join(pieces) or 'none'}), or one value per piece with null for a natural piece")
    if not isinstance(value, dict):
        f = _datum_fn(value, ncomp, names, f"\"{key}\"")
        return {p: f for p in pieces}
    per = {str(p).strip().lower(): v for p, v in value.items()}
    foreign = [p for p in per if p not in pieces and p not in interface]
    if foreign:
        raise ValueError(f"OUTER DATA: \"{key}\" names {', '.join(foreign)}, no piece of this side's outer boundary (its "
                         f"pieces: {', '.join(pieces) or 'none'}" + (f"; its interface: {', '.join(interface)}"
                                                                    if interface else "") + ")")
    missing = [p for p in pieces if p not in per]
    if missing:
        raise ValueError(f"OUTER DATA: \"{key}\" states its data per piece and names no datum for "
                         f"{', '.join(missing)}: a piece without data is not guessed. State its value, or null where the "
                         f"piece is natural")
    return {p: (None if per[p] is None else _datum_fn(per[p], ncomp, names, f"\"{key}\"[{p}]")) for p in pieces}


def initial_data(cfg, field="u", ncomp=1, names=("x", "y")):
    """THE INITIAL DATA OF A FIELD in the problem file's form (PROBLEM_FILE_v1.md section 6), config.json "initial":
    {"<field>": a number, an expression or a list (all components)}: a function of the coordinates `names`, or None when
    config.json states none for this field. ValueError for another form (retired_stop names it first)."""
    ini = (cfg or {}).get("initial")
    if ini is None:
        return None
    if not isinstance(ini, dict):
        raise ValueError("config.json \"initial\" is not stated per field: {\"" + field + "\": a number, an expression "
                         "or a list}")
    if ini.get(field) is None:
        return None
    return _datum_fn(ini[field], ncomp, names, f"\"initial\"[{field}]")


_K_FORM = {"number": "one number", "matrix": "a d x d matrix", "expression": "an expression"}


def declared_k(cfg, forms=("number",), dim=2, needed=False):
    """(k, note): THE CONDUCTIVITY config.json STATES, BY ONE RULE FOR EVERY CONTRACT.
    A contract reads k in every form its served lines can use, `forms`: "number" (one number), "matrix" (the problem
    file's nested d x d matrix, one row per coordinate, returned as rows of floats) and "expression" (a string in x,
    y[, z], returned as a function: expression_fn). k is None where config.json states none (problem_data then stops a
    contract that needs k: no contract holds a k of its own). A k in a form the served lines cannot
    use is a ValueError naming the form where they need k -- on a side that declares an interface (its interface file's
    -k grad T . n), or on every side (`needed`: a served self-check takes k); elsewhere k is None and `note` is the
    NOTE to print: the solve builds that k itself from config.json's. A k in none of these forms is a ValueError."""
    cfg = cfg if isinstance(cfg, dict) else {}
    v = cfg.get("k")
    if v is None:
        return None, ""
    axes, form = ("x", "y", "z")[:dim], None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        form, val = "number", float(v)
    elif isinstance(v, str):
        try:
            form, val = "number", float(v)
        except ValueError:
            form, val = "expression", expression_fn(v, axes, "\"k\"")        # ValueError: no expression either
    elif (isinstance(v, (list, tuple)) and len(v) == dim
          and all(isinstance(r, (list, tuple)) and len(r) == dim for r in v)):
        try:
            form, val = "matrix", [[float(c) for c in r] for r in v]
        except (TypeError, ValueError):
            form = None
    said = {f: s.replace("d x d", f"{dim} x {dim}") for f, s in _K_FORM.items()}
    if form is None:
        raise ValueError(f"\"k\" = {v!r} is no form of k (one number, a {dim} x {dim} matrix one row per coordinate, or "
                         f"an expression in {', '.join(axes)})")
    if form in forms:
        return val, ""
    takes = " or ".join(said[f] for f in forms)
    if needed or interface_declared(cfg):
        raise ValueError(f"\"k\" = {v!r} is {said[form]}, and this contract's served lines take k as {takes} ("
                         + ("its served self-check takes k" if needed else
                            "this coupled side's interface file takes -k grad T . n") + ")")
    return None, (f"NOTE: config.json's k {v!r} is {said[form]}, which this file's served lines do not read (they take "
                  f"{takes}): your solve builds it from config.json's k (this file's K is None)")


def problem_box(cfg, dim=2):
    """(box, said) or (None, ""): THE BOX OF THE DOMAIN config.json STATES, ((x0, x1), (y0, y1)[, (z0, z1)]), in the
    problem file's domain forms (PROBLEM_FILE_v1 section 2): the box (every one of x0 .. z1), else, in 2-D, the box
    around its disk (center, radius). `said` names the keys it came from. A domain stated as "regions" is no box:
    problem_regions reads it (the box around their union). ValueError for a domain whose keys are not numbers."""
    cfg = cfg if isinstance(cfg, dict) else {}
    axes = ("x", "y", "z")[:dim]
    keys = [f"{a}{e}" for a in axes for e in "01"]
    try:
        if all(cfg.get(k) is not None for k in keys):
            v = [float(cfg[k]) for k in keys]
            return tuple((v[2 * i], v[2 * i + 1]) for i in range(dim)), ", ".join(keys)
        if dim == 2 and cfg.get("center") is not None and cfg.get("radius") is not None:
            (cx, cy), rad = (float(c) for c in cfg["center"]), float(cfg["radius"])
            return ((cx - rad, cx + rad), (cy - rad, cy + rad)), "center, radius (the box around the disk)"
    except (TypeError, ValueError, KeyError):
        raise ValueError("states a domain that is not numbers (" + ", ".join(
            f"{k} = {cfg.get(k)!r}" for k in keys + ["center", "radius"] if cfg.get(k) is not None) + ")")
    return None, ""


def _number(cfg, key):
    v = cfg.get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"\"{key}\" = {v!r} is not one number")
    return float(v)


# ── A DOMAIN STATED AS "regions" (PROBLEM_FILE_v1 section 2: a union of boxes, each with its own data) ────────────────
# THE REGION OF A POINT is the first declared box that holds it, at the coordinate identity (coord_tol of the print
# digits config.json declares, over the union's extent), as openPASO's checks read it (pde_consistency.datum_at); a
# region's datum is its own, else the side's (a key stated beside "regions" holds where a region states none). A point
# on the face two regions share belongs to the first of them, so a coefficient is read where a cell decides its
# region: at the cell's centroid (OwnElements, the interface files) or at a quadrature point (`where`: a point inside
# the cell). On a mesh whose cells do not cross a region's face, every point inside a cell takes the cell's region.
class Regional:
    """ONE DATUM STATED PER REGION, as one callable: R(x, y[, z], where=None) is its value at the points (numbers, or
    arrays of one shape), each from the region that holds the point `where` (default: the point itself; one point, or
    one per point), by region_of. A region's value is a number, a d x d matrix (as rows; at array points an array of
    shape (..., d, d)) or a function of the coordinates (an expression, evaluated at the points). R.region_of(x, y[,
    z]) is the region's index in the declared order (-1 where none holds the point); R.values the regions' values.
    ValueError for a point no region holds."""

    regional = True

    def __init__(self, name, boxes, values, ident):
        self.name, self.values, self.ident = name, list(values), float(ident)
        self.boxes = [tuple((float(lo), float(hi)) for lo, hi in b) for b in boxes]

    def region_of(self, *coords):
        np = sys.modules.get("numpy")
        if np is not None and any(getattr(c, "ndim", 0) for c in coords):
            C = np.broadcast_arrays(*[np.asarray(c, float) for c in coords])
            idx = np.full(C[0].shape, -1, int)
            for i, b in enumerate(self.boxes):
                m = idx < 0
                for c, (lo, hi) in zip(C, b):
                    m &= (c >= lo - self.ident) & (c <= hi + self.ident)
                idx[m] = i
            return idx
        p = [float(c) for c in coords]
        return next((i for i, b in enumerate(self.boxes)
                     if all(lo - self.ident <= c <= hi + self.ident for c, (lo, hi) in zip(p, b))), -1)

    def _none(self, at):
        return ValueError(f"{self.name} at (" + ", ".join(f"{float(c):.6g}" for c in at) + "): no declared region "
                          f"holds the point (config.json \"regions\", {len(self.boxes)} boxes)")

    def __repr__(self):                    # what a served message prints for the datum: each region's value
        return f"{self.name} per region: " + "; ".join(
            getattr(v, "text", None) or (format(getattr(v, "constant"), "g") if hasattr(v, "constant") else
                                         ("a function" if callable(v) else format(v, "g") if isinstance(v, float)
                                          else str(v))) for v in self.values)

    def __call__(self, *coords, where=None):
        np = sys.modules.get("numpy")
        if np is None or not any(getattr(c, "ndim", 0) for c in coords):
            w = coords if where is None else where
            i = self.region_of(*w)
            if i < 0:
                raise self._none(w)
            v = self.values[i]
            return v(*coords) if callable(v) else v
        P = np.broadcast_arrays(*[np.asarray(c, float) for c in coords])
        W = P if where is None else [np.broadcast_to(np.asarray(w, float), P[0].shape) for w in where]
        idx = self.region_of(*W)
        if (idx < 0).any():
            raise self._none([w[idx < 0].ravel()[0] for w in W])
        out = None
        for i in sorted(set(idx.ravel().tolist())):
            sel = idx == i
            v = self.values[i]
            val = np.asarray(v(*[p[sel] for p in P]) if callable(v) else v, float)
            if out is None:
                out = np.zeros(P[0].shape + (val.shape if not callable(v) else ()), float)
            out[sel] = val
        return out


# WHY A SCALAR CONTRACT TAKES NO REGIONS: the reasons the contracts that stop on "regions" state (problem_data's
# `regions`), one text per cause, each read off the code that solves the side.
NO_REGIONS_NODAL = ("this contract's code takes k and the source from NODAL values (Kratos's LaplacianElement: the "
                    "conductivity at a Gauss point is N . the nodal CONDUCTIVITY, the source N . the nodal source; "
                    "laplacian_element.cpp), so a k or a source that jumps on a face two regions share, whose nodes "
                    "both hold, cannot be stated to it: this contract serves no regions")
NO_REGIONS_SAMPLED = ("this contract's program takes one box and the source as samples on a grid through the mesh "
                      "nodes (source_sample: each cell's interpolant of them), so a source that jumps on a face two "
                      "regions share cannot be carried to it: this contract serves no regions")
NO_REGIONS_NODAL_SOURCE = ("this contract's served lines carry the source as a continuous function of the nodes "
                           "(source_function: its values at the dofs), so a source that jumps on a face two regions "
                           "share cannot be carried: this contract serves no regions")


def problem_regions(cfg, dim=2, k_forms=("number",), k_needed=False, names=None):
    """THE REGIONS config.json STATES ("regions": [{x0, x1, y0, y1[, z0, z1], and the region's data}, ...]), read by
    the one rule above: (regions, box, ident), regions a list of {"box": ((x0, x1), (y0, y1)[, (z0, z1)]), "k": k (in
    the forms `k_forms`, declared_k's rule), "source": the source (expression_fn of source_expr), "reaction": c (0
    where neither the region nor the side states one), and each other number the region states}, a region's datum its
    own, else the side's; box the box around their union; ident the coordinate identity that decides a point on a face.
    ValueError for regions that are not a list of boxes of numbers, or a datum that cannot be read."""
    regs = cfg.get("regions")
    axes = ("x", "y", "z")[:dim]
    names = names or axes
    if not isinstance(regs, list) or not regs or not all(isinstance(r, dict) for r in regs):
        raise ValueError(f"\"regions\" = {regs!r} is not a list of boxes, each with its own data")
    out, boxes = [], []
    for i, r in enumerate(regs):
        try:
            b = tuple((float(r[f"{a}0"]), float(r[f"{a}1"])) for a in axes)
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"region {i} of \"regions\" states no box of numbers "
                             f"({', '.join(f'{a}0, {a}1' for a in axes)})")
        if any(hi <= lo for lo, hi in b):
            raise ValueError(f"region {i} of \"regions\" is an empty box {b}")
        boxes.append(b)
        here = {**{k: v for k, v in cfg.items() if k not in ("regions",)}, **r}
        reg = {"box": b}
        if here.get("k") is not None:
            reg["k"], _note = declared_k({**here, **{ik: cfg.get(ik) for ik in INTERFACE_KEYS}}, k_forms, dim, k_needed)
            if reg["k"] is None:
                reg["k_note"] = _note
        if here.get("source_expr") is not None:
            reg["source"] = expression_fn(here["source_expr"], names, f"\"regions\"[{i}] source_expr")
        reg["reaction"] = _number(here, "reaction") if here.get("reaction") is not None else 0.0
        for key in ("rhoc", "beta"):
            if here.get(key) is not None:
                reg[key] = _number(here, key)
        out.append(reg)
    box = tuple((min(b[d][0] for b in boxes), max(b[d][1] for b in boxes)) for d in range(dim))
    ident = coord_tol(cfg.get("print_digits"), max(hi - lo for lo, hi in box), [c for lh in box for c in lh])
    return out, box, ident


def coefficient_at(cfg, name, *coords, where=None, dim=None):
    """THE DATUM `name` ("k", "source_expr", "reaction", "rhoc", ...) config.json STATES, AT THE POINTS (x, y[, z]),
    read as problem_data reads it: where config.json states "regions", each point's from the region that holds the
    point `where` (default the point itself: pass a point inside the cell, its centroid or a quadrature point, where a
    point lies on a face two regions share), else the side's one datum. The served helper for a solve that takes its
    data per region; problem_data's K, F_SRC (and a varying reaction) are the same readings as callables."""
    cfg = cfg if isinstance(cfg, dict) else {}
    dim = dim or len(coords)
    key = {"source": "source_expr", "f": "source_expr"}.get(name, name)
    if cfg.get("regions") is None:
        if key == "source_expr":
            return expression_fn(cfg.get("source_expr"), ("x", "y", "z")[:dim], "\"source_expr\"")(*coords)
        if key == "k":
            return declared_k(cfg, ("number", "matrix", "expression"), dim)[0]
        return _number(cfg, key) if cfg.get(key) is not None else (0.0 if key == "reaction" else None)
    regs, _box, ident = problem_regions(cfg, dim, ("number", "matrix", "expression"))
    field = {"source_expr": "source"}.get(key, key)
    vals = [r.get(field) for r in regs]
    if any(v is None for v in vals):
        raise ValueError(f"region {vals.index(None)} of \"regions\" states no {key}, and the side states none")
    return Regional(key, [r["box"] for r in regs], vals, ident)(*coords, where=where)


_NEED_READ = ("box", "k", "source_expr", "initial", "material", "body_force", "source_T")

# THE KEYS problem_data READS, AS ONE LIST: every key of the problem file a served
# contract takes from config.json through problem_data, in this order: the domain (a box; a disk, center and radius,
# stands in for it in 2-D), the coefficients, the sources, the time interval and the initial data ("regions", a union of
# boxes with their data, is read by problem_regions where a contract takes them). A contract names what it needs in
# its call (`need`), and need_keys(need, dim, numbers) gives those keys; the outer data ("outer", "T_outer", "u_outer")
# and a contract's own keys are named in `need` as they are.
PROBLEM_DATA_KEYS = ("x0", "x1", "y0", "y1", "z0", "z1", "center", "radius", "k", "reaction", "rhoc",
                     "lam", "mu", "E", "nu", "beta", "source_expr", "source_ux", "source_uy", "source_uz", "source_T",
                     "t0", "t_end", "initial")


def need_keys(need, dim=2, numbers=()):
    """The config.json keys a contract's `need` (problem_data's argument) asks for: "box" is x0 .. y1 (and z0, z1 in
    3-D; "center" and "radius" may stand in for them in 2-D), "material" lam and mu ("E" and "nu" may stand in),
    "body_force" source_ux, source_uy[, source_uz], "initial" the key "initial"; every other entry (the outer data,
    rhoc, t_end, beta, a contract's own key) is its own key. In PROBLEM_DATA_KEYS' order, then the others as named."""
    axes = ("x", "y", "z")[:dim]
    keys = []
    for n in need:
        keys += ([f"{a}{e}" for a in axes for e in "01"] if n == "box" else ["lam", "mu"] if n == "material" else
                 [f"source_u{a}" for a in axes] if n == "body_force" else [n])
    keys += [k for k in numbers if k not in keys and k in need]
    order = {k: i for i, k in enumerate(PROBLEM_DATA_KEYS)}
    return sorted(dict.fromkeys(keys), key=lambda k: (order.get(k, len(order)), keys.index(k)))


def problem_data(cfg, dim=2, transient=False, k_forms=("number",), k_needed=False, need=(), numbers=(),
                 initial_fields=("u",), regions=False, kinematics=None):
    """THE PROBLEM'S DATA A SERVED CONTRACT TAKES FROM config.json, AND FROM config.json ALONE: each datum
    under the problem file's key and in its form (PROBLEM_FILE_v1 sections 2 to 6). A served contract holds no value of the problem. A datum of `need` that config.json does not state is a
    ValueError naming its key (every such key at once): the contract's stop before it solves. A domain stated as
    "regions" (a union of boxes, its data per region) is read where the contract says it takes them (`regions` True:
    the scalar contracts whose served lines take k per cell): "box" is then the box around the union, "regions" the
    regions (problem_regions), and "k", "source" and a "reaction" (or "rhoc", "beta") that differs between them are
    Regional callables, each region's own datum at a point (k one number where every region states the same); a
    contract that does not take them stops with a ValueError naming that form, and why (`regions` a text: the reason
    that contract states). The keys of the result:
      "box"          ((x0, x1), (y0, y1)[, (z0, z1)]): problem_box (the box, or the box around the disk)
      "k"            declared_k, in the forms `k_forms` the served lines can use (`k_needed`: a served self-check takes
                     k on every side). Where config.json states k in a form the served lines do not read and do not
                     need, "k" is None and "k_note" the NOTE to print: the solve builds that k (declared_k's rule)
      "source"       source_expr as a function of x, y[, z][, t] (expression_fn)
      "initial"      initial_data of the first of `initial_fields` ("u"), and "initial_<field>" of each of them
      "lam", "mu" and/or "E", "nu"   the material, each pair config.json states ("material" in `need`: one pair at
                     least; the contract converts the other, as it always has)
      "body_force"   source_ux, source_uy[, source_uz]: a function returning the components
      "source_T"     the source of the temperature, a function of x, y
      "rhoc", "t_end", "beta" and each key of `numbers`: one number each
      "reaction"     the c of + c u: 0 where config.json states none (no reaction term, as openPASO's checks read it)
      "t0"           (transient) the start of the time interval: 0 where config.json states none (the problem file's
                     default)
      "said"         the line the contract prints.
    Any other key of `need` (the outer data "outer", "T_outer", "u_outer", ...) is required to be stated; the contract
    reads it in its form. A datum config.json states in a form that cannot be read is a ValueError naming it.
    `kinematics`: the models whose traction the contract's served lines write, for a contract that reads config.json's
    "kinematics" (small strain the default): any other model declared there is a ValueError naming it and them."""
    cfg = cfg if isinstance(cfg, dict) else {}
    # THE INTERFACE FILE'S POINTS, read in their one form before anything is solved (declared_interface_points; the
    # served writers read them by the same function after the solve)
    declared_interface_points(cfg, dim)
    # THE OTHER SETTINGS THE SERVED LINES REFUSE AFTER THE SOLVE, refused here before it, by the same rules: the
    # printing of the handed-in files (number_format's) and the model of a displacement's traction (measured: a side's
    # dump refused "kinematics": "plane_strain" after each converged level, deleted its files and exited 0)
    why = print_digits_why(cfg.get("print_digits"))
    if why:
        raise ValueError(why)
    kin = cfg.get("kinematics")
    if kinematics is not None and kin not in (None, "", *kinematics):
        raise ValueError(f"declares \"kinematics\": {kin!r}; this contract writes the traction of "
                         + " and ".join(f"\"{m}\"" + (" (the default)" if m == "small_strain" else
                                                       " (St. Venant-Kirchhoff)" if m == "finite_strain" else "")
                                        for m in kinematics))
    axes = ("x", "y", "z")[:dim]
    names = axes + (("t",) if transient else ())
    out, took, notes, lacking = {}, [], [], []
    R = None
    if cfg.get("regions") is not None:
        stated = sorted({k for r in cfg["regions"] if isinstance(r, dict) for k in r} - {f"{a}{e}" for a in "xyz"
                                                                                      for e in "01"}) \
            if isinstance(cfg["regions"], list) else []
        if regions is not True:
            raise ValueError("states the domain as \"regions\" (a union of boxes" + (
                f", with {', '.join(stated)} per region" if stated else "") + "): " + (
                regions if isinstance(regions, str) and regions else
                "this contract's served lines take one box and one value of each datum for the whole side, and read "
                "no region; the contracts that read regions are the scalar ones, -div(k grad u) + c u = f, whose "
                "problem_data takes them (regions=True)"))
        R, rbox, rident = problem_regions(cfg, dim, k_forms, k_needed, names)
        out["regions"], out["box"] = R, rbox
        took.append(f"regions ({len(R)} boxes, per region {', '.join(stated) or 'nothing'}; the box around their "
                    f"union " + ", ".join(f"{a} {lo:g} .. {hi:g}" for a, (lo, hi) in zip(axes, rbox)) + ")")

        def _per_region(field, key):
            vals = [r.get(field) for r in R]
            if any(v is None for v in vals):
                return None
            if all(not callable(v) and v == vals[0] for v in vals):
                return vals[0]
            return Regional(key, [r["box"] for r in R], vals, rident)
    box, said = problem_box(cfg, dim) if R is None else (None, "")
    if box is not None:
        out["box"] = box
        took.append(said)
    elif R is not None:
        pass
    elif "box" in need:
        lacking.append(", ".join(f"\"{a}{e}\"" for a in axes for e in "01" if cfg.get(f"{a}{e}") is None)
                       + " (the domain's box" + ("; or \"center\" and \"radius\")" if dim == 2 else ")"))
    if R is not None and any(r.get("k") is not None or r.get("k_note") for r in R):
        if any(r.get("k_note") for r in R):                 # a k the served lines do not read: the solve builds it
            out["k"], out["k_note"] = None, next(r["k_note"] for r in R if r.get("k_note"))
            notes.append(out["k_note"])
        elif _per_region("k", "k") is None:
            lacking.append("\"k\" (in region " + str([r.get("k") is None for r in R].index(True)) + ")")
        else:
            out["k"] = _per_region("k", "k")
    elif cfg.get("k") is not None:
        k, note = declared_k(cfg, k_forms, dim, k_needed)
        out["k"] = k
        if k is not None:
            took.append("k")
        else:
            out["k_note"] = note
            notes.append(note)
    elif "k" in need:
        lacking.append("\"k\"")
    if R is not None and any(r.get("source") is not None for r in R):
        out["source"] = _per_region("source", "source_expr")
        if out["source"] is None:
            lacking.append("\"source_expr\" (in region " + str([r.get("source") is None for r in R].index(True)) + ")")
            del out["source"]
    elif cfg.get("source_expr") is not None:
        out["source"] = expression_fn(cfg["source_expr"], names, "\"source_expr\"")
        took.append("source_expr")
    elif "source_expr" in need:
        lacking.append("\"source_expr\"")
    for key in ("rhoc", "t_end", "beta") + tuple(k_ for k_ in numbers if k_ not in ("rhoc", "t_end", "beta")):
        if R is not None and key in ("rhoc", "beta") and any(r.get(key) is not None for r in R):
            out[key] = _per_region(key, key)
            if out[key] is None:
                lacking.append(f"\"{key}\" (in a region)")
        elif cfg.get(key) is not None:
            out[key] = _number(cfg, key)
            took += [] if key in ("lam", "mu", "E", "nu") else [key]     # a material pair is said once, below
        elif key in need:
            lacking.append(f"\"{key}\"")
    out["reaction"] = _number(cfg, "reaction") if cfg.get("reaction") is not None else 0.0
    took += ["reaction"] if cfg.get("reaction") is not None else []
    if R is not None:
        out["reaction"] = _per_region("reaction", "reaction")
    if transient:
        out["t0"] = _number(cfg, "t0") if cfg.get("t0") is not None else 0.0
        took += ["t0"] if cfg.get("t0") is not None else []
    for j, field in enumerate(initial_fields):
        fn = initial_data(cfg, field, 1, axes)
        if fn is not None:
            out["initial_" + field] = fn
            out["initial"] = out["initial"] if j else fn
            took.append(f"initial {field}")
        elif "initial" in need:
            lacking.append(f"\"initial\" {{\"{field}\": ...}}")
    for pair in (("lam", "mu"), ("E", "nu")):
        if all(cfg.get(c) is not None for c in pair):
            out.update({c: _number(cfg, c) for c in pair})
            took.append(", ".join(pair))
    if "material" in need and not ("lam" in out or "E" in out):
        lacking.append("\"lam\" and \"mu\" (or \"E\" and \"nu\")")
    comps = [f"source_u{a}" for a in axes]
    if all(cfg.get(c) is not None for c in comps):
        fs = [expression_fn(cfg[c], names, f"\"{c}\"") for c in comps]

        def body_force(*a):
            return tuple(f(*a) for f in fs)
        out["body_force"] = body_force
        took.append(", ".join(comps))
    elif "body_force" in need:
        lacking += [f"\"{c}\"" for c in comps if cfg.get(c) is None]
    if cfg.get("source_T") is not None:
        out["source_T"] = expression_fn(cfg["source_T"], names, "\"source_T\"")
        took.append("source_T")
    elif "source_T" in need:
        lacking.append("\"source_T\"")
    for key in need:
        if key not in _NEED_READ and key not in ("rhoc", "t_end", "beta") + tuple(numbers):
            if cfg.get(key) is None:
                lacking.append(f"\"{key}\"")
            else:
                took.append(key)
    if lacking:
        raise ValueError("states no " + "; no ".join(lacking) + ". This contract holds no value of the problem: each "
                         "datum comes from config.json, under the problem file's key")
    out["said"] = ("SOURCES IN USE: from config.json; the problem's data, from config.json alone: "
                   + (", ".join(took) or "none read") + "".join(f"; {n}" for n in notes))
    return out


# THE TIME INTEGRATOR A SIDE DECLARES, under the name openPASO's checks read ("time_scheme", core.catalogue_inputs):
# a transient contract marches the theta scheme, backward Euler theta = 1, Crank-Nicolson theta = 1/2. "theta" is read
# only where it is stated, and then it must be the scheme's; a scheme the theta march cannot run stops the contract,
# naming the scheme.
THETA_OF_SCHEME = {"backward_euler": 1.0, "crank_nicolson": 0.5}


def declared_theta(cfg, fallback=None):
    """(theta, None) or (None, why): THE THETA OF THE TIME SCHEME config.json declares: "time_scheme" (THETA_OF_SCHEME),
    with "theta", where stated, required to agree; "theta" alone where no scheme is stated; neither: `fallback` (the
    EDIT block's THETA). Why: a scheme the theta march cannot run, a theta that is not the scheme's, or one that is not a
    number in [0, 1]."""
    cfg = cfg if isinstance(cfg, dict) else {}
    scheme, th = cfg.get("time_scheme"), cfg.get("theta")
    if th is not None:
        try:
            th = float(th)
        except (TypeError, ValueError):
            return None, f"its config.json \"theta\" {cfg.get('theta')!r} is not a number"
        if isinstance(cfg.get("theta"), bool) or not 0.0 <= th <= 1.0:
            return None, f"its config.json \"theta\" {cfg.get('theta')!r} is not a number in [0, 1]"
    if scheme in (None, ""):
        return (th if th is not None else fallback), None
    s = str(scheme).strip().lower()
    if s not in THETA_OF_SCHEME:
        return None, (f"its config.json \"time_scheme\" {scheme!r} is not a scheme this contract marches (the theta "
                      f"scheme: " + ", ".join(f"{k} = theta {v:g}" for k, v in THETA_OF_SCHEME.items()) + ")")
    if th is not None and th != THETA_OF_SCHEME[s]:
        return None, (f"its config.json states \"time_scheme\" {scheme!r} (theta {THETA_OF_SCHEME[s]:g}) and \"theta\" "
                      f"{cfg.get('theta')!r}: two integrators")
    return THETA_OF_SCHEME[s], None


FACE_OF = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0), "top": (1, 1), "back": (2, 0), "front": (2, 1)}


def box_pieces(box, gamma=None, digits=None):
    """(outer, on_interface): THE OUTER PIECES OF A BOX SIDE by the problem file's names (PROBLEM_FILE_v1.md section 2:
    left, right (x0, x1), bottom, top (y0, y1)[, back, front (z0, z1)]; FACE_OF gives each its axis and end), less the
    faces its declared interface covers (interface_geometry's return; None, the n = 1 case, covers none): a face whose
    ends and middle (2-D), or whose corners and centre (3-D), lie on a piece of the interface at the coordinate identity
    is interface, not outer boundary; a face the interface covers in part stays an outer piece, as openPASO's boundary
    check keeps it (core.catalogue_inputs.held_boundary)."""
    box = [(float(lo), float(hi)) for lo, hi in box]
    d = len(box)
    tol = coord_tol(digits, max(hi - lo for lo, hi in box), [list(b) for b in box])
    gp = list((gamma or {}).get("pieces") or [])
    outer, on = [], []
    for name, (ax, end) in FACE_OF.items():
        if ax >= d:
            continue
        o = [a for a in range(d) if a != ax]
        pts = []
        for corner in ([(0,), (1,)] if d == 2 else [(0, 0), (1, 0), (1, 1), (0, 1)]):
            q = [0.0] * d
            q[ax] = box[ax][end]
            for a, e in zip(o, corner):
                q[a] = box[a][e]
            pts.append(q)
        mid = [0.0] * d
        mid[ax] = box[ax][end]
        for a in o:
            mid[a] = 0.5 * (box[a][0] + box[a][1])
        pts.append(mid)
        (on if gp and all(any(_on_piece(q, pc, tol) for pc in gp) for q in pts) else outer).append(name)
    return outer, on


def _on_piece(p, pc, tol):
    """True when the point p lies on the interface piece pc (interface_geometry's pieces) within the distance tol."""
    k = pc["kind"]
    if k == "segment":
        (x0, y0), (x1, y1) = pc["p0"], pc["p1"]
        tx, ty = x1 - x0, y1 - y0
        L2 = tx * tx + ty * ty
        s = max(0.0, min(1.0, ((p[0] - x0) * tx + (p[1] - y0) * ty) / L2)) if L2 > 0 else 0.0
        return math.hypot(p[0] - x0 - s * tx, p[1] - y0 - s * ty) <= tol
    if k == "arc":
        (cx, cy), R, dl = pc["c"], float(pc["R"]), float(pc["dl"])
        if abs(math.hypot(p[0] - cx, p[1] - cy) - R) > tol:
            return False
        a = math.atan2(p[1] - cy, p[0] - cx)
        u = (a - pc["t0"]) % (2 * math.pi) if dl >= 0 else (pc["t0"] - a) % (2 * math.pi)
        slack = tol / max(R, tol)
        return u <= abs(dl) + slack or u >= 2 * math.pi - slack
    if k == "rect":
        ax = int(pc["axis"])
        o = [a for a in range(3) if a != ax]
        return abs(p[ax] - float(pc["value"])) <= tol and all(min(r) - tol <= p[a] <= max(r) + tol
                                                             for a, r in zip(o, pc["ranges"]))
    if k == "face":
        V = [tuple(map(float, q)) for q in pc["V"]]
        nx = sum((V[i - 1][1] - V[i][1]) * (V[i - 1][2] + V[i][2]) for i in range(len(V)))
        ny = sum((V[i - 1][2] - V[i][2]) * (V[i - 1][0] + V[i][0]) for i in range(len(V)))
        nz = sum((V[i - 1][0] - V[i][0]) * (V[i - 1][1] + V[i][1]) for i in range(len(V)))
        nn = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nn == 0.0:
            return False
        n = (nx / nn, ny / nn, nz / nn)
        if abs(sum((p[a] - V[0][a]) * n[a] for a in range(3))) > tol:
            return False
        for i in range(len(V)):
            e = [V[(i + 1) % len(V)][a] - V[i][a] for a in range(3)]
            w = [p[a] - V[i][a] for a in range(3)]
            cr = (e[1] * w[2] - e[2] * w[1], e[2] * w[0] - e[0] * w[2], e[0] * w[1] - e[1] * w[0])
            if sum(cr[a] * n[a] for a in range(3)) < -tol * math.sqrt(sum(c * c for c in e)):
                return False
        return True
    return False


def held_faces(outer):
    """The pieces outer_data's map holds, by axis and end ("x0": the plane x = X0, "y1": y = Y1), in its order: the
    names the 3-D contracts' lines read (their DIRICHLET_FACES)."""
    return tuple(f"{'xyz'[FACE_OF[p][0]]}{FACE_OF[p][1]}" for p, g in outer.items() if g is not None)


def outer_at(outer, box, tol, *coords):
    """THE OUTER DATA AT POINTS (outer_data's map, the box's (lo, hi) per axis, the coordinate identity tol, one array
    per axis): a point on a held piece gets that piece's data, a point two held pieces share the later piece's (the
    map's order), every other point 0. On the caller's NumPy arrays (this library imports none)."""
    np = sys.modules["numpy"]
    xs = [np.asarray(c, float) for c in coords]
    v = np.zeros(xs[0].shape)
    for p, g in outer.items():
        if g is not None:
            a, e = FACE_OF[p]
            on = np.abs(xs[a] - box[a][e]) < tol
            v[on] = np.broadcast_to(np.asarray(g(*xs), float), xs[0].shape)[on]
    return v


# ── WHAT A SOLVE HOLDS ON ITS BOUNDARY IS WHAT THE DATA SAY: ONE RULE, with one code and with several ────────────────
# The deal.II programs carry the same rule in C++ after their boundary hole, with this floor and this one label (they
# compare a held interface dof with the partner's trace too, at a scale of its own: the largest finite trace or held
# value compared there). A node is HELD when it lies on a piece that is held, and
# FREE otherwise:
#   an outer piece the outer data hold is held, in its closure (its corners, and an end of the interface on it);
#   a node that lies only on outer pieces the data state natural is free;
#   the interface is held on the Dirichlet role and free on the Neumann role, so that an end of the interface on a
#     natural piece is held on the Dirichlet role and free on the Neumann role;
#   a node inside the domain is free.
# With no interface declared (the n = 1 case) every piece of the boundary is an outer piece: the same rule, n inserted.
# Every served contract whose field is held on outer data config.json states (the deal.II programs aside) hands the
# function the nodes of its own space and what its solve holds at each, read at the earliest place the code shows it
# (the space's free dofs, the condensed set, the conditions' dofs, the fixed nodes, a deck's conditions), and stops with
# the one label OUTER BOUNDARY on the reason it returns.
def _inside_piece(p, pc, tol):
    """True when p lies on the interface piece pc farther than tol from its rim: a segment's or an arc's two ends, the
    edges of a rect or of a face."""
    if not _on_piece(p, pc, tol):
        return False
    if pc["kind"] in ("segment", "arc"):
        return all(math.hypot(p[0] - e[0], p[1] - e[1]) > tol for e in (pc["p0"], pc["p1"]))
    if pc["kind"] == "rect":
        o = [a for a in range(3) if a != int(pc["axis"])]
        return all(min(r) + tol < p[a] < max(r) - tol for a, r in zip(o, pc["ranges"]))
    V = [tuple(map(float, q)) for q in pc["V"]]
    for i in range(len(V)):
        a, b = V[i], V[(i + 1) % len(V)]
        e = [b[c] - a[c] for c in range(3)]
        w = [p[c] - a[c] for c in range(3)]
        L2 = sum(c * c for c in e)
        t = max(0.0, min(1.0, sum(x * y for x, y in zip(w, e)) / L2)) if L2 > 0 else 0.0
        if math.sqrt(sum((w[c] - t * e[c]) ** 2 for c in range(3))) <= tol:
            return False
    return True


def _on_outer_piece(p, name, box, tol, pieces):
    """True when p lies on the outer piece `name` of the box: on that face (FACE_OF) and in the closure of the face
    less the interface. A face the interface covers in part stays an outer piece (box_pieces), and a node between the
    ends of the part it covers is the interface's alone: in 2-D the runs of the interface's segments along the face are
    taken out of it (p stays on the piece when the face goes on from p, to either side, uncovered); in 3-D p is
    taken out when it lies inside an interface piece in the face's plane."""
    a, e = FACE_OF[name]
    if a >= len(box) or abs(p[a] - box[a][e]) > tol:
        return False
    here = [pc for pc in pieces if pc.get("axis") == a and abs(float(pc["value"]) - box[a][e]) <= tol]
    if len(box) == 2:
        o = 1 - a
        runs = [sorted((float(pc["p0"][o]), float(pc["p1"][o]))) for pc in here if pc["kind"] == "segment"]
        return ((p[o] < box[o][1] - tol and not any(lo - tol <= p[o] < hi - tol for lo, hi in runs))
                or (p[o] > box[o][0] + tol and not any(lo + tol < p[o] <= hi + tol for lo, hi in runs)))
    return not any(_inside_piece(p, pc, tol) for pc in here)


def _domain_interior(cfg, box, tol):
    """p -> True when p lies inside the domain config.json declares, farther than tol from its boundary
    (PROBLEM_FILE_v1 section 2): the box; in 2-D the disk (center, radius), which problem_box reads where config.json
    states no box; the union of its "regions" (a box is the union of one). Inside a union of boxes: each of the 2^d
    orthants at p lies, near p, in a box that holds p."""
    cfg = cfg if isinstance(cfg, dict) else {}
    d = len(box)
    regs = cfg.get("regions")
    if not regs and d == 2 and problem_box(cfg, 2)[1].startswith("center"):
        (cx, cy), rad = (float(c) for c in cfg["center"]), float(cfg["radius"])
        return lambda p: math.hypot(p[0] - cx, p[1] - cy) < rad - tol
    boxes = ([tuple((float(r[f"{a}0"]), float(r[f"{a}1"])) for a in "xyz"[:d]) for r in regs] if regs else [box])

    def inside(p):
        for m in range(2 ** d):                     # the orthant: up along the axes whose bit of m is set
            if not any(all((lo - tol <= p[a] and p[a] + tol < hi) if m >> a & 1 else
                           (lo + tol < p[a] and p[a] <= hi + tol) for a, (lo, hi) in enumerate(b)) for b in boxes):
                return False
        return True
    return inside


def _on_curve_chords(points, cfg, box, pieces, tol):
    """p -> True when p lies on a chord between two neighbouring given nodes of a curved piece of the declared boundary:
    the circle of a disk (PROBLEM_FILE_v1 section 2) or an arc of the interface. A mesh's own boundary on a curve is
    the chords between its nodes there, so a node on such a chord (an edge node of a degree-2 space) lies inside the
    declared curve by the chord's height and is a node of the mesh's boundary. Two nodes on the curve are neighbours
    when no other given node lies on it between them and they are less than half a turn apart."""
    cfg = cfg if isinstance(cfg, dict) else {}
    curves = [(pc["c"], float(pc["R"]), pc) for pc in pieces if pc["kind"] == "arc"] if len(box) == 2 else []
    if len(box) == 2 and not cfg.get("regions") and problem_box(cfg, 2)[1].startswith("center"):
        curves.append(([float(c) for c in cfg["center"]], float(cfg["radius"]), None))
    rows = []                    # per curve: its centre, how a point's angle is read along it, the nodes on it in order
    for (cx, cy), R, pc in curves:
        t0, sgn = (0.0, 1.0) if pc is None else (float(pc["t0"]), 1.0 if float(pc["dl"]) >= 0 else -1.0)
        cut = 2 * math.pi if pc is None else math.pi + abs(float(pc["dl"])) / 2    # an open arc: a turn starts behind it

        def along(q, cx=cx, cy=cy, t0=t0, sgn=sgn, cut=cut):
            u = sgn * (math.atan2(q[1] - cy, q[0] - cx) - t0) % (2 * math.pi)
            return u - 2 * math.pi if u > cut else u
        on = sorted((along(q), float(q[0]), float(q[1])) for q in points
                    if (abs(math.hypot(q[0] - cx, q[1] - cy) - R) <= tol if pc is None else _on_piece(q, pc, tol)))
        if len(on) > 1:
            rows.append((along, on, pc is None))

    def on_chord(p):
        for along, on, closed in rows:
            u = along(p)
            k = bisect.bisect_left(on, (u,))
            if not closed and not 0 < k < len(on):
                continue
            (ua, xa, ya), (ub, xb, yb) = on[k - 1], on[k % len(on)]
            if (ub - ua) % (2 * math.pi) >= math.pi:
                continue
            tx, ty = xb - xa, yb - ya
            L2 = tx * tx + ty * ty
            s = max(0.0, min(1.0, ((p[0] - xa) * tx + (p[1] - ya) * ty) / L2)) if L2 > 0 else 0.0
            if math.hypot(p[0] - xa - s * tx, p[1] - ya - s * ty) <= tol:
                return True
        return False
    return on_chord


def held_trace(values, points, outer, box, tol, gamma=None):
    """THE TRACE A DIRICHLET SIDE IMPOSES, THE OUTER DATA WHERE THEY HOLD: `values`, the partner's trace at the side's
    interface nodes `points` (on a coupling's first iteration the first guess), with the value at a node that lies on
    an outer piece the outer data hold (an end of the interface on a held edge) replaced by that piece's data there,
    at every iteration (`outer`: outer_data's map). The outer data are the problem's, the partner's trace only its
    current iterate. A list, one entry per node (a vector's as the list of its components)."""
    pieces = list((gamma or {}).get("pieces") or [])
    out = []
    for v, q in zip(values, points):
        p = [float(c) for c in q][:len(box)]
        on = [g for e, g in outer.items() if g is not None and _on_outer_piece(p, e, box, tol, pieces)]
        if on:
            w = on[0](*p)
            v = [float(c) for c in w] if hasattr(w, "__len__") else float(w)
        out.append(v)
    return out


def held_boundary_reason(points, held, outer, box, tol, gamma=None, dirichlet=False, values=None, cfg=None,
                         unknowns=(), rel=None):
    """'' when a solve holds exactly what the data say, else THE REASON, one sentence: the first node that is not as
    the data say (its point, what the solve does there, the piece or pieces it lies on with what the outer data say of
    each, and the rule), and how many there are of each kind. The one rule stated above, judged at every node given:

      points   the nodes of the side's space, [x, y] or [x, y, z] each (a degree-2 space's edge, face and cell nodes
               too: every node is judged, corners and interface ends by the closure);
      held     per node, True where the solve holds its unknown; for a vector field one flag per component. An edge
               held in one component only cannot be stated in the problem file's form (outer_data refuses a null
               component before the solve), so the rule for a vector field is: every component at a node follows the
               node's piece;
      outer    outer_data's map of the side's outer pieces, {piece: its data's function, or None where natural};
      box      the side's box, ((x0, x1), (y0, y1)[, (z0, z1)]): a node lies on a piece when its coordinate is the
               face's within `tol`, the coordinate identity (coord_tol), the only number read here;
      gamma    interface_geometry's return (None: the n = 1 case, every piece of the boundary an outer piece);
      dirichlet  the side's role on that interface;
      cfg      the side's config.json, for a domain that is not its box (a disk, or regions): inside it is told from
               the declared form, and a node on a piece of its boundary the outer data do not name (the disk's
               circle, an inner corner of a union) is not judged. A node of the mesh's boundary is never inside the
               domain: on a curved piece (the disk's circle, an arc of the interface) the mesh's boundary is the
               chords between its neighbouring nodes on the curve, and a node on such a chord is not judged either;
      unknowns the components' names in the reason (("ux", "uy")).

    values (optional): per node, the value the solve holds there (per component for a vector field; None where it
    holds none or it is not known). Held values are imposed values: at a node held on an outer piece, off the
    interface or an end of it on the Neumann role, the value is the data of a held piece the node lies on, to the
    floating-point zero `rel` (REL_FLOOR; a deck's values are printed, and take coord_rel of the print digits) of the
    largest of those data and values that are finite. A held value that is not finite is not the datum, and is named
    as such. An end of the interface on a held piece carries, on the Dirichlet role, the outer data or the partner's
    trace, and is not compared."""
    box = [(float(lo), float(hi)) for lo, hi in box]
    d = len(box)
    pieces = list((gamma or {}).get("pieces") or [])
    rel = _REL_FLOOR if rel is None else float(rel)
    inside, chords = _domain_interior(cfg, box, tol), None
    word, role = ("edge" if d == 2 else "face"), ("Dirichlet" if dirichlet else "Neumann")
    bad, cmp = [], []            # (row, component, where, rule, state, its pieces): not as the data say; values to compare
    judged = {}                  # per piece that decides a node: how many unknowns it decides, as they are or not
    for i, q in enumerate(points):
        p = [float(c) for c in q][:d]
        on = [pc for pc in pieces if _on_piece(p, pc, tol)]
        if not on and not any(_components(held[i])) and all(lo + tol < c < hi - tol for c, (lo, hi) in zip(p, box)):
            continue            # free, off the interface and off every face of the box: as the rule says, wherever it is
        names = [e for e in outer if _on_outer_piece(p, e, box, tol, pieces)]
        holds = [e for e in names if outer[e] is not None]
        tag = {e: f"{e} ({'held' if outer[e] is not None else 'natural'})" for e in names}
        said = f"the outer {word}{'s' if len(names) > 1 else ''} " + " and ".join(tag.values())
        if on and (names or (len(on) == 1 and not _inside_piece(p, on[0], tol))):
            if not names and not dirichlet:
                continue        # an end on a piece of the boundary the outer data do not name: not judged
            where = "is an end of the interface" + (f", on {said}" if names else "")
            want = bool(holds) or bool(dirichlet)
            rule = (f"an end of the interface on {'an' if d == 2 else 'a'} {word} the outer data hold is held" if holds
                    else f"on the {role} role a node on the interface is held, at the partner's trace" if dirichlet
                    else f"on the {role} role an end of the interface that lies only on {word}s the outer data state "
                         f"natural is free")
            by = [tag[e] for e in holds] or (["the interface"] if dirichlet else list(tag.values()) + ["the interface"])
        elif on:
            where, want, by = "lies on the interface between its ends", bool(dirichlet), ["the interface"]
            rule = (f"on the {role} role a node on the interface is held, at the partner's trace" if dirichlet else
                    f"on the {role} role a node on the interface between its ends is free, the partner's flux being "
                    f"a load")
        elif names:
            where, want, by = f"lies on {said}", bool(holds), [tag[e] for e in holds] or list(tag.values())
            rule = (f"a node on {'an' if d == 2 else 'a'} {word} the outer data hold is held" if holds else
                    f"a node that lies only on {word}s the outer data state natural is free")
        elif inside(p):
            chords = chords or _on_curve_chords(points, cfg, box, pieces, tol)
            if chords(p):
                continue        # a node of the mesh's boundary on a curved piece, which no outer datum names: not judged
            where, want, rule, by = "lies inside the domain", False, "a node inside the domain is free", [""]
        else:
            continue            # on a piece of the boundary the outer data do not name: not judged
        for j, f in enumerate(_components(held[i])):
            for b in by:
                judged[b] = judged.get(b, 0) + 1
            if bool(f) != want:
                bad.append((i, j, where, rule, "held" if f else "free", by))
            elif f and holds and values is not None and values[i] is not None and not (on and dirichlet):
                v = _components(values[i])[j]
                if v is not None:
                    cmp.append((i, j, where, float(v), [float(_components(outer[e](*p))[j]) for e in holds],
                                [tag[e] for e in holds]))
    if cmp:
        size = max((abs(x) for _i, _j, _w, v, g, _b in cmp for x in (v, *g) if math.isfinite(x)), default=0.0)
        for i, j, where, v, g, by in cmp:
            near = min((abs(v - c) for c in g if math.isfinite(c)), default=math.inf)
            if not (math.isfinite(v) and near <= rel * size):
                fmt = ".6g" if all(format(v, ".6g") != format(c, ".6g") for c in g) else ".17g"
                bad.append((i, j, where, f"a node on {'an' if d == 2 else 'a'} {word} the outer data hold is held at "
                                         f"the outer data there "
                                         f"({' or '.join(dict.fromkeys(format(c, fmt) for c in g))})",
                            f"held at {format(v, fmt)}" + ("" if math.isfinite(v) else " (not a finite value)"),
                            by))
    if not bad:
        return ""
    bad.sort(key=lambda b: b[:2])
    i, j, where, rule, state, _by = bad[0]
    vector = any(len(_components(h)) > 1 for h in held)
    at = "(" + ", ".join(f"{float(c):g}" for c in list(points[i])[:d]) + ")"
    who = (f"the unknown {unknowns[j] if j < len(unknowns) else f'of component {j + 1}'} at the node {at}" if vector
           else f"the node at {at}")
    what = "unknown" if vector else "node"
    if len(bad) == 1:
        return f"{who} is {state} and {where}; {rule} (the one {what} that is not as the data say)"
    count, of = {}, {}           # per piece that decides a node: how many are free, held, or held at another value
    for _i, _j, _w, _r, s, by in bad:
        for b in by:
            k = (("held at a value that is not finite" if s.endswith("(not a finite value)") else "held at another value")
                 if s.startswith("held at ") else s) + (f" on {b}" if b else " inside the domain")
            count[k] = count.get(k, 0) + 1
            of[k] = judged.get(b, 0) if s == "free" and b.endswith(" (held)") else None
    # WHERE EVERY UNKNOWN A HELD PIECE DECIDES IS FREE, THE COUNT SAYS SO ("all 45 free on left (held)"); every other
    # count reads as it did. Measured: a deck that held no node of three held edges was told "45 free on left (held)",
    # 45 being every node of the edge in its three layers, and the run read it as some nodes missed
    return (f"{who} is {state} and {where}; {rule} (the first of {len(bad)} {what}s that are not as the data say: "
            + ", ".join(f"{'all ' if n == of[k] else ''}{n} {k}" for k, n in count.items()) + ")")


def _components(v):
    """One node's entry as its components: a number or a flag alone, or the components of a vector field's."""
    return list(v) if hasattr(v, "__len__") and getattr(v, "ndim", 1) else [v]


def febio_held_nodes(text):
    """(coords, held): THE NODES A FEBio DECK'S BOUNDARY CONDITIONS HOLD, read from the deck's own text (febio_spec 4).
    coords: {node id: (x, y, z)} of its <Nodes>. held: {node id: the set of the dofs "x", "y", "z" a <bc> of its
    <Boundary> holds there}: a bc of type "zero displacement" holds the dofs it marks 1 (<x_dof>1</x_dof>), one of
    type "prescribed displacement" its <dof>, each on the nodes of its node_set (<NodeSet name="..">, its ids as text
    or as <n id=".."/> items). What a deck code's solve holds is read from its deck (4C: fourc_held_nodes below),
    as a Python code's is read from its space or its conditions."""
    import re
    import xml.etree.ElementTree as ET
    root = ET.fromstring(text)
    coords = {int(n.get("id")): tuple(float(c) for c in n.text.split(","))
              for nodes in root.iter("Nodes") for n in nodes.iter("node") if n.get("id") and n.text}
    sets = {s.get("name"): ([int(v) for v in re.split(r"[,\s]+", (s.text or "").strip()) if v]
                            or [int(c.get("id")) for c in s if c.get("id")]) for s in root.iter("NodeSet")}
    held = {}
    for bc in root.iter("bc"):
        kind = (bc.get("type") or "").strip().lower()
        if kind == "zero displacement":
            dofs = [a for a in "xyz" if (bc.findtext(f"{a}_dof") or "0").strip() not in ("", "0")]
        elif kind == "prescribed displacement":
            dofs = [(bc.findtext("dof") or "").strip().lower()[:1]]
        else:
            continue
        for n in sets.get(bc.get("node_set"), []):
            held.setdefault(n, set()).update(d for d in dofs if d)
    return coords, held


def fourc_held_nodes(text, families=("",)):
    """(coords, held): THE NODES A 4C DECK'S DIRICHLET CONDITIONS HOLD, read from the deck's own text as 4C reads it.
    coords: {node id: (x, y, z)} of its NODE COORDS. held: {node id: [per dof, True where a condition holds it]}:
    an entry of a section DESIGN <POINT|LINE|SURF|VOL> [<family>] DIRICH CONDITIONS, for the `families` asked ("" the
    plain section, "TRANSPORT", "THERMO", ...), reaches the nodes the topology section of its kind lists for its E
    ("NODE <n> DLINE <e>"), and holds each dof its ONOFF marks other than 0 (an entry with no ONOFF: one dof). An E
    no topology line defines reaches no node (4C drops such a condition). Regular expressions only: no YAML reader is
    needed in the interpreter that runs a participant."""
    import re
    head = re.compile(r"^([A-Z][A-Z0-9 _/.:-]*?):\s*$")
    topo_word = {"POINT": ("DNODE",), "LINE": ("DLINE",), "SURF": ("DSURFACE", "DSURF"), "VOL": ("DVOL",)}
    sections, name = {}, None
    for ln in text.splitlines():
        m = head.match(ln)
        if m:
            name = m.group(1)
            sections.setdefault(name, [])
        elif name is not None:
            sections[name].append(ln)
    coords = {int(n): (float(x), float(y), float(z)) for n, x, y, z in re.findall(
        r"NODE\s+(\d+)\s+COORD\s+(\S+)\s+(\S+)\s+([^\s\"']+)", "\n".join(sections.get("NODE COORDS", [])))}
    topo = {}
    for sec, lines in sections.items():
        if sec.endswith("-NODE TOPOLOGY"):
            for n, word, e in re.findall(r"NODE\s+(\d+)\s+(DNODE|DLINE|DSURFACE|DSURF|DVOL)\s+(\d+)", "\n".join(lines)):
                topo.setdefault((word, int(e)), set()).add(int(n))
    held = {}
    for sec, lines in sections.items():
        m = re.fullmatch(r"DESIGN (POINT|LINE|SURF|VOL)(?: ([A-Z]+))? DIRICH CONDITIONS", sec)
        if not m or (m.group(2) or "") not in families:
            continue
        dash = [ln for ln in lines if ln.lstrip().startswith("- ") or ln.strip() == "-"]
        if not dash:
            continue
        k = min(len(ln) - len(ln.lstrip()) for ln in dash)                 # the entries' own indent
        entries, cur = [], None
        for ln in lines:
            if ln.strip() and len(ln) - len(ln.lstrip()) == k and ln.lstrip().startswith("-"):
                cur = [ln]
                entries.append(cur)
            elif cur is not None:
                cur.append(ln)
        for en in entries:
            body = "\n".join(en)
            e = re.search(r"\bE:\s*(\d+)", body)
            if not e:
                continue
            flow = re.search(r"\bONOFF:\s*\[([^\]]*)\]", body)
            if flow:
                toks = [x for x in re.split(r"[\s,]+", flow.group(1)) if x]
            else:                                                          # a block list under the key
                toks, after = [], False
                for ln in en:
                    if re.search(r"\bONOFF:\s*$", ln):
                        after = True
                    elif after and re.match(r"^\s*-\s*\S+\s*$", ln) and len(ln) - len(ln.lstrip()) > k:
                        toks.append(ln.split("-", 1)[1].strip())
                    elif after:
                        break
            try:
                flags = [float(x) != 0.0 for x in toks] or [True]
            except ValueError:
                flags = [True]
            for word in topo_word[m.group(1)]:
                for n in topo.get((word, int(e.group(1))), ()):
                    old = held.get(n, [])
                    held[n] = [(old[j] if j < len(old) else False) or (flags[j] if j < len(flags) else False)
                               for j in range(max(len(old), len(flags)))]
    return coords, held


def number_format(digits=None):
    """THE PRINTING OF A HANDED-IN FILE (field_level<k>.csv, interface_level<k>.csv): one number as text with the
    significant digits the side declares (config.json "print_digits", coupling_knowledge 3c: the significant digits its
    files print numbers with), or 17 -- full precision, what openPASO's checks assume where none is declared -- when it
    declares none. Every number of such a file is printed so, the coordinates too: openPASO's checks read the digits a
    file prints against the declaration. exports.json is not a handed-in file and keeps full precision."""
    if digits in (None, ""):
        d = 17
    else:
        why = print_digits_why(digits)
        if why:
            raise ValueError(f"config.json {why}")
        d = int(digits)
    spec = f".{d - 1}e"
    return lambda v: format(float(v), spec)


def print_digits_why(digits):
    """'' where config.json's "print_digits" can print a handed-in file (absent, or a positive whole number of
    significant digits), else why it cannot: number_format's rule, which problem_data reads before the solve."""
    if digits in (None, ""):
        return ""
    try:
        d = int(digits)
    except (TypeError, ValueError):
        d = 0
    if isinstance(digits, bool) or d < 1 or float(digits) != d:
        return f"\"print_digits\" {digits!r} is not a positive whole number of significant digits"
    return ""


_FACES = (("left", 0, 0), ("right", 0, 1), ("bottom", 1, 0), ("top", 1, 1), ("back", 2, 0), ("front", 2, 1))


def _axis_value(points, tol):
    """(axis, value) when every point has one coordinate the same to `tol` (a piece in a coordinate line or plane
    x_axis = value), else (None, None)."""
    for a in range(len(points[0])):
        vals = [float(q[a]) for q in points]
        if max(vals) - min(vals) <= tol:
            return a, sum(vals) / len(vals)
    return None, None


def interface_geometry(cfg, dim=None):
    """THE INTERFACE A SIDE DECLARES, in one normalised form, read from its config.json as openPASO's checks read it
    (core.catalogue_inputs._gamma_pieces, restated: this library is standard-library only): "interface" in the format
    of "boundary" (tools.boundary_omega.domain_of_boundary, its 2-D chains open), else the shorthand "interface_legs"
    (2-D legs [axis, position, from, to], or [[x0, y0], [x1, y1]]), else "iface" (a face of the side's box x0, x1, y0,
    y1[, z0, z1]: left, right, bottom, top, back, front; or a coordinate with "iface_axis"). Where several are
    declared, the one the checks take is returned (the same order), and they must describe the same interface, as the
    checks require (pieces that continue one line or circle joined, flat pieces in one plane sharing two corners
    grouped, at the coordinate identity of config.json's print_digits); otherwise the declaration is refused. None
    when none is declared: the n = 1 case (interface_declared, NO_INTERFACE).

    Returns {"dim": 2 | 3, "source": the key read, "pieces": [piece, ...]}, each piece one of
        {"kind": "segment", "p0": (x, y), "p1": (x, y), "length": L}
        {"kind": "arc", "c": (cx, cy), "R": R, "t0": t0, "dl": dl, "p0": (x, y), "p1": (x, y), "length": R |dl|}
            (centre, radius, start angle, signed turn angle: counterclockwise positive)
        {"kind": "face", "V": ((x, y, z), ...), "area": A}      (a planar convex face, its corners in order)
        {"kind": "rect", "ranges": ((lo, hi), (lo, hi)), "area": A}   (a face of the 3-D box, "iface")
    and, on every piece that lies in a coordinate line or plane x_axis = value (a box face, an axis-parallel leg or
    face), "axis" (0, 1, 2 for x, y, z) and "value". Pieces of no positive length are left out, as the checks leave
    them. `dim`: the side's dimension where config.json does not settle it (default: 3 when it states z0 and z1).
    Raises ValueError with the reason when the declaration cannot be read, or when two forms describe different
    interfaces."""
    if not interface_declared(cfg):
        return None
    digits = cfg.get("print_digits")
    forms = []
    if cfg.get("interface") not in (None, "", [], {}):
        forms.append({"source": "interface", **_geometry_of_boundary(cfg["interface"], digits)})
    legs = cfg.get("interface_legs")
    if isinstance(legs, list) and legs:
        forms.append({"dim": 2, "source": "interface_legs", "pieces": _pieces_of_legs(legs, digits)})
    if str(cfg.get("iface") or "").strip():
        forms.append(_geometry_of_iface(cfg, dim, digits))
    if len(forms) > 1:
        tol = _pieces_tol([pc for g in forms for pc in g["pieces"]], digits)
        for g in forms[1:]:
            diff = _pieces_difference(forms[0]["pieces"], g["pieces"], tol)
            if diff:
                raise ValueError(f"its config.json states \"{forms[0]['source']}\" and \"{g['source']}\", and they "
                                 f"describe different interfaces ({diff}): one declaration of Gamma, in either form")
    return forms[0]


def _segment(p0, p1, digits=None, tol=None):
    """A straight piece from p0 to p1 (None when it has no positive length at the coordinate identity), with "axis" and
    "value" where it is parallel to a coordinate axis."""
    if tol is None:
        tol = coord_tol(digits, max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])), [p0, p1])
    if max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) <= tol:
        return None
    pc = {"kind": "segment", "p0": (float(p0[0]), float(p0[1])), "p1": (float(p1[0]), float(p1[1])),
          "length": math.hypot(p1[0] - p0[0], p1[1] - p0[1])}
    ax, val = _axis_value([p0, p1], tol)
    return dict(pc, axis=ax, value=val) if ax is not None else pc


def _pieces_of_legs(legs, digits):
    ends = []
    for leg in legs:
        try:
            if isinstance(leg, (list, tuple)) and len(leg) == 4 and str(leg[0]).lower() in ("x", "y"):
                pos, a, b = float(leg[1]), float(leg[2]), float(leg[3])
                ends.append(((pos, a), (pos, b)) if str(leg[0]).lower() == "x" else ((a, pos), (b, pos)))
            else:
                (x0, y0, *_r0), (x1, y1, *_r1) = leg
                ends.append(((float(x0), float(y0)), (float(x1), float(y1))))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"its config.json interface_legs are not legs [axis, position, from, to] ({exc})")
    pts = [q for e in ends for q in e]
    ext = max(max(q[a] for q in pts) - min(q[a] for q in pts) for a in (0, 1))
    tol = coord_tol(digits, ext or 1.0, pts)
    return [pc for pc in (_segment(p0, p1, tol=tol) for p0, p1 in ends) if pc]


def _geometry_of_iface(cfg, dim, digits):
    d = int(dim) if dim else (3 if "z0" in cfg and "z1" in cfg else 2)
    try:
        box = [(float(cfg["x0"]), float(cfg["x1"])), (float(cfg["y0"]), float(cfg["y1"]))]
        if d == 3:
            box.append((float(cfg["z0"]), float(cfg["z1"])))
    except (KeyError, TypeError, ValueError):
        raise ValueError("its config.json iface names a face of its box, and it states no box "
                         "(x0, x1, y0, y1[, z0, z1])")
    ext = max(hi - lo for lo, hi in box)
    tol = coord_tol(digits, ext or 1.0, [list(b) for b in box])
    iface = str(cfg.get("iface")).strip().lower()
    names = {nm: (ax, end) for nm, ax, end in _FACES if ax < d}
    if iface in names:
        ax, end = names[iface]
    else:
        axis = str(cfg.get("iface_axis") or "").strip().lower()[:1]
        try:
            val = float(iface)
        except ValueError:
            raise ValueError(f"its config.json iface {iface!r} is no face of its box and no coordinate")
        if axis not in ("x", "y", "z")[:d]:
            raise ValueError("its config.json iface gives a coordinate without iface_axis (x, y or z)")
        ax = "xyz".index(axis)
        hits = [end for end in (0, 1) if abs(val - box[ax][end]) <= tol]
        if not hits:
            raise ValueError(f"its config.json iface {axis} = {val:g} is no face of its box")
        end = hits[0]
    val = float(box[ax][end])
    if d == 2:
        p0, p1 = [0.0, 0.0], [0.0, 0.0]
        p0[ax] = p1[ax] = val
        p0[1 - ax], p1[1 - ax] = box[1 - ax]
        pc = _segment(tuple(p0), tuple(p1), tol=tol)
        return {"dim": 2, "source": "iface", "pieces": [dict(pc, axis=ax, value=val)] if pc else []}
    ranges = tuple(tuple(box[a]) for a in range(3) if a != ax)
    area = (ranges[0][1] - ranges[0][0]) * (ranges[1][1] - ranges[1][0])
    return {"dim": 3, "source": "iface", "pieces": [{"kind": "rect", "axis": ax, "value": val, "ranges": ranges,
                                                      "area": abs(area)}]}


def _geometry_of_boundary(decl, digits=None):
    """{"dim", "pieces"} of config.json "interface" in the format of "boundary" (tools.boundary_omega.
    domain_of_boundary with its chains open, restated): 2-D, a list of chains (or one chain), each a list of vertices
    [x, y] in order, an item {"center": [cx, cy], "ccw": true|false} between two vertices making the piece between them
    the circular arc about that centre; 3-D, {"vertices": [[x, y, z], ...], "faces": [[i, j, k, ...], ...]}, each face
    a planar convex polygon of vertex indices."""
    try:
        if isinstance(decl, dict):
            return {"dim": 3, "pieces": _faces_of(decl, digits)}
        nested = bool(decl) and isinstance(decl[0], list) and bool(decl[0]) and not isinstance(decl[0][0], (int, float))
        pieces = []
        for chain in (decl if nested else [decl]):
            verts, arcs = [], {}
            for item in chain:
                if isinstance(item, dict):
                    if not verts or len(verts) - 1 in arcs:
                        raise ValueError("its config.json interface cannot be read: an arc item must follow a vertex")
                    arcs[len(verts) - 1] = ((float(item["center"][0]), float(item["center"][1])), bool(item["ccw"]))
                else:
                    verts.append((float(item[0]), float(item[1])))
            if len(verts) < 2:
                raise ValueError("its config.json interface cannot be read: a chain of the interface needs at least "
                                 "two vertices")
            if len(verts) - 1 in arcs:
                raise ValueError("its config.json interface cannot be read: an arc item must lie between two vertices "
                                 "of the chain")
            span = max((max(v[a] for v in verts) - min(v[a] for v in verts) for a in (0, 1)), default=0.0)
            tol = coord_tol(digits, span or 1.0, verts + [c for c, _ccw in arcs.values()])
            for i in range(len(verts) - 1):
                p, q = verts[i], verts[i + 1]
                if max(abs(p[0] - q[0]), abs(p[1] - q[1])) <= tol:
                    continue
                if i not in arcs:
                    pc = _segment(p, q, tol=tol)
                    if pc:
                        pieces.append(pc)
                    continue
                (cx, cy), ccw = arcs[i]
                R, Rq = math.hypot(p[0] - cx, p[1] - cy), math.hypot(q[0] - cx, q[1] - cy)
                if abs(R - Rq) > tol:
                    raise ValueError(f"its config.json interface cannot be read: the arc from {p} to {q} has its ends "
                                     f"at different distances from its centre")
                t1, t2 = math.atan2(p[1] - cy, p[0] - cx), math.atan2(q[1] - cy, q[0] - cx)
                dl = (t2 - t1) % (2 * math.pi) if ccw else -((t1 - t2) % (2 * math.pi))
                pieces.append({"kind": "arc", "c": (cx, cy), "R": R, "t0": t1, "dl": dl, "p0": p, "p1": q,
                               "length": R * abs(dl)})
        if not pieces:
            raise ValueError("its config.json interface cannot be read: a chain of the interface has no piece of "
                             "positive length")
        return {"dim": 2, "pieces": pieces}
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"its config.json interface cannot be read ({type(exc).__name__})")


def _faces_of(decl, digits):
    V = [tuple(float(c) for c in v) for v in decl["vertices"]]
    F = [tuple(int(i) for i in f) for f in decl["faces"]]
    ext = max(max(v[a] for v in V) - min(v[a] for v in V) for a in range(3))
    tol = coord_tol(digits, ext or 1.0, V)
    pieces = []
    for f in F:
        if len(f) < 3:
            raise ValueError(f"its config.json interface cannot be read: face {list(f)} has fewer than three vertices")
        P = [V[i] for i in f]
        # Newell's normal (its length twice the area); planarity and convexity as the checks' reader has them
        nx = sum((P[i - 1][1] - P[i][1]) * (P[i - 1][2] + P[i][2]) for i in range(len(P)))
        ny = sum((P[i - 1][2] - P[i][2]) * (P[i - 1][0] + P[i][0]) for i in range(len(P)))
        nz = sum((P[i - 1][0] - P[i][0]) * (P[i - 1][1] + P[i][1]) for i in range(len(P)))
        nn = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nn == 0.0:
            raise ValueError(f"its config.json interface cannot be read: face {list(f)} is not planar")
        n = (nx / nn, ny / nn, nz / nn)
        cen = tuple(sum(q[a] for q in P) / len(P) for a in range(3))
        if max(abs(sum((q[a] - cen[a]) * n[a] for a in range(3))) for q in P) > tol:
            raise ValueError(f"its config.json interface cannot be read: face {list(f)} is not planar")
        for i in range(len(P)):
            u = [P[(i + 1) % len(P)][a] - P[i][a] for a in range(3)]
            w = [P[(i + 2) % len(P)][a] - P[(i + 1) % len(P)][a] for a in range(3)]
            cr = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
            if sum(cr[a] * n[a] for a in range(3)) < -tol * ext:
                raise ValueError(f"its config.json interface cannot be read: face {list(f)} is not convex")
        pc = {"kind": "face", "V": tuple(P), "area": 0.5 * nn}
        ax, val = _axis_value(P, tol)
        pieces.append(dict(pc, axis=ax, value=val) if ax is not None else pc)
    return pieces


def _piece_said(pc):
    """A piece in words, for a refusal: its kind and its ends or corners."""
    if pc["kind"] in ("segment", "arc"):
        return f"{pc['kind']} {tuple(pc['p0'])} to {tuple(pc['p1'])}"
    if pc["kind"] == "face":
        return "face with corners " + ", ".join(str(tuple(q)) for q in pc["V"])
    return f"rect {'xyz'[pc['axis']]} = {pc['value']} over {tuple(tuple(r) for r in pc['ranges'])}"


def _box_said(box):
    return " x ".join(f"[{float(lo)!r}, {float(hi)!r}]" for lo, hi in box)


def box_edge(geometry, box, digits=None, axes=(0, 1)):
    """(axis, value): THE ONE WHOLE EDGE OF ITS BOX a 2-D contract couples on, from the interface its config.json
    declares (interface_geometry's return). It holds when the declaration is exactly one segment on the coordinate line
    x_axis = value with `axis` among the `axes` the contract serves (0: a line x = value), `value` one of the box's own
    bounds, and its run spanning the box along the line, all at the coordinate identity coord_tol(digits, the box's
    largest extent, its corners) (digits: config.json's print_digits). The value returned is the BOX'S OWN BOUND (x0 or
    x1, y0 or y1), not the declared number. Otherwise ValueError("INTERFACE: this contract couples on one whole edge of
    its box ...; config.json declares <each piece>")."""
    box = [(float(lo), float(hi)) for lo, hi in box][:2]
    tol = coord_tol(digits, max(hi - lo for lo, hi in box), [list(b) for b in box])
    pieces = list((geometry or {}).get("pieces") or [])
    if len(pieces) == 1 and pieces[0]["kind"] == "segment" and pieces[0].get("axis") in tuple(axes):
        pc = pieces[0]
        a, o = int(pc["axis"]), 1 - int(pc["axis"])
        ends = [b for b in box[a] if abs(float(pc["value"]) - b) <= tol]
        run = sorted((float(pc["p0"][o]), float(pc["p1"][o])))
        if ends and abs(run[0] - box[o][0]) <= tol and abs(run[1] - box[o][1]) <= tol:
            return a, ends[0]
    raise ValueError(f"INTERFACE: this contract couples on one whole edge of its box {_box_said(box)}"
                     + ("" if tuple(axes) == (0, 1) else f" (a line {' or '.join('xyz'[a] + ' = value' for a in axes)})")
                     + "; config.json declares " + ("; ".join(_piece_said(pc) for pc in pieces) or "no piece"))


def box_face(geometry, box, digits=None):
    """(axis, value): THE ONE WHOLE FACE OF ITS 3-D BOX a contract couples on, from the interface its config.json
    declares (interface_geometry's return): exactly one "rect" piece, or one "face" piece in a coordinate plane with the
    four corners of its ranges, whose plane x_axis = value is one of the box's own bounds and whose ranges are the box's
    two other ranges, all at the coordinate identity coord_tol(digits, the box's largest extent, its corners). The value
    returned is the BOX'S OWN BOUND. Otherwise ValueError("INTERFACE: this contract couples on one whole face of its
    box ...; config.json declares <each piece>")."""
    box = [(float(lo), float(hi)) for lo, hi in box][:3]
    tol = coord_tol(digits, max(hi - lo for lo, hi in box), [list(b) for b in box])
    pieces = list((geometry or {}).get("pieces") or [])
    if len(box) == 3 and len(pieces) == 1 and pieces[0]["kind"] in ("rect", "face") and pieces[0].get("axis") is not None:
        pc = pieces[0]
        a = int(pc["axis"])
        others = [x for x in range(3) if x != a]
        if pc["kind"] == "rect":
            ranges = [sorted(map(float, r)) for r in pc["ranges"]]
            rect = True
        else:
            V = [tuple(map(float, q)) for q in pc["V"]]
            ranges = [sorted((min(q[x] for q in V), max(q[x] for q in V))) for x in others]
            rect = len(V) == 4 and all(any(abs(q[others[0]] - u) <= tol and abs(q[others[1]] - w) <= tol for q in V)
                                       for u in ranges[0] for w in ranges[1])
        ends = [b for b in box[a] if abs(float(pc["value"]) - b) <= tol]
        if rect and ends and all(abs(r[0] - box[x][0]) <= tol and abs(r[1] - box[x][1]) <= tol
                                 for r, x in zip(ranges, others)):
            return a, ends[0]
    raise ValueError(f"INTERFACE: this contract couples on one whole face of its box {_box_said(box)}; config.json "
                     "declares " + ("; ".join(_piece_said(pc) for pc in pieces) or "no piece"))


def _corners_of(pc):
    """The key points of a piece: a segment's or an arc's ends, a face's corners, a box face's four corners."""
    if pc["kind"] in ("segment", "arc"):
        return [tuple(pc["p0"]), tuple(pc["p1"])]
    if pc["kind"] == "face":
        return [tuple(q) for q in pc["V"]]
    b, c = [x for x in range(3) if x != pc["axis"]]
    out = []
    for u, w in ((0, 0), (1, 0), (1, 1), (0, 1)):
        q = [0.0, 0.0, 0.0]
        q[pc["axis"]], q[b], q[c] = pc["value"], pc["ranges"][0][u], pc["ranges"][1][w]
        out.append(tuple(q))
    return out


def _pieces_tol(pieces, digits):
    pts = [q for pc in pieces for q in _corners_of(pc)]
    if not pts:
        return coord_tol(digits, 1.0)
    ext = max(max(q[a] for q in pts) - min(q[a] for q in pts) for a in range(len(pts[0])))
    return coord_tol(digits, ext or 1.0, pts)


def _pieces_difference(A, B, tol):
    """'' when two declarations describe the same interface at the coordinate identity `tol` (the checks' rule,
    core.catalogue_inputs._gamma_difference: pieces that continue one line or circle joined, flat pieces in one plane
    sharing two corners grouped; each piece of one has a piece of the other of its kind with the same ends, corners
    or arc), else a short account of the first piece that has no counterpart."""
    JA, JB = _joined(A, tol), _joined(B, tol)

    def close(p, q):
        return max(abs(float(x) - float(y)) for x, y in zip(p, q)) <= tol

    def same(p, q):
        if p[0] != q[0]:
            return False
        if p[0] == "arc":
            return close(p[1][2], q[1][2]) and abs(p[1][3] - q[1][3]) <= tol and \
                all(any(close(e, f) for f in q[1][:2]) for e in p[1][:2])
        return all(any(close(e, f) for f in q[1]) for e in p[1]) and all(any(close(e, f) for f in p[1]) for e in q[1])
    for X, Y, wx in ((JA, JB, "the first"), (JB, JA, "the second")):
        for p in X:
            if not any(same(p, q) for q in Y):
                return (f"{wx} has a {'segment' if p[0] == 'line' else p[0]} through "
                        + ", ".join("(" + ", ".join(f"{float(c):.6g}" for c in pt) + ")" for pt in p[1][:2])
                        + " that the other does not")
    if len(JA) != len(JB):
        return f"one has {len(JA)} pieces, the other {len(JB)}"
    return ""


def _joined(pieces, tol):
    """Signatures of the pieces with those that continue one smooth curve joined (core.interface_refinement.join_smooth,
    restated): ("line", [p0, p1]), ("arc", [p0, p1, c, R]) or ("flat", [corners])."""
    lines = [[tuple(pc["p0"]), tuple(pc["p1"])] for pc in pieces if pc["kind"] == "segment"]
    arcs = [[tuple(pc["p0"]), tuple(pc["p1"]), tuple(pc["c"]), float(pc["R"]), float(pc["dl"])]
            for pc in pieces if pc["kind"] == "arc"]
    flats = [_corners_of(pc) for pc in pieces if pc["kind"] in ("face", "rect")]

    def close(p, q):
        return max(abs(float(x) - float(y)) for x, y in zip(p, q)) <= tol
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                for a in (lines[i], lines[i][::-1]):
                    for b in (lines[j], lines[j][::-1]):
                        if not close(a[1], b[0]):
                            continue
                        p0, m, p1 = a[0], a[1], b[1]
                        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                        if L == 0.0:
                            continue
                        t = ((p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L)
                        off = abs((m[0] - p0[0]) * t[1] - (m[1] - p0[1]) * t[0])
                        if off > tol or (m[0] - p0[0]) * (p1[0] - m[0]) + (m[1] - p0[1]) * (p1[1] - m[1]) <= 0.0:
                            continue                       # not one straight line beyond the shared end
                        lines[i] = [p0, p1]
                        del lines[j]
                        changed = True
                        break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
        if changed:
            continue
        for i in range(len(arcs)):
            for j in range(i + 1, len(arcs)):
                A_, B_ = arcs[i], arcs[j]
                if not (close(A_[2], B_[2]) and abs(A_[3] - B_[3]) <= tol):
                    continue
                for a in (A_, [A_[1], A_[0], A_[2], A_[3], -A_[4]]):
                    for b in (B_, [B_[1], B_[0], B_[2], B_[3], -B_[4]]):
                        if not close(a[1], b[0]) or (a[4] > 0) != (b[4] > 0) or \
                                abs(a[4] + b[4]) > 2.0 * math.pi + tol / a[3]:
                            continue                       # turning back, or more than the whole circle
                        arcs[i] = [a[0], b[1], a[2], a[3], a[4] + b[4]]
                        del arcs[j]
                        changed = True
                        break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
    # flat pieces in one plane that share two corners are one group (their corners together)
    groups = [list(f) for f in flats]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                shared = sum(1 for e in groups[i] if any(close(e, f) for f in groups[j]))
                if shared >= 2 and _coplanar(groups[i] + groups[j], tol):
                    groups[i] = groups[i] + [f for f in groups[j] if not any(close(f, e) for e in groups[i])]
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return ([("line", ln) for ln in lines] + [("arc", [a[0], a[1], a[2], a[3]]) for a in arcs]
            + [("flat", g) for g in groups])


def _coplanar(P, tol):
    """Whether 3-D points lie in one plane to tol (the plane through the first point and two that span one)."""
    p0 = P[0]
    for i in range(1, len(P)):
        for j in range(i + 1, len(P)):
            u = [P[i][a] - p0[a] for a in range(3)]
            w = [P[j][a] - p0[a] for a in range(3)]
            n = (u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0])
            nn = math.sqrt(sum(c * c for c in n))
            scale = max(math.sqrt(sum(c * c for c in u)), math.sqrt(sum(c * c for c in w)))
            if scale > 0.0 and nn > tol * scale:            # u and w span a plane: |u x w| beyond the identity
                n = [c / nn for c in n]
                return all(abs(sum((q[a] - p0[a]) * n[a] for a in range(3))) <= tol for q in P)
    return True


def interface_points(p0, p1, n=None, facet_nodes=None):
    """Points along the straight interface from p0 to p1: n cell midpoints, or (n None) the nodes `facet_nodes`
    lists on it (every node of the side's own interface cells), each once, ordered along the interface."""
    p0, p1 = (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))
    if n:
        n = int(n)
        return [(p0[0] + (i + 0.5) * (p1[0] - p0[0]) / n, p0[1] + (i + 0.5) * (p1[1] - p0[1]) / n) for i in range(n)]
    if not facet_nodes:
        raise ValueError("interface_points: give n (a count of cell midpoints) or the interface nodes")
    tx, ty = p1[0] - p0[0], p1[1] - p0[1]
    L2 = tx * tx + ty * ty
    s = sorted((((float(x) - p0[0]) * tx + (float(y) - p0[1]) * ty) / L2, (float(x), float(y))) for x, y in facet_nodes)
    pts = []
    _ti = coord_tol(None, math.sqrt(L2), [p0, p1]) / math.sqrt(L2)     # the identity along the line, in its units
    for t, q in s:                                     # one node per coordinate identity along the line
        if not pts or t - pts[-1][0] > _ti:
            pts.append((t, q))
    return [q for _t, q in pts]


INTERFACE_POINTS_FORM = ("\"interface_points\" states the interface points your task prescribes (not the "
                         "interface's ends), the same at every level, in one of two forms: the list of them, each "
                         "[x, y] ([x, y, z] in 3-D), written in config.json as that list; or the name of a CSV file "
                         "beside config.json whose columns x, y(, z) hold them, one row per point (further columns "
                         "are not read: the file \"interface_weights\" names may be that file, and the points and "
                         "their weights are matched by the coordinate identity); null: the interface file holds "
                         "this side's own interface nodes, which change with every level")


def _points_file(name, dim, folder):
    """The points of the CSV file `name` beside config.json (in `folder`): its columns x, y(, z), one row per point,
    further columns (a weight w) not read. ValueError naming the form and what the file is where it cannot be read as
    that (INTERFACE_POINTS_FORM)."""
    import csv
    import os
    said = f"{name!r}"
    if not name.strip() or os.path.basename(name) != name:
        raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, no name of a file beside config.json")
    try:
        with open(os.path.join(folder, name), newline="") as fh:
            rows = [r for r in csv.reader(fh) if r and any(c.strip() for c in r)]
    except (OSError, UnicodeError, csv.Error):       # absent, no text (measured: a codec's error left as itself), no CSV
        raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, the name of a file that cannot be read beside "
                         f"config.json")
    head = [h.strip().lower() for h in rows[0]] if rows else []
    axes = ("x", "y", "z")[:dim]
    if not all(head.count(a_) == 1 for a_ in axes):
        raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, a file whose header ({', '.join(rows[0]) if rows else 'none'})"
                         f" does not name the columns {', '.join(axes)}")
    idx = [head.index(a_) for a_ in axes]
    pts = []
    for r in rows[1:]:
        try:
            q = tuple(float(r[i]) for i in idx)
        except (ValueError, IndexError):
            q = None
        if q is None or not all(math.isfinite(c) for c in q):
            raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, a file with a row that is not {dim} numbers "
                             f"under {', '.join(axes)}: {','.join(r)[:60]}")
        pts.append(q)
    if not pts:
        raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, a file that lists no point")
    return pts


def _declared_points_why(cfg, pts, dim):
    """'' or why the points `pts` config.json declares for the interface file are not this side's interface points, in
    either form of the declaration: a point that does not lie on the interface the same config.json declares
    (interface_geometry's pieces, _on_piece, at the coordinate identity of its print_digits, _pieces_tol), or a point
    listed twice at that identity (the precondition of the files of point values, asked before the solve). Measured
    until then: a side that named the file of its solution points was accepted, a writer of the library dropped every
    point off the interface and wrote a header and no row, and a contract with a writer of its own wrote them all. With
    no interface declared (the n = 1 case) there is no interface file and nothing is asked; an interface declaration
    that cannot be read is refused where it is read."""
    if not interface_declared(cfg) or not pts:
        return ""
    try:
        pieces = (interface_geometry(cfg, dim) or {}).get("pieces") or []
    except ValueError:
        return ""
    if not pieces or len(pts[0]) != len(_corners_of(pieces[0])[0]):
        return ""
    tol = _pieces_tol(pieces, cfg.get("print_digits"))

    def said(q):
        return "(" + ", ".join(f"{c:.12g}" for c in q) + ")"
    off = [q for q in pts if not any(_on_piece(q, pc, tol) for pc in pieces)]
    if off:
        return (f"{len(off)} of its {len(pts)} points do not lie on the interface this config.json declares, the "
                f"first {said(off[0])}: the interface file holds this side's trace and flux at points of its "
                f"interface")
    seen = {}
    for i, q in enumerate(pts):
        key = tuple(int(math.floor(c / tol)) for c in q) if tol > 0 else q
        near = [key] if tol <= 0 else [tuple(k + d for k, d in zip(key, ds))
                                       for ds in _offsets(len(key))]
        for nb in near:
            j = seen.get(nb)
            if j is not None and max(abs(a - b) for a, b in zip(q, pts[j])) <= tol:
                return (f"its points {j + 1} and {i + 1} are one point, {said(q)}, at the coordinate identity: each "
                        f"interface point is listed once")
        seen.setdefault(key, i)
    return ""


def _offsets(d):
    """Every offset of -1, 0, 1 in d coordinates (a cell of a lattice and its neighbours)."""
    out = [()]
    for _ in range(d):
        out = [o + (s,) for o in out for s in (-1, 0, 1)]
    return out


def declared_interface_points(cfg, dim=2, folder="."):
    """THE POINTS config.json PRESCRIBES FOR THE INTERFACE FILE, the one reader (measured: a file name, a label, a
    count or a number as text in "interface_points" stopped the served writers with a bare
    "invalid literal for int()", and a count was read as cell midpoints, a form no word named): a list of points of
    `dim` numbers each, or the name of a CSV file beside config.json (in `folder`, the folder the contract runs in)
    whose columns x, y(, z) hold them -> [(x, y[, z]), ...]; left out, null or an empty list -> None (the side's own
    interface nodes). Any other value is a ValueError naming the form (INTERFACE_POINTS_FORM) and the value
    (problem_data's rule: a datum config.json states in a form that cannot be read is a ValueError naming it); a count
    is never read as points.

    THE FILE'S NAME IS THE FORM THE WEIGHTS OF THE SAME POINTS ARE DECLARED IN ("interface_weights": the name of a CSV
    file; the weights of a side's files of point values likewise): one form for one kind of datum. Only the columns
    x, y(, z) are read, so the weights' own file may be named; the points and their weights are matched by the
    coordinate identity where the files are judged, and a point the weights' file does not hold is said there as a
    failed lookup. The inline list stays a form: it is what the writers read before."""
    spec = (cfg or {}).get("interface_points")
    if spec is None or (isinstance(spec, (list, tuple)) and len(spec) == 0):
        return None

    def _num(c):
        return isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(float(c))
    pts = None
    if isinstance(spec, (list, tuple)) and all(isinstance(q, (list, tuple)) and len(q) == dim
                                               and all(_num(c) for c in q) for q in spec):
        pts = [tuple(float(c) for c in q) for q in spec]
    elif isinstance(spec, str) and spec.strip().lower().endswith(".csv"):
        pts = _points_file(spec.strip(), dim, folder)
    if pts is not None:
        why = _declared_points_why(cfg, pts, dim)
        if why:
            raise ValueError(f"\"interface_points\": {why}")
        return pts
    said = f"{spec!r}"
    said = said[:120] + ("..." if len(said) > 120 else "")
    kind = ("the name of a file that is no CSV file" if isinstance(spec, str) and "." in spec else
            "a text" if isinstance(spec, str) else
            "a count" if isinstance(spec, int) and not isinstance(spec, bool) else
            f"a list whose entries are not {dim} numbers each" if isinstance(spec, (list, tuple)) else
            f"a {type(spec).__name__}")
    raise ValueError(f"{INTERFACE_POINTS_FORM}; it is {said}, {kind}")


_OWN_POINTS_SAID = []


def say_own_points(n):
    """ONE CONSOLE LINE, AT THE FIRST USE IN THIS PROCESS OF THE SIDE'S OWN INTERFACE NODES IN PLACE OF POINTS
    config.json prescribes (left out, null or an empty list: declared_interface_points), with their number. Measured:
    both sides of a coupled run declared "interface_points": null; each level's interface file held that
    level's own nodes (13, 25, 49), and the first word of it came from the hand-in audit, 1791 s into the run, after
    the ladder had converged without one."""
    if not _OWN_POINTS_SAID:
        _OWN_POINTS_SAID.append(n)
        print(f"openpaso_interface: config.json \"interface_points\" is left out, null or empty, so the interface file "
              f"written here holds this side's own interface nodes: {n} of them, a number that follows this side's "
              f"mesh and so changes with every level that refines it.", flush=True)


def points_from_config(cfg, p0, p1, facet_nodes=None):
    """The points config.json prescribes ("interface_points", in either of its two forms: declared_interface_points); else the
    side's own interface nodes `facet_nodes` (every node of its interface cells), said once (say_own_points)."""
    pts = declared_interface_points(cfg, 2)
    if pts is not None:
        return pts
    own = interface_points(p0, p1, None, facet_nodes)
    say_own_points(len(own))
    return own


# ── THE DECLARED CELLS: each cell's nodes in VTK order ────────────────────────────────────────────────────────────
#
# A cell is the list of its node indices in VTK's node order (the parametric coordinates of vtkCell, restated here
# from openPASO's tools.interface_stats.REFERENCE_NODES: this library is standard-library only). Its type follows
# from its node count, its degree and its dimension m: a side's own cells have the dimension of its nodes (2-D:
# 3 P1 triangle, 6 P2 triangle, 4 Q1 quadrilateral, 9 Q2 quadrilateral; 3-D: 4 P1 tetrahedron, 10 P2 tetrahedron,
# 8 Q1 hexahedron, 27 Q2 hexahedron); interface cells one dimension less (2 or 3 nodes on a line, 3/6/4/9 on a face).
# A code's own node order is put into VTK order by `vtk_permutation` from the reference coordinates its element
# defines; nothing is read from the node positions.
_REF = {
    (0, 1): ((),),
    (1, 2): ((0.0,), (1.0,)),
    (1, 3): ((0.0,), (1.0,), (0.5,)),
    (2, 3): ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    (2, 6): ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
    (2, 4): ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    (2, 9): ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.0), (1.0, 0.5), (0.5, 1.0), (0.0, 0.5),
             (0.5, 0.5)),
    (3, 4): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    (3, 10): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.5, 0.0, 0.0), (0.5, 0.5, 0.0),
              (0.0, 0.5, 0.0), (0.0, 0.0, 0.5), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)),
    (3, 8): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
             (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)),
    (3, 27): ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
              (1.0, 1.0, 1.0), (0.0, 1.0, 1.0), (0.5, 0.0, 0.0), (1.0, 0.5, 0.0), (0.5, 1.0, 0.0), (0.0, 0.5, 0.0),
              (0.5, 0.0, 1.0), (1.0, 0.5, 1.0), (0.5, 1.0, 1.0), (0.0, 0.5, 1.0), (0.0, 0.0, 0.5), (1.0, 0.0, 0.5),
              (1.0, 1.0, 0.5), (0.0, 1.0, 0.5), (0.0, 0.5, 0.5), (1.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 1.0, 0.5),
              (0.5, 0.5, 0.0), (0.5, 0.5, 1.0), (0.5, 0.5, 0.5)),
}
_DEG = {(0, 1): None, (1, 2): 1, (1, 3): 2, (2, 3): 1, (2, 6): 2, (2, 4): 1, (2, 9): 2, (3, 4): 1, (3, 10): 2,
        (3, 8): 1, (3, 27): 2}
_SIMPLEX = {(2, 3), (2, 6), (3, 4), (3, 10)}
_VERTICES = {(0, 1): 1, (1, 2): 2, (1, 3): 2, (2, 3): 3, (2, 6): 3, (2, 4): 4, (2, 9): 4, (3, 4): 4, (3, 10): 4,
             (3, 8): 8, (3, 27): 8}          # VTK lists a cell's vertices first


def cell_key(m, n, degree):
    """The type (m, n) of a cell of n nodes, dimension m and Lagrange `degree`; ValueError naming what does not fit.
    Degree 0 (P0, a field constant on each cell, one value per cell): the cell lists the vertices of its linear cell
    (its geometry: [end0, end1] on a line, a triangle or a quadrilateral on a face)."""
    key = (int(m), int(n))
    if key not in _REF:
        raise ValueError(f"no cell of {n} nodes in dimension {m} is read (VTK order: 2-D 3/6/4/9 nodes, 3-D "
                         f"4/10/8/27, a line 2/3)")
    k = _DEG[key]
    if degree is not None and not isinstance(degree, bool) and int(degree) == 0:
        if k not in (None, 1):
            raise ValueError(f"a degree-0 cell lists the vertices of its linear cell; {n} nodes in dimension {m} "
                             f"are a cell of degree {k}")
        return key
    if k is not None and (degree is None or int(degree) != k):
        raise ValueError(f"a cell of {n} nodes in dimension {m} is of degree {k}, not the declared degree {degree}")
    return key


def vtk_permutation(ref_nodes):
    """[p_a]: VTK node a is the code's node p_a. `ref_nodes`: the reference coordinates of the code's cell nodes in
    its own order, in [0, 1]^m (as its element defines them; a code whose reference cell is [-1, 1]^m maps r to
    (r + 1) / 2 first). The coordinates are matched exactly (they are the element's rational node positions)."""
    pts = [tuple(float(c) for c in p) for p in ref_nodes]
    key = (len(pts[0]) if pts and pts[0] else 0, len(pts))
    if key not in _REF:
        raise ValueError(f"no VTK cell of {len(pts)} nodes in dimension {key[0]}")
    perm = []
    for r in _REF[key]:
        hit = [i for i, p in enumerate(pts) if all(abs(a - b) <= _REL_FLOOR for a, b in zip(p, r))]
        if len(hit) != 1:
            raise ValueError(f"the code's reference nodes hold the VTK node {r} {len(hit)} times")
        perm.append(hit[0])
    return perm


def lattice_cells(counts, degree, index, simplices=False):
    """The VTK-ordered cells of a structured lattice of cells: `counts` the cells per axis ((n,), (nx, ny) or
    (nx, ny, nz)), `degree` k, `index(i[, j[, l]])` the row of lattice node (i[, j[, l]]), i = 0..k nx along x (the
    nodes of degree k are the lattice points). Lines, quadrilaterals / hexahedra, or (simplices, 2-D) each square cut
    along its diagonal from its (0, 0) to its (1, 1) corner."""
    k = int(degree)
    m = len(counts)
    key = cell_key(m, (k + 1) * (k + 2) // 2 if simplices else (k + 1) ** m, k)
    ref = _REF[key]
    out = []
    ranges = [range(int(c)) for c in counts]

    def cells_at(base):
        if not simplices:
            return [[index(*[base[d] * k + int(round(r[d] * k)) for d in range(m)]) for r in ref]]
        if m != 2:
            raise ValueError("lattice_cells: simplices are cut in 2-D only")
        lower = [index(base[0] * k + int(round((r[0] + r[1]) * k)), base[1] * k + int(round(r[1] * k)))
                 for r in ref]      # (0,0), (1,0), (1,1)
        upper = [index(base[0] * k + int(round(r[0] * k)), base[1] * k + int(round((r[0] + r[1]) * k)))
                 for r in ref]      # (0,0), (1,1), (0,1)
        return [lower, upper]
    if m == 1:
        for i in ranges[0]:
            out += cells_at((i,))
    elif m == 2:
        for j in ranges[1]:
            for i in ranges[0]:
                out += cells_at((i, j))
    else:
        for l in ranges[2]:
            for j in ranges[1]:
                for i in ranges[0]:
                    out += cells_at((i, j, l))
    return out


def write_cells(path, cells, degree):
    """Write a level's cells file (cells_level<k>.json beside field_level<k>.csv): {"degree": k, "cells": [[...]]},
    each cell its node indices into the dump's data rows (0 the first row after the header), in VTK order."""
    import json
    with open(path, "w") as fh:
        json.dump({"degree": int(degree), "cells": [[int(i) for i in c] for c in cells]}, fh)


def _lag1(t, k):
    """Values and derivatives of the 1-D Lagrange basis on the nodes j/k, j = 0..k, at t."""
    nodes = [j / k for j in range(k + 1)]
    vals, ders = [], []
    for j in range(k + 1):
        others = [nodes[l] for l in range(k + 1) if l != j]
        den = 1.0
        for o in others:
            den *= nodes[j] - o
        v = 1.0
        for o in others:
            v *= t - o
        d = 0.0
        for a in range(len(others)):
            p = 1.0
            for b in range(len(others)):
                if b != a:
                    p *= t - others[b]
            d += p
        vals.append(v / den)
        ders.append(d / den)
    return vals, ders


def _shape(key, r):
    """([phi_a], [[dphi_a/dr_d]]) of cell type `key` at reference point r, in VTK node order."""
    m, n = key
    if m == 0:
        return [1.0], [[]]
    k = _DEG[key]
    ref = _REF[key]
    if key in _SIMPLEX:
        lam = [1.0 - sum(r)] + list(r)
        dlam = [[-1.0] * m] + [[1.0 if d == e else 0.0 for d in range(m)] for e in range(m)]
        phi, dphi = [], []
        for a in range(n):
            alpha = [int(round(k * (1.0 - sum(ref[a]))))] + [int(round(k * c)) for c in ref[a]]
            facs, dfacs = [], []
            for i in range(m + 1):
                for l in range(alpha[i]):
                    facs.append((k * lam[i] - l) / (l + 1))
                    dfacs.append([k / (l + 1) * g for g in dlam[i]])
            v = 1.0
            for f in facs:
                v *= f
            g = [0.0] * m
            for f in range(len(facs)):
                p = 1.0
                for h in range(len(facs)):
                    if h != f:
                        p *= facs[h]
                g = [g[d] + p * dfacs[f][d] for d in range(m)]
            phi.append(v)
            dphi.append(g)
        return phi, dphi
    one = [_lag1(r[d], k) for d in range(m)]
    phi, dphi = [], []
    for a in range(n):
        idx = [int(round(c * k)) for c in ref[a]]
        f = [one[d][0][idx[d]] for d in range(m)]
        df = [one[d][1][idx[d]] for d in range(m)]
        v = 1.0
        for x in f:
            v *= x
        g = []
        for d in range(m):
            p = df[d]
            for e in range(m):
                if e != d:
                    p *= f[e]
            g.append(p)
        phi.append(v)
        dphi.append(g)
    return phi, dphi


def _solve(A, b):
    """x with A x = b for a small square A (Gaussian elimination with partial pivoting)."""
    n = len(b)
    M = [list(map(float, A[i])) + [float(b[i])] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        if M[p][c] == 0.0:
            raise ZeroDivisionError("a degenerate cell (its isoparametric map has a zero Jacobian)")
        M[c], M[p] = M[p], M[c]
        for i in range(c + 1, n):
            f = M[i][c] / M[c][c]
            for j in range(c, n + 1):
                M[i][j] -= f * M[c][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (M[i][n] - sum(M[i][j] * x[j] for j in range(i + 1, n))) / M[i][i]
    return x


class _Cell:
    """One declared cell: its node indices in VTK order, its type, its isoparametric map."""

    def __init__(self, idx, X, key):
        self.idx = list(idx)
        self.key = key
        self.P = [X[i] for i in self.idx]
        d = len(self.P[0])
        self.box = [(min(p[c] for p in self.P), max(p[c] for p in self.P)) for c in range(d)]
        self.diam = max(hi - lo for lo, hi in self.box) or 1.0
        nv = _VERTICES[key]
        self.centroid = tuple(sum(p[c] for p in self.P[:nv]) / nv for c in range(d))
        self.r0 = tuple(sum(r[c] for r in _REF[key]) / len(_REF[key]) for c in range(key[0]))

    def map(self, r):
        phi, dphi = _shape(self.key, r)
        d, m = len(self.P[0]), self.key[0]
        x = [sum(phi[a] * self.P[a][c] for a in range(len(phi))) for c in range(d)]
        J = [[sum(dphi[a][e] * self.P[a][c] for a in range(len(phi))) for e in range(m)] for c in range(d)]
        return x, J, phi, dphi

    def to_ref(self, p):
        """The reference point of p (Newton on the isoparametric map, until its correction is at the coordinate
        identity or stops falling). The coordinate identity is a length, coord_tol(None, the cell's size, p); in reference
        units it is that length through the inverse Jacobian (its row-sum norm), so on a cell much longer than wide
        the short side sets it (with the long side, a node of a 0.00125 x 0.25 cell was refused by 1e-13)."""
        r = list(self.r0)
        ident = coord_tol(None, self.diam, [p])
        last, tol = None, ident
        # at most p + 1 steps (p the bits of a double's significand): Newton converges quadratically to a regular
        # preimage and at rate 1/2 to a double one, so a step that at least halves reaches the identity within p + 1
        # steps; a step that is not a number, or does not fall, ends it, and contains() then decides
        for _step in range(sys.float_info.mant_dig + 1):
            x, J, _phi, _dphi = self.map(r)
            n = len(p)
            inv = [_solve(J, [1.0 if i == j else 0.0 for i in range(n)]) for j in range(n)]   # J^-1, by columns
            tol = ident * max(sum(abs(inv[j][i]) for j in range(n)) for i in range(n))
            dr = _solve(J, [p[c] - x[c] for c in range(len(p))])
            if not all(abs(v) < float("inf") for v in dr):      # inf or NaN: no preimage is approached
                return [float("nan")] * len(r), tol
            r = [r[c] + dr[c] for c in range(len(r))]
            size = max(abs(v) for v in dr)
            if size <= tol or (last is not None and size >= last):
                return r, tol
            last = size
        return r, tol

    def contains(self, r, tol):
        if self.key in _SIMPLEX:
            return min(r) >= -tol and sum(r) <= 1.0 + tol
        return all(-tol <= c <= 1.0 + tol for c in r)


class OwnElements:
    """The side's own mesh: nodes [(x, y)] or [(x, y, z)], cells [[node indices in VTK order]] of Lagrange `degree`
    (their type from the node count, the degree and the nodes' dimension)."""

    def __init__(self, nodes, cells, degree):
        self.X = [tuple(float(c) for c in p) for p in nodes]
        d = len(self.X[0])
        self.degree = int(degree)
        if self.degree == 0:
            raise ValueError("a degree-0 field is one value per cell, not a nodal field: it has no shape functions "
                             "to evaluate (it is carried by the L2 projection, apply_trace)")
        self.cells = [_Cell(list(map(int, c)), self.X, cell_key(d, len(c), degree)) for c in cells]
        lo = [min(c.box[e][0] for c in self.cells) for e in range(d)]
        hi = [max(c.box[e][1] for c in self.cells) for e in range(d)]
        nb = max(1, int(round(len(self.cells) ** (1.0 / d))))          # a bucket grid over the cells' boxes
        self._lo, self._nb = lo, nb
        self._w = [((hi[e] - lo[e]) or 1.0) / nb for e in range(d)]
        self._b = {}
        for ci, c in enumerate(self.cells):
            pad = coord_tol(None, c.diam, c.box)
            rng = [range(self._bi(c.box[e][0] - pad, e), self._bi(c.box[e][1] + pad, e) + 1) for e in range(d)]
            keys = [()]
            for e in range(d):
                keys = [k + (i,) for k in keys for i in rng[e]]
            for k in keys:
                self._b.setdefault(k, []).append(ci)

    def _bi(self, v, e):
        return min(self._nb - 1, max(0, int((v - self._lo[e]) / self._w[e])))

    def locate(self, p):
        """(cell, reference point) of an own cell containing p; ValueError when none does."""
        p = tuple(float(c) for c in p)
        for ci in self._b.get(tuple(self._bi(p[e], e) for e in range(len(p))), ()):
            cell = self.cells[ci]
            pad = coord_tol(None, cell.diam, [p])
            if not all(cell.box[e][0] - pad <= p[e] <= cell.box[e][1] + pad for e in range(len(p))):
                continue
            r, tol = cell.to_ref(p)
            if cell.contains(r, tol):
                return cell, r
        raise ValueError("no cell of this side contains the point (" + ", ".join(f"{c:.6g}" for c in p) + ")")

    def evaluate(self, values, p):
        """([value per component], [(du/dx, du/dy[, du/dz]) per component]) of the nodal field `values` (numbers, or
        rows of components) at p, from an own cell containing p (its own shape functions)."""
        cell, r = self.locate(p)
        _x, J, phi, dphi = cell.map(r)
        d = len(p)
        # physical gradients: dphi/dx = J^-T dphi/dr
        JT = [[J[c][e] for c in range(d)] for e in range(d)]
        grads = [_solve(JT, dphi[a]) for a in range(len(phi))]
        rows = [values[i] for i in cell.idx]
        rows = [tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else (float(v),) for v in rows]
        nc = len(rows[0])
        val = [sum(phi[a] * rows[a][c] for a in range(len(phi))) for c in range(nc)]
        grad = [tuple(sum(grads[a][e] * rows[a][c] for a in range(len(phi))) for e in range(d)) for c in range(nc)]
        return val, grad

    def value_and_gradient(self, values, p):
        """The 2-D reading of evaluate: (value per component, [(du/dx, du/dy) per component])."""
        return self.evaluate(values, p)

    def vertices(self):
        """The indices of the cells' vertices (VTK lists them first in each cell)."""
        out = set()
        for c in self.cells:
            out.update(c.idx[:_VERTICES[c.key]])
        return out

    def boundary_nodes(self):
        """The indices of the nodes on the boundary of the own cells' union: every node of a facet that one own cell
        alone has (a facet two cells share is inside)."""
        count = {}
        for c in self.cells:
            for loc in _facet_local(c.key):
                tag = tuple(sorted(c.idx[i] for i in loc))
                count[tag] = count.get(tag, 0) + 1
        return {i for tag, n in count.items() if n == 1 for i in tag}

    def facets(self, on):
        """The faces of the own cells whose every node satisfies on(node index) (e.g. lies on the interface), each
        once, as node index lists in VTK order of the facet type (a line [end, end, mid], a quadrilateral or triangle
        face): the cells of the side's own interface."""
        seen, out = set(), []
        for c in self.cells:
            for loc in _facet_local(c.key):
                nodes = [c.idx[i] for i in loc]
                if all(on(i) for i in nodes):
                    tag = tuple(sorted(nodes))
                    if tag not in seen:
                        seen.add(tag)
                        out.append(nodes)
        return out

    def _cell_data(self, c, k, source, reaction):
        """(K as a d x d list, c, the source at the cell's nodes) of one own cell: a number or a matrix as given; a
        callable k or reaction (a datum per region: Regional) read at the cell's centroid, the region the cell lies
        in; a callable source read at the cell's own nodes with the region decided at its centroid (`where`); else
        the source's value at each node (one per node, by node index)."""
        d = len(self.X[0])
        self._uncut(c, k, source, reaction)
        kc = k(*c.centroid) if callable(k) else k
        K = [[float(kc) if a == b else 0.0 for b in range(d)] for a in range(d)] if not hasattr(kc, "__len__") else \
            [[float(v) for v in row] for row in kc]
        cc = float(reaction(*c.centroid) if callable(reaction) else (reaction or 0.0))
        if callable(source):
            fc = [float(source(*self.X[i], where=c.centroid) if getattr(source, "regional", False)
                        else source(*self.X[i])) for i in c.idx]
        else:
            fc = [float(source[i]) for i in c.idx]
        return K, cc, fc

    def _uncut(self, c, *data):
        """A CELL A REGION BOUNDARY CUTS STOPS HERE: a datum stated per region
        (Regional) is read in each cell from the region its centroid lies in (_cell_data), and openPASO's weak-form
        check reads it at each quadrature point, each point deciding its own region (pde_consistency.datum_at, the same
        first-box rule); the two agree exactly when no region's face crosses the cell. Where one of the cell's own
        quadrature points (its (degree + 2)-point Gauss rule, _cell_rule) lies in another region than its centroid,
        the cell's data would be one region's on the part beyond the face, silently: ValueError naming the cell and
        the two regions. The catalogue's prescribed meshes put every region's face on mesh lines, and no cell of
        theirs is cut."""
        regs = [x for x in data if callable(x) and getattr(x, "regional", False) and hasattr(x, "region_of")]
        if not regs:
            return
        R = regs[0]
        home = R.region_of(*c.centroid)
        for _w, x, _J, _phi, _dphi in _cell_rule(c):
            here = R.region_of(*x)
            if here != home:
                raise ValueError(
                    f"a cell of the side's mesh crosses a face of its regions: the cell of nodes {list(c.idx)} lies in "
                    f"region {home} (config.json \"regions\", in the declared order from 0) at its centroid ("
                    + ", ".join(f"{float(v):.9g}" for v in c.centroid) + f") and in region {here} at its quadrature "
                    f"point (" + ", ".join(f"{float(v):.9g}" for v in x) + "): its k, reaction and source are read "
                    f"at the centroid, so the part beyond the face would take region {home}'s data. Mesh the side so "
                    f"that every region's face lies on cell faces (no cell crossing it), then run again.")

    def residual(self, values, k, source, reaction=0.0):
        """{node: r_i}: the residual r = A u_h - b of -div(K grad u) + c u = f on the own cells, r_i = sum over cells
        of int (K grad u_h) . grad phi_i + c u_h phi_i - f_h phi_i, u_h the nodal field `values`, f_h the nodal
        interpolant of the source `source` (its values, one per node; or a function of the point, read at each cell's
        own nodes), K `k` (a number or a d x d list) and c `reaction` (a number, 0 where the equation has none); a k,
        reaction or source stated per region (a callable, Regional) is read in each cell from the region the cell lies
        in, by its centroid (_cell_data); by the (degree + 2)-point Gauss rule of each cell (tensor on quadrilaterals
        and hexahedra, the conical product on simplices). At a node of the interface no boundary condition applies,
        f = -r is int q phi_i ds of its outward flux q."""
        d = len(self.X[0])
        r = {}
        for c in self.cells:
            K, cc, fc = self._cell_data(c, k, source, reaction)
            for w, x, J, phi, dphi in _cell_rule(c):
                JT = [[J[a][b] for a in range(d)] for b in range(d)]
                grads = [_solve(JT, dphi[a]) for a in range(len(phi))]
                gu = [sum(grads[a][e] * float(values[i]) for a, i in enumerate(c.idx)) for e in range(d)]
                Kg = [sum(K[e][f] * gu[f] for f in range(d)) for e in range(d)]
                fh = sum(phi[a] * fc[a] for a in range(len(phi)))
                uh = sum(phi[a] * float(values[i]) for a, i in enumerate(c.idx)) if cc else 0.0
                for a, i in enumerate(c.idx):
                    r[i] = r.get(i, 0.0) + w * (sum(Kg[e] * grads[a][e] for e in range(d)) + (cc * uh - fh) * phi[a])
        return r

    def residual_scale(self, values, k, source, rows=None, reaction=0.0):
        """{node: (sum over cells of |A_c||u_c| + |b_c|)_i}: THE ONE ZERO SCALE of a residual assembled as element
        sums, r = A u_h - b = sum over cells c of (A_c u_c - b_c), on the cells, coefficient K,
        source interpolant f_h and Gauss rule `residual` uses: each cell's matrix A_c (int (K grad phi_j) . grad
        phi_i on c) and load b_c (int f_h phi_i on c) taken entry by entry, then summed over the cells. A computed
        sum of n terms carries at most gamma_(n-1) times the sum of its terms' magnitudes (Higham 2002, eq. 3.5). A
        residual is read as zero when |r_i| <= REL_FLOOR x scale_i, scale_i = (sum_c |A_c||u_c| + |b_c|)_i: the form
        of Higham's eq. 3.5 with the stated convention REL_FLOOR (this library's floating-point zero) in place of
        gamma_n, not the bound itself. For rows of more than about 90 terms REL_FLOOR is the smaller (gamma_n is
        about n x 1.1e-16; a vertex row of a 3-D Q2 mesh sums 8 cells x 27 entries), so the test can miss the defect
        it looks for (a rounding-level residual reads as non-zero), and it never stops a recovery of a load above
        rounding level. (`residual` itself sums the cells' integrands at their Gauss points; the scale counts each
        cell's product, not each Gauss point's term.)
        The element-sum form is at least (|A||u| + |b|)_i of the assembled A and b, and
        it is the one scale for every code that computes its residual as element sums. `rows`: the nodes wanted
        (every node when None); only the cells holding one of them are integrated. With a reaction c, A_c holds its
        mass term int c phi_j phi_i too; a datum per region is read as `residual` reads it (_cell_data)."""
        d = len(self.X[0])
        want = None if rows is None else {int(i) for i in rows}
        out = {}
        for c in self.cells:
            if want is not None and not want.intersection(c.idx):
                continue
            K, cc, fc = self._cell_data(c, k, source, reaction)
            n = len(c.idx)
            Ac = [[0.0] * n for _ in range(n)]
            bc = [0.0] * n
            for w, x, J, phi, dphi in _cell_rule(c):
                JT = [[J[a][e] for a in range(d)] for e in range(d)]
                grads = [_solve(JT, dphi[a]) for a in range(len(phi))]
                Kg = [[sum(K[e][f] * grads[j][f] for f in range(d)) for e in range(d)] for j in range(len(phi))]
                fh = sum(phi[a] * fc[a] for a in range(len(phi)))
                for a in range(n):
                    for j in range(n):
                        Ac[a][j] += w * (sum(Kg[j][e] * grads[a][e] for e in range(d))
                                         + (cc * phi[j] * phi[a] if cc else 0.0))
                    bc[a] += w * fh * phi[a]
            for a, i in enumerate(c.idx):
                if want is not None and i not in want:
                    continue
                out[i] = out.get(i, 0.0) + sum(abs(Ac[a][j]) * abs(float(values[jj]))
                                               for j, jj in enumerate(c.idx)) + abs(bc[a])
        return out


def _facet_local(key):
    """[local node indices of each facet of cell type `key`, in VTK order of the facet type]: the nodes with one
    reference coordinate at 0 or 1 (a simplex: and those whose coordinates sum to 1), ordered by the facet's free
    reference coordinates."""
    m, n = key
    ref = _REF[key]
    faces = []
    for d in range(m):
        for v in (0.0, 1.0):
            if v == 1.0 and key in _SIMPLEX:
                continue
            faces.append(([a for a in range(n) if abs(ref[a][d] - v) <= _REL_FLOOR], [e for e in range(m) if e != d]))
    if key in _SIMPLEX:
        faces.append(([a for a in range(n) if abs(sum(ref[a]) - 1.0) <= _REL_FLOOR], list(range(1, m))))
    out = []
    for local, free in faces:
        fk = (m - 1, len(local))
        if fk not in _REF:
            continue
        order = []
        for rr in _REF[fk]:
            hit = [a for a in local if all(abs(ref[a][free[j]] - rr[j]) <= _REL_FLOOR for j in range(len(free)))]
            if len(hit) != 1:
                break
            order.append(hit[0])
        if len(order) == len(local):
            out.append(order)
    return out


def _cell_rule(c):
    """[(weight |J|, x, J, phi, dphi)] of the (degree + 2)-point Gauss rule of an own cell."""
    m = c.key[0]
    k = _DEG[c.key]
    pts, wts = _gauss_01(k + 2)
    rule = []
    if c.key in _SIMPLEX:
        import itertools
        for combo in itertools.product(range(len(pts)), repeat=m):
            t = [pts[i] for i in combo]
            w = 1.0
            for i in combo:
                w *= wts[i]
            if m == 2:
                r, w = (t[0], (1.0 - t[0]) * t[1]), w * (1.0 - t[0])
            else:
                r = (t[0], (1.0 - t[0]) * t[1], (1.0 - t[0]) * (1.0 - t[1]) * t[2])
                w = w * (1.0 - t[0]) ** 2 * (1.0 - t[1])
            rule.append((r, w))
    else:
        import itertools
        for combo in itertools.product(range(len(pts)), repeat=m):
            w = 1.0
            for i in combo:
                w *= wts[i]
            rule.append((tuple(pts[i] for i in combo), w))
    out = []
    for r, w in rule:
        x, J, phi, dphi = c.map(r)
        det = _det(J)
        out.append((w * abs(det), x, J, phi, dphi))
    return out


def _det(J):
    n = len(J)
    if n == 1:
        return J[0][0]
    if n == 2:
        return J[0][0] * J[1][1] - J[0][1] * J[1][0]
    return (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
            + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))


def _gauss_01(n):
    """n-point Gauss-Legendre rule on [0, 1] (Golub-Welsch by Newton on the Legendre polynomial)."""
    pts, wts = [], []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for j in range(2, n + 1):
                p0, p1 = p1, ((2 * j - 1) * x * p1 - (j - 1) * p0) / j
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) <= _REL_FLOOR:
                break
        pts.append(0.5 * (1.0 - x))
        wts.append(1.0 / ((1.0 - x * x) * dp * dp))
    return pts, wts


class OwnElements3D(OwnElements):
    """A 3-D side's own mesh (OwnElements); value_and_gradient gives one scalar field's (value, gradient)."""

    def value_and_gradient(self, values, p):
        val, grad = self.evaluate(values, p)
        return val[0], grad[0]


def _outward(mesh, at, n):
    """The unit normal n or -n that points OUT of this side's own cells at the point `at` on the interface: the own
    cell containing it lies on the other side (its vertices' centroid)."""
    cell, _r = mesh.locate(at)
    s = sum((cell.centroid[c] - at[c]) * n[c] for c in range(len(n)))
    if s == 0.0:
        raise ValueError("the own cell at the interface point (" + ", ".join(f"{c:.6g}" for c in at)
                         + ") has its centroid on the interface")
    return tuple(-c for c in n) if s > 0.0 else tuple(n)


def conormal_flux(grad, n, k):
    """q = -(K grad u) . n for a scalar field; K a number or [[kxx, kxy], [kyx, kyy]]."""
    gx, gy = grad[0]
    if isinstance(k, (list, tuple)):
        fx = k[0][0] * gx + k[0][1] * gy
        fy = k[1][0] * gx + k[1][1] * gy
    else:
        fx, fy = float(k) * gx, float(k) * gy
    return -(fx * n[0] + fy * n[1])


def traction(grad, n, lam, mu, beta=0.0, temperature=0.0):
    """t = sigma(u) n, sigma = lam tr(eps) I + 2 mu eps - beta T I, eps the symmetric part of grad u."""
    (uxx, uxy), (uyx, uyy) = grad[0], grad[1]
    exy = 0.5 * (uxy + uyx)
    tr = uxx + uyy
    sxx = lam * tr + 2 * mu * uxx - beta * temperature
    syy = lam * tr + 2 * mu * uyy - beta * temperature
    sxy = 2 * mu * exy
    return sxx * n[0] + sxy * n[1], sxy * n[0] + syy * n[1]


def first_piola_traction(grad, n, lam, mu):
    """t = P N: the first Piola-Kirchhoff traction of St. Venant-Kirchhoff, the model a side declared at finite strain
    (config.json "kinematics": "finite_strain"): F = I + grad u, E = (F^T F - I) / 2, S = lam tr(E) I + 2 mu E,
    P = F S, N the outward unit normal of the reference configuration (the side's own mesh); grad[i][j] = d u_i / d x_j,
    in 2-D (plane strain) or 3-D. openPASO's checks judge such a side by the same P N (core.conormal_flux.stress)."""
    d = len(grad)
    F = [[(1.0 if i == j else 0.0) + float(grad[i][j]) for j in range(d)] for i in range(d)]
    E = [[0.5 * (sum(F[m][i] * F[m][j] for m in range(d)) - (1.0 if i == j else 0.0)) for j in range(d)]
         for i in range(d)]
    trE = sum(E[i][i] for i in range(d))
    S = [[2.0 * mu * E[i][j] + (lam * trE if i == j else 0.0) for j in range(d)] for i in range(d)]
    P = [[sum(F[i][m] * S[m][j] for m in range(d)) for j in range(d)] for i in range(d)]
    return tuple(sum(P[i][j] * float(n[j]) for j in range(d)) for i in range(d))


def _finite_strain(kinematics, beta=0.0) -> bool:
    """Whether a displacement side declared finite strain: "finite_strain" (its traction P N), "small_strain" or none
    (sigma n). Another value, or a thermal load at finite strain (no declared model: openPASO's checks do not judge
    one), is refused with the reason."""
    if kinematics in (None, "", "small_strain"):
        return False
    if kinematics != "finite_strain":
        raise ValueError(f"config.json declares \"kinematics\": {kinematics!r}; the declared models are "
                         f"\"small_strain\" (the default) and \"finite_strain\" (St. Venant-Kirchhoff)")
    if beta:
        raise ValueError("config.json declares \"kinematics\": \"finite_strain\" with a thermal load (beta): no "
                         "declared model holds both (openPASO's checks judge neither); declare small_strain, or no beta")
    return True


def write_interface_file(path, mesh, values, points, normal, k=None, lam=None, mu=None, beta=0.0,
                         temperature_values=None, kinematics=None, digits=None):
    """Write `path`: per point its own trace and its own outward conormal flux (the contract above). `normal` is the
    side's outward unit normal (one (nx, ny), or one per point). A scalar field takes `k`; a displacement `lam` and
    `mu` (and `beta` with nodal `temperature_values` for a thermal load). A displacement reports the traction of the
    model it declares: sigma n at small strain (the default), the first Piola traction P N where config.json declares
    "kinematics": "finite_strain" (first_piola_traction). Every number printed with the side's declared `digits`
    (config.json print_digits; 17 where none is declared: number_format)."""
    vec = isinstance(values[0], (list, tuple))
    finite = vec and _finite_strain(kinematics, beta if temperature_values is not None else 0.0)
    fmt = number_format(digits)
    lines = ["x,y,ux,uy,tx,ty" if vec else "x,y,u,q"]
    for i, p in enumerate(points):
        n = normal[i] if isinstance(normal[0], (list, tuple)) else normal
        val, grad = mesh.value_and_gradient(values, p)
        kp = _k_of_cell(mesh, p, k)
        if vec and finite:
            t = first_piola_traction(grad, n, float(lam), float(mu))
            lines.append(",".join(fmt(v) for v in (p[0], p[1], val[0], val[1], t[0], t[1])))
        elif vec:
            T = 0.0
            if beta and temperature_values is not None:
                T = mesh.value_and_gradient(temperature_values, p)[0][0]
            t = traction(grad, n, float(lam), float(mu), float(beta or 0.0), T)
            lines.append(",".join(fmt(v) for v in (p[0], p[1], val[0], val[1], t[0], t[1])))
        else:
            q = conormal_flux(grad, n, kp)
            lines.append(",".join(fmt(v) for v in (p[0], p[1], val[0], q)))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _k_of_cell(mesh, p, k):
    """k at the interface point p for its flux -(K grad u_h) . n: a number or a matrix as given; a k stated per region
    (a callable, Regional) is the k of the region the own cell holding p lies in, by that cell's centroid -- the cell
    whose shape functions give the gradient (OwnElements.locate), so a point on the face two regions share takes its
    own cell's k."""
    if not callable(k):
        return k
    cell, _r = mesh.locate(p)
    return k(*cell.centroid)


def outward_normal(mesh, p0, p1):
    """The unit normal of the straight leg p0 -> p1 that points OUT of this side's own cells (_outward at the leg's
    midpoint)."""
    tx, ty = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
    ln = math.hypot(tx, ty)
    return _outward(mesh, ((float(p0[0]) + float(p1[0])) / 2, (float(p0[1]) + float(p1[1])) / 2), (ty / ln, -tx / ln))


def write_side_interface(path, mesh, values, legs, cfg=None, k=None, lam=None, mu=None, beta=0.0,
                         temperature_values=None):
    """Write this side's interface file over the whole interface: `legs` [(p0, p1)] its straight legs in order (one
    for a straight interface), the points config.json prescribes ("interface_points": points [x, y] on the legs, in
    either form of declared_interface_points), else every node of the own interface cells on the legs, each once (a node two legs
    share with the first); each point's flux with its leg's own outward normal (outward_normal), from an own cell that
    contains the point. Returns the number of points written."""
    spec = declared_interface_points(cfg, 2)
    digits = (cfg or {}).get("print_digits")      # the digits the side's coordinates are printed with
    pts, nrm = [], []
    for p0, p1 in legs:
        n = outward_normal(mesh, p0, p1)
        if spec is not None:
            tx, ty = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
            L2 = tx * tx + ty * ty
            here = []
            _id = coord_tol(digits, math.sqrt(L2), [p0, p1])     # the coordinate identity on this leg
            for q in spec:
                s = ((float(q[0]) - p0[0]) * tx + (float(q[1]) - p0[1]) * ty) / L2
                off = abs((float(q[0]) - p0[0]) * ty - (float(q[1]) - p0[1]) * tx) / math.sqrt(L2)
                if -_id / math.sqrt(L2) <= s <= 1 + _id / math.sqrt(L2) and off <= _id:
                    here.append((float(q[0]), float(q[1])))
        else:
            # THE OWN INTERFACE CELLS: the facets of the own cells whose every node lies on the leg; the file then
            # lists every node of those cells, the field the checks read by the cells' own shape functions
            tx, ty = float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1])
            L = math.hypot(tx, ty)
            _il = coord_tol(digits, L, [p0, p1])                # the coordinate identity on this leg

            def on(i, X=mesh.X):
                return (abs((X[i][0] - p0[0]) * ty - (X[i][1] - p0[1]) * tx) / L <= _il
                        and -_il <= ((X[i][0] - p0[0]) * tx + (X[i][1] - p0[1]) * ty) / L <= L + _il)
            nodes = [mesh.X[i] for i in sorted({i for f in mesh.facets(on) for i in f})]
            here = interface_points(p0, p1, None, nodes)
        here = [q for q in here if q not in set(pts)]               # a point two legs share, once (the first leg's)
        pts += here
        nrm += [n] * len(here)
    if spec is not None and len(pts) != len(spec):
        raise ValueError(f"\"interface_points\": {len(spec) - len(pts)} of its {len(spec)} points lie on no leg of "
                         f"this side's interface: the interface file holds this side's trace and flux at points of "
                         f"its interface")
    if spec is None:
        say_own_points(len(pts))
    write_interface_file(path, mesh, values, pts, nrm, k=k, lam=lam, mu=mu, beta=beta,
                         temperature_values=temperature_values, kinematics=(cfg or {}).get("kinematics"),
                         digits=digits)
    return len(pts)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 3-D: the same contract on a plane interface. Cells: 4 nodes (P1 tetrahedron), 8 (Q1 hexahedron), 27 (Q2
# hexahedron), straight-sided; the corners and the edge, face and centre nodes recognised geometrically, so any
# code's numbering is read the same way. Columns x, y, z, u, q with q = -(K grad u_h) . n.
# ════════════════════════════════════════════════════════════════════════════════════════════════

def interface_points_3d(plane, n=None, cfg_points=None):
    """Points on the plane face `plane` = (axis, value, (lo_a, hi_a), (lo_b, hi_b)) (a, b the two in-plane axes in
    increasing order): an explicit list cfg_points of [x, y, z], or the n_a x n_b cell midpoints of the face (n an
    int or a pair), last index varying fastest."""
    ax, val, (la, ha), (lb, hb) = plane
    a, b = [d for d in range(3) if d != ax]
    if cfg_points:
        return [(float(q[0]), float(q[1]), float(q[2])) for q in cfg_points]
    na, nb = (int(n), int(n)) if isinstance(n, (int, float)) else (int(n[0]), int(n[1]))
    pts = []
    for i in range(na):
        for j in range(nb):
            q = [0.0, 0.0, 0.0]
            q[ax], q[a], q[b] = float(val), la + (i + 0.5) * (ha - la) / na, lb + (j + 0.5) * (hb - lb) / nb
            pts.append(tuple(q))
    return pts


def outward_normal_3d(mesh, plane):
    """The unit normal of the plane face that points OUT of this side's own cells (_outward at the face's centre)."""
    ax, val, (la, ha), (lb, hb) = plane
    a, b = [d for d in range(3) if d != ax]
    m = [0.0, 0.0, 0.0]
    m[ax], m[a], m[b] = float(val), 0.5 * (la + ha), 0.5 * (lb + hb)
    n = [0.0, 0.0, 0.0]
    n[ax] = 1.0
    return _outward(mesh, tuple(m), tuple(n))


def write_side_interface_3d(path, mesh, values, plane, cfg=None, k=None):
    """Write this side's 3-D interface file over the whole plane face `plane` = (axis, value, (lo_a, hi_a),
    (lo_b, hi_b)): at the points config.json prescribes ("interface_points": points [x, y, z], in either form of
    declared_interface_points), else every node of the own cells' faces on the plane, each once (the file a field on
    those faces, read by their shape functions); each point's own trace and own outward conormal flux
    q = -(K grad u_h) . n, from an own cell that contains the point. Returns the number of points."""
    spec = declared_interface_points(cfg, 3)
    nrm = outward_normal_3d(mesh, plane)
    ax = plane[0]
    if spec is not None:
        pts = interface_points_3d(plane, cfg_points=spec)
    else:
        # THE OWN INTERFACE CELLS: the faces of the own cells whose every node lies on the plane (at the coordinate
        # identity of the print digits); the file lists every node of those faces, each once
        ext = max(max(x[c] for x in mesh.X) - min(x[c] for x in mesh.X) for c in range(3)) or 1.0
        _id = coord_tol((cfg or {}).get("print_digits"), ext, mesh.X)
        pts = [mesh.X[i] for i in sorted({i for f in mesh.facets(lambda i: abs(mesh.X[i][ax] - plane[1]) <= _id)
                                          for i in f})]
        say_own_points(len(pts))
    lines = ["x,y,z,u,q"]
    fmt = number_format((cfg or {}).get("print_digits"))     # the side's declared printing (17 where none)
    for p in pts:
        v, g = mesh.value_and_gradient(values, p)
        kk = float(_k_of_cell(mesh, p, k))                    # a k per region: its own cell's (_k_of_cell)
        q = -kk * (g[0] * nrm[0] + g[1] * nrm[1] + g[2] * nrm[2])
        lines.append(",".join(fmt(c) for c in (p[0], p[1], p[2], v, q)))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return len(pts)


def plane_points(p0, e1, e2, n1, n2):
    """The n1 x n2 cell midpoints p0 + (i + 1/2)/n1 e1 + (j + 1/2)/n2 e2 of the planar interface spanned by the edge
    vectors e1, e2 from its corner p0 (config.json "interface_points" states points, never counts: its points come from
    a caller that makes them, as these)."""
    return [tuple(p0[k] + (i + 0.5) / n1 * e1[k] + (j + 0.5) / n2 * e2[k] for k in range(3))
            for i in range(n1) for j in range(n2)]


def write_interface_file_3d(path, mesh, values, points, normal, k=None, lam=None, mu=None, kinematics=None,
                            digits=None):
    """Write `path` for a 3-D side: per point its own trace and its own outward conormal flux, q = -(K grad u) . n for
    a scalar field (K a number or a 3x3 list), t = sigma(u) n for a displacement at small strain (the default), the
    first Piola traction P N where config.json declares "kinematics": "finite_strain" (pass cfg.get("kinematics"));
    `normal` the side's outward unit normal of the planar interface. Every number printed with the side's declared
    `digits` (config.json print_digits; 17 where none is declared: number_format)."""
    vec = isinstance(values[0], (list, tuple))
    finite = vec and _finite_strain(kinematics)
    fmt = number_format(digits)
    lines = ["x,y,z,ux,uy,uz,tx,ty,tz" if vec else "x,y,z,u,q"]
    n = [float(v) for v in normal]
    for p in points:
        val, grad = mesh.evaluate(values, p)
        if vec and finite:
            t = list(first_piola_traction([list(g) for g in grad], n, float(lam), float(mu)))
            lines.append(",".join(fmt(v) for v in list(p) + val + t))
        elif vec:
            G = [list(g) for g in grad]                      # G[i][j] = d u_i / d x_j
            eps = [[0.5 * (G[i][j] + G[j][i]) for j in range(3)] for i in range(3)]
            tr = eps[0][0] + eps[1][1] + eps[2][2]
            sig = [[2 * float(mu) * eps[i][j] + (float(lam) * tr if i == j else 0.0) for j in range(3)]
                   for i in range(3)]
            t = [sum(sig[i][j] * n[j] for j in range(3)) for i in range(3)]
            lines.append(",".join(fmt(v) for v in list(p) + val + t))
        else:
            g = grad[0]
            kp = _k_of_cell(mesh, p, k)                       # a k per region: its own cell's (_k_of_cell)
            if isinstance(kp, (list, tuple)):
                f = [sum(kp[i][j] * g[j] for j in range(3)) for i in range(3)]
            else:
                f = [float(kp) * g[j] for j in range(3)]
            q = -sum(f[i] * n[i] for i in range(3))
            lines.append(",".join(fmt(v) for v in list(p) + val + [q]))
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# ── THE TRANSFER OF A TRACE BETWEEN NON-MATCHING INTERFACE MESHES ────────────────────────────────────────────────
#
# A partner's trace (values or fluxes at its interface nodes) is a Lagrange field of its degree on its DECLARED
# interface cells (its exports.json "cells", node index lists in VTK order: a line cell [end, end, mid] at degree 2,
# a face cell a triangle or quadrilateral of 3/6 or 4/9 nodes), or, at degree 0, a field constant on each cell (its
# cells their vertex lists, its arrays one row per cell). Essential (Dirichlet) data are imposed nodally: the
# receiving side evaluates the partner's own field at its own interface nodes (evaluate_trace; order k + 1). Natural
# (Neumann) data enter as a functional: they are carried by the consistent L2 projection onto the receiving side's
# own space on its own declared interface cells (project_trace): find u_t in V_t with (u_t, phi_i) = (u_s, phi_i)
# for every basis function phi_i of V_t, the integrals exact on the common refinement of the two sides' cells, on
# whose pieces both fields are polynomials (a line: the pieces between the cell ends of BOTH sides, Gauss-Legendre
# with max(k_t, k_s) + 1 points; a face: the intersection polygon of each pair of cells, cut into triangles, the
# conical Gauss rule of the two fields' degree), so the projection is the L2-best approximation of the partner's
# field and converges at order k + 1 in L2 when the partner's field does (Brenner & Scott 2008, sec. 4.4 and 7.1;
# Farrell et al. 2009 for the supermesh construction). A degree-0 field has no value at its cell boundaries, so it is
# projected for essential data too; a degree-0 receiving side takes the cell averages of the partner's field (the L2
# projection onto P0). On matching meshes the transfer gives the partner's nodal (or cell) values. Positions are
# taken along the interface line (one number per node) or in the interface plane (its two in-plane coordinates per
# node); a target beyond the partner's cells (past the coordinate identity) is refused, not extrapolated. The
# integrals are exact on cells that are affine images of their reference cell (straight lines with their mid node
# at the middle, triangles, parallelograms).

_GAUSS_1D = {
    1: ((0.0,), (2.0,)),
    2: ((-0.5773502691896257, 0.5773502691896257), (1.0, 1.0)),
    3: ((-0.7745966692414834, 0.0, 0.7745966692414834), (5 / 9, 8 / 9, 5 / 9)),
    4: ((-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526),
        (0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538)),
    5: ((-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640),
        (0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891)),
}


def _no_cell_stop(missing, n, declared, first=None, body=False):
    """THE NAMED STOP of interface nodes that lie in no declared interface cell (`body`: nodes of a whole-body field
    in no declared cell of the body). A ValueError, the library's refusal, so a caller in openPASO's own process catches
    it; uncaught in a participant, its line reads "ValueError: INTERFACE CELLS: ..." ("BODY CELLS: ..."), the stop the
    coupling driver quotes. It says what is wrong and what to declare."""
    at = ""
    if first is not None:
        at = f", the first at {tuple(first) if hasattr(first, '__len__') else (first,)}"
    if body:
        return ValueError(
            f"BODY CELLS: {missing} of this side's {n} nodes lie in no cell it declares"
            + (" (it declares none)" if not declared else "") + at
            + ": the partner's field is carried onto its own cells, so every node must lie in one. Declare the cells "
              "of its own mesh, each the node indices of one cell in VTK order, of the side's degree")
    return ValueError(
        f"INTERFACE CELLS: {missing} of this side's {n} interface nodes lie in no interface cell it declares"
        + (" (it declares none)" if not declared else "") + at
        + ": the data it receives are carried onto its own interface cells and the flux it exports is a density on "
          "them, so every interface node must lie in one. Declare as its interface cells the facets of its own mesh "
          "that lie on the interface, each the node indices of one facet in VTK order, of the side's degree; a "
          "boundary measure or marker of the interface that selects no facet gives none")


def _line_cells(s, cells, degree, who, own=False):
    """[(lo, hi, [node indices], [reference coordinate of each node], key, cell index, degree)] of declared 1-D cells
    (VTK order) at the positions s, sorted along the line; ValueError naming what does not fit. Degree 0: each cell
    its two vertices, its field the value of its own row (its index in `cells`). The cells tile the line from its first
    node to its last (_tiling_stop); `own`: they are this side's own, whose node in no cell is _no_cell_stop."""
    if cells is None:
        raise ValueError(f"{who}: its interface cells are not declared (node index lists in VTK order)")
    k = int(degree)
    out = []
    for ci, c in enumerate(cells):
        c = [int(i) for i in c]
        if not c or min(c) < 0 or max(c) >= len(s):
            raise ValueError(f"{who}: the cell {c} names a node outside its {len(s)} interface nodes")
        key = cell_key(1, len(c), k)
        ref = [r[0] for r in _REF[key]]
        lo, hi = sorted((float(s[c[0]]), float(s[c[1]])))
        out.append((lo, hi, c, ref, key, ci, k))
    out.sort(key=lambda e: e[0])
    _tiling_stop(s, out, k, who, own)
    return out


def _tiling_stop(s, out, k, who, own):
    """THE CELLS TILE THE LINE (measured: a reader that checked each cell alone said "beyond its interface cells" for
    a position between two cells listed out of order): a cell's interior nodes lie between its two end nodes (VTK
    order: the two ends first), every node lies in a cell, and each cell ends where the next begins, from the first
    node to the last. A ValueError naming the first thing that does not fit; this side's own node in no cell is
    _no_cell_stop, its named stop."""
    if not out:
        return
    first, last = min(float(v) for v in s), max(float(v) for v in s)
    pad = coord_tol(None, last - first, (first, last))
    rule = (f"; a degree-{k} cell lists its two end nodes first, then its interior node" + ("s" if k > 2 else "")
            + " (VTK order)") if k >= 2 else ""
    at = lambda v: f"{float(v):.6g}"                                          # noqa: E731
    for e in out:
        for i in e[2][2:]:
            if not e[0] + pad < float(s[i]) < e[1] - pad:
                raise ValueError(f"{who}: the cell {e[2]} lists its nodes at {', '.join(at(s[j]) for j in e[2])}: its "
                                 f"node {i} at {at(s[i])} does not lie between its two end nodes" + rule)
    loose = [i for i in range(len(s)) if not any(e[0] - pad <= float(s[i]) <= e[1] + pad for e in out)]
    if loose and own:
        raise _no_cell_stop(len(loose), len(s), True, (float(s[min(loose, key=lambda i: float(s[i]))]),))
    if loose:
        i = min(loose, key=lambda j: float(s[j]))
        raise ValueError(f"{who}: {len(loose)} of its {len(s)} interface nodes lie in no cell it declares, the first "
                         f"at {at(s[i])}: its cells tile the interface from its first node ({at(first)}) to its last "
                         f"({at(last)})" + rule)
    for e, f in zip(out, out[1:]):
        if f[0] > e[1] + pad:
            raise ValueError(f"{who}: its interface cells leave a gap between {at(e[1])} and {at(f[0])} (the cell "
                             f"{e[2]} ends at {at(e[1])}, the next, {f[2]}, starts at {at(f[0])}): its cells tile the "
                             f"interface, each ending where the next begins" + rule)
        if f[0] < e[1] - pad:
            raise ValueError(f"{who}: its interface cells {e[2]} and {f[2]} overlap between {at(f[0])} and "
                             f"{at(min(e[1], f[1]))}: its cells tile the interface, each ending where the next begins"
                             + rule)


def _line_value(cell, s, v, t):
    """The cell's field at position t: its own row's value (degree 0), or its basis (through the cell's isoparametric
    map) times its nodal values."""
    if cell[6] == 0:
        return float(v[cell[5]])
    phi = _line_basis(cell, s, t)
    return sum(phi[a] * float(v[i]) for a, i in enumerate(cell[2]))


def _line_basis(cell, s, t):
    """The cell's basis functions at position t (in its node order; degree 0: its one function, 1 on the cell)."""
    lo, hi, c, _ref, key, _ci, k = cell
    if k == 0:
        return [1.0]
    r = 0.5
    tol = coord_tol(None, (hi - lo) or 1.0, [lo, hi]) / ((hi - lo) or 1.0)     # the identity in reference units
    last = None
    for _step in range(sys.float_info.mant_dig + 1):     # Newton: at most p + 1 steps (see OwnElements.to_ref)
        phi, dphi = _shape(key, (r,))
        x = sum(phi[a] * float(s[i]) for a, i in enumerate(c))
        dx = sum(dphi[a][0] * float(s[i]) for a, i in enumerate(c))
        dr = (t - x) / dx
        if not abs(dr) < float("inf"):                      # inf or NaN: no preimage is approached
            return [float("nan")] * len(phi)
        r += dr
        if abs(dr) <= tol or (last is not None and abs(dr) >= last):
            break
        last = abs(dr)
    return _shape(key, (r,))[0]


def _cell_at(cells, t, who):
    span = (min(e[0] for e in cells), max(e[1] for e in cells))
    pad = coord_tol(None, span[1] - span[0], span)
    for e in cells:
        if e[0] - pad <= t <= e[1] + pad:
            return e
    if span[0] - pad <= t <= span[1] + pad:          # inside the span: between two cells, not beyond them
        lo = max(e[1] for e in cells if e[1] < t)
        hi = min(e[0] for e in cells if e[0] > t)
        raise ValueError(f"{who}: the position {t:.6g} lies in a gap between its interface cells ({lo:.6g} .. "
                         f"{hi:.6g}, inside their span {span[0]:.6g} .. {span[1]:.6g})")
    raise ValueError(f"{who}: the position {t:.6g} lies beyond its interface cells ({span[0]:.6g} .. {span[1]:.6g})")


def evaluate_trace(src_s, src_v, tgt_s, src_degree, src_cells):
    """The partner's own field (its degree-`src_degree` Lagrange field on its declared cells `src_cells`, index lists
    into src_s in VTK order) at the positions `tgt_s`. A field of degree 0 has no value at its cell boundaries: it is
    refused here (apply_trace projects it)."""
    if int(src_degree) == 0:
        raise ValueError("the partner's trace is of degree 0 (one value per cell): a piecewise-constant field has no "
                         "value at its cell boundaries, so it is projected (project_trace), not evaluated")
    cells = _line_cells(src_s, src_cells, src_degree, "the partner's trace")
    return [_line_value(_cell_at(cells, float(t), "the partner's trace"), src_s, src_v, float(t)) for t in tgt_s]


def project_trace(src_s, src_v, tgt_s, degree, src_degree, cells, src_cells):
    """The L2 projection, onto the target's Lagrange space of `degree` on its declared `cells` (index lists into
    tgt_s), of the partner's field (`src_v` at `src_s`, degree `src_degree` on its declared `src_cells`; at degree 0
    one value per cell): its values at the target nodes `tgt_s`, or, for a target of degree 0, one value per target
    cell in the order of `cells` (the cell averages). Pure Python."""
    n = len(tgt_s)
    if n == 0:
        return []
    src = _line_cells(src_s, src_cells, src_degree, "the partner's trace")
    tgt = _line_cells(tgt_s, cells, degree, "this side's interface", own=True)
    if int(src_degree) == 0 and len(src_v) != len(src):
        raise ValueError(f"the partner's trace is of degree 0 and has {len(src_v)} values for its {len(src)} cells "
                         f"(one per cell)")
    for tc in tgt:
        if tc[1] <= tc[0]:
            raise ValueError(f"this side's interface: the cell {tc[2]} has zero length")
    k = max(int(degree), int(src_degree))
    xg, wg = _GAUSS_1D[min(k + 1, max(_GAUSS_1D))]
    p0 = int(degree) == 0
    M = [dict() for _ in range(n)]
    b = [0.0] * (len(tgt) if p0 else n)
    for tc in tgt:
        cuts = sorted({tc[0], tc[1]} | {e[0] for e in src if tc[0] < e[0] < tc[1]}
                      | {e[1] for e in src if tc[0] < e[1] < tc[1]})
        for a_, c_ in zip(cuts, cuts[1:]):
            mid = 0.5 * (a_ + c_)
            sc = _cell_at(src, mid, "the partner's trace")
            for xq, wq in zip(xg, wg):
                x = mid + 0.5 * (c_ - a_) * xq
                w = 0.5 * (c_ - a_) * wq
                us = _line_value(sc, src_s, src_v, x)
                if p0:
                    b[tc[5]] += w * us
                    continue
                phi_t = _line_basis(tc, tgt_s, x)
                c = tc[2]
                for qa, ia in enumerate(c):
                    b[ia] += w * us * phi_t[qa]
                    row = M[ia]
                    for qb, ib in enumerate(c):
                        row[ib] = row.get(ib, 0.0) + w * phi_t[qa] * phi_t[qb]
    if p0:                                             # the L2 projection onto P0: each cell's mean
        return [b[e[5]] / (e[1] - e[0]) for e in sorted(tgt, key=lambda e: e[5])]
    if any(not row for row in M):
        _i = next(i for i, r in enumerate(M) if not r)
        raise _no_cell_stop(sum(1 for r in M if not r), n, bool(tgt), (float(tgt_s[_i]),))
    # the mass matrix is symmetric positive definite and banded in the nodes' order along the line: banded
    # elimination in that order (no pivoting)
    order = sorted(range(n), key=lambda i: float(tgt_s[i]))
    pos = {i: q for q, i in enumerate(order)}
    bw = max(abs(pos[i] - pos[j]) for i in range(n) for j in M[i])
    band = [[0.0] * (2 * bw + 1) for _ in range(n)]
    rhs = [0.0] * n
    for i in range(n):
        rhs[pos[i]] = b[i]
        for j, v in M[i].items():
            band[pos[i]][pos[j] - pos[i] + bw] = v
    for i in range(n):
        piv = band[i][bw]
        for r_ in range(i + 1, min(n, i + bw + 1)):
            f = band[r_][i - r_ + bw] / piv
            if f == 0.0:
                continue
            for j in range(i, min(n, i + bw + 1)):
                band[r_][j - r_ + bw] -= f * band[i][j - i + bw]
            rhs[r_] -= f * rhs[i]
    y = [0.0] * n
    for i in range(n - 1, -1, -1):
        y[i] = (rhs[i] - sum(band[i][j - i + bw] * y[j] for j in range(i + 1, min(n, i + bw + 1)))) / band[i][bw]
    return [y[pos[i]] for i in range(n)]


# ── the same on a plane face: the face cells of two sides in their two in-plane coordinates ──────────────────────

class _FaceCell:
    """One declared face cell in the interface plane: its nodes (VTK order), its type, its degree (0: one value per
    cell), its index in the declared list, its vertex polygon counter-clockwise, its area, its box, its isoparametric
    map (degree >= 1) and the degree of its field as a polynomial in the plane's coordinates on an affine cell (P_k:
    k, Q_k: 2 k)."""

    def __init__(self, idx, X, key, degree, ci):
        self.idx, self.key, self.k, self.ci = idx, key, int(degree), ci
        poly = [X[i] for i in idx[:_VERTICES[key]]]
        a2 = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(poly, poly[1:] + poly[:1]))
        if a2 == 0.0:
            raise ValueError(f"the interface cell {idx} has zero area: its nodes are not in VTK order or coincide")
        self.poly = poly if a2 > 0.0 else poly[::-1]
        self.area = abs(a2) / 2.0
        self.box = [(min(p[e] for p in poly), max(p[e] for p in poly)) for e in (0, 1)]
        self.perimeter = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(poly, poly[1:] + poly[:1]))
        self.cell = _Cell(idx, X, key) if self.k >= 1 else None
        self.pdeg = 0 if self.k == 0 else (self.k if key in _SIMPLEX else 2 * self.k)
        # THE INVERSE OF ITS MAP: in closed form when its nodes are the affine image of its reference nodes (at the
        # coordinate identity), r = A^-1 (x - x_0); else Newton on the isoparametric map (_Cell.to_ref)
        self.inv = None
        if self.cell is not None:
            P, ref = self.cell.P, _REF[key]
            e1 = (P[1][0] - P[0][0], P[1][1] - P[0][1])
            e2 = ((P[2] if key in _SIMPLEX else P[3])[0] - P[0][0], (P[2] if key in _SIMPLEX else P[3])[1] - P[0][1])
            det = e1[0] * e2[1] - e2[0] * e1[1]
            tol = coord_tol(None, self.cell.diam, P)
            if det != 0.0 and all(abs(P[0][d] + r[0] * e1[d] + r[1] * e2[d] - p[d]) <= tol
                                  for p, r in zip(P, ref) for d in (0, 1)):
                self.inv = (P[0], (e2[1] / det, -e2[0] / det), (-e1[1] / det, e1[0] / det))

    def ref(self, x):
        """The reference point of x in this cell."""
        if self.inv is not None:
            (x0, y0), a, b = self.inv
            dx, dy = x[0] - x0, x[1] - y0
            return (a[0] * dx + a[1] * dy, b[0] * dx + b[1] * dy)
        return self.cell.to_ref(x)[0]

    def basis(self, x):
        """Its basis functions at the point x of the cell (degree 0: its one function, 1 on the cell)."""
        if self.k == 0:
            return [1.0]
        return _values(self.key, self.ref(x))

    def value(self, rows, x):
        """Its field at the point x: its own row (degree 0), or its basis times its nodal rows."""
        if self.k == 0:
            return rows[self.ci]
        phi = self.basis(x)
        return [sum(phi[a] * rows[i][c] for a, i in enumerate(self.idx)) for c in range(len(rows[0]))]


_VALUE_TABLES: dict = {}


def _values(key, r):
    """[phi_a] of cell type `key` at reference point r, in VTK node order (the values of _shape, without its
    derivatives)."""
    m, n = key
    k = _DEG[key]
    if key not in _VALUE_TABLES:
        ref = _REF[key]
        if key in _SIMPLEX:
            _VALUE_TABLES[key] = [[int(round(k * (1.0 - sum(ref[a]))))] + [int(round(k * c)) for c in ref[a]]
                                  for a in range(n)]
        else:
            _VALUE_TABLES[key] = [[int(round(c * k)) for c in ref[a]] for a in range(n)]
    table = _VALUE_TABLES[key]
    if key in _SIMPLEX:
        lam = [1.0 - sum(r)] + list(r)
        out = []
        for alpha in table:
            v = 1.0
            for i in range(m + 1):
                for l in range(alpha[i]):
                    v *= (k * lam[i] - l) / (l + 1)
            out.append(v)
        return out
    one = []
    for d in range(m):
        t = r[d]
        one.append([math.prod((t - l / k) / ((j - l) / k) for l in range(k + 1) if l != j) for j in range(k + 1)])
    out = []
    for idx in table:
        v = 1.0
        for d in range(m):
            v *= one[d][idx[d]]
        out.append(v)
    return out


def _face_cells(X, cells, degree, who):
    """[_FaceCell] of declared face cells (index lists into X in VTK order); ValueError naming what does not fit."""
    if cells is None:
        raise ValueError(f"{who}: its interface cells are not declared (node index lists in VTK order)")
    out = []
    for ci, c in enumerate(cells):
        c = [int(i) for i in c]
        if not c or min(c) < 0 or max(c) >= len(X):
            raise ValueError(f"{who}: the cell {c} names a node outside its {len(X)} interface nodes")
        try:
            out.append(_FaceCell(c, X, cell_key(2, len(c), degree), degree, ci))
        except ValueError as exc:
            raise ValueError(f"{who}: {exc}") from None
    return out


def _clip(subject, clip, eps):
    """The intersection of two convex polygons (vertex lists, counter-clockwise; Sutherland & Hodgman 1974): the
    subject clipped by each edge of `clip` in turn. A vertex within eps of an edge's line lies on it."""
    out = list(subject)
    for A, B in zip(clip, clip[1:] + clip[:1]):
        if len(out) < 3:
            return []
        ex, ey = B[0] - A[0], B[1] - A[1]
        ln = math.hypot(ex, ey)
        d = [(ex * (P[1] - A[1]) - ey * (P[0] - A[0])) / ln for P in out]      # signed distance, > 0 inside
        nxt = []
        for i, P in enumerate(out):
            j = (i + 1) % len(out)
            if d[i] >= -eps:
                nxt.append(P)
            if (d[i] > eps and d[j] < -eps) or (d[i] < -eps and d[j] > eps):
                t = d[i] / (d[i] - d[j])
                Q = out[j]
                nxt.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
        out = nxt
    return out if len(out) >= 3 else []


_TRI_RULES: dict = {}


def _tri_rule(p):
    """[((a, b), w)]: the conical Gauss rule on the reference triangle a, b >= 0, a + b <= 1 (weights summing to its
    area 1/2), exact for polynomials of total degree p: n = (p + 3) // 2 Gauss-Legendre points per direction of the
    collapsed square (Stroud 1971, sec. 2.7)."""
    if p not in _TRI_RULES:
        pts, wts = _gauss_01((int(p) + 3) // 2)
        _TRI_RULES[p] = [((s, (1.0 - s) * t), ws * wt * (1.0 - s)) for s, ws in zip(pts, wts) for t, wt in zip(pts, wts)]
    return _TRI_RULES[p]


def _face_buckets(cells):
    """A bucket grid over the cells' boxes: (lookup(box) -> candidate cell indices)."""
    lo = [min(c.box[e][0] for c in cells) for e in (0, 1)]
    hi = [max(c.box[e][1] for c in cells) for e in (0, 1)]
    nb = max(1, int(round(len(cells) ** 0.5)))
    w = [((hi[e] - lo[e]) or 1.0) / nb for e in (0, 1)]

    def bi(v, e):
        return min(nb - 1, max(0, int((v - lo[e]) / w[e])))
    grid: dict = {}
    for si, c in enumerate(cells):
        for i in range(bi(c.box[0][0], 0), bi(c.box[0][1], 0) + 1):
            for j in range(bi(c.box[1][0], 1), bi(c.box[1][1], 1) + 1):
                grid.setdefault((i, j), []).append(si)

    def lookup(box, pad):
        hit = set()
        for i in range(bi(box[0][0] - pad, 0), bi(box[0][1] + pad, 0) + 1):
            for j in range(bi(box[1][0] - pad, 1), bi(box[1][1] + pad, 1) + 1):
                hit.update(grid.get((i, j), ()))
        return sorted(hit)
    return lookup


def _spd_solve(M, B):
    """[x] with M x = b for each column b of B: M symmetric positive definite, its rows {column: value}. Cholesky
    factorization in the envelope of the reverse Cuthill-McKee order of M's graph (Cuthill & McKee 1969; George & Liu
    1981, ch. 4), no pivoting."""
    import operator
    n = len(M)
    deg = [len(r) for r in M]
    seen, order = [False] * n, []
    for start in sorted(range(n), key=lambda i: deg[i]):
        if seen[start]:
            continue
        seen[start] = True
        queue, h = [start], 0
        while h < len(queue):
            i = queue[h]
            h += 1
            for j in sorted((j for j in M[i] if not seen[j]), key=lambda j: deg[j]):
                seen[j] = True
                queue.append(j)
        order += queue
    order.reverse()
    pos = [0] * n
    for q, i in enumerate(order):
        pos[i] = q
    first, L = [0] * n, [None] * n
    for q, i in enumerate(order):
        cols = {pos[j]: v for j, v in M[i].items() if pos[j] <= q}
        f = min(cols)
        row = [0.0] * (q - f + 1)
        for j, v in cols.items():
            row[j - f] = v
        for j in range(f, q):
            fj, Lj = first[j], L[j]
            lo = f if f > fj else fj
            row[j - f] = (row[j - f] - sum(map(operator.mul, row[lo - f:j - f], Lj[lo - fj:j - fj]))) / Lj[j - fj]
        dq = row[q - f] - sum(map(operator.mul, row[:q - f], row[:q - f]))
        if dq <= 0.0:
            raise ValueError("this side's interface mass matrix is not positive definite: its cells overlap or are "
                             "degenerate")
        row[q - f] = math.sqrt(dq)
        first[q], L[q] = f, row
    out = []
    for b in B:
        y = [0.0] * n
        for q, i in enumerate(order):
            f, row = first[q], L[q]
            y[q] = (float(b[i]) - sum(map(operator.mul, row[:q - f], y[f:q]))) / row[q - f]
        for q in range(n - 1, -1, -1):
            f, row = first[q], L[q]
            y[q] /= row[q - f]
            yq = y[q]
            for j in range(f, q):
                y[j] -= row[j - f] * yq
        x = [0.0] * n
        for q, i in enumerate(order):
            x[i] = y[q]
        out.append(x)
    return out


def _project_face(X, cells, degree, Xp, src_cells, src_degree, rows, body=False):
    """The L2 projection of the partner's face field (`rows` at its nodes Xp, or one row per cell at degree 0, on its
    declared `src_cells`) onto this side's degree-`degree` space on its declared face `cells` (index lists into X):
    rows of components at this side's nodes, or one row per cell at degree 0 (the cell averages). The integrals are
    taken on the intersection polygons of each pair of cells (_clip), cut into triangles from their first vertex,
    by the rule exact for the product of the two fields (_tri_rule); a cell of this side that the partner's cells do
    not cover (or cover twice), past the coordinate identity, is refused."""
    tgt = _face_cells(X, cells, degree, "this side's interface")
    src = _face_cells(Xp, src_cells, src_degree, "the partner's trace")
    if int(src_degree) == 0 and len(rows) != len(src):
        raise ValueError(f"the partner's trace is of degree 0 and has {len(rows)} rows for its {len(src)} cells "
                         f"(one per cell)")
    ncomp = len(rows[0])
    eps = coord_tol(None, max(max(c.box[0][1] - c.box[0][0], c.box[1][1] - c.box[1][0]) for c in tgt + src),
                    list(X) + list(Xp))
    lookup = _face_buckets(src)
    p0 = int(degree) == 0
    b = [[0.0] * ncomp for _ in range(len(tgt) if p0 else len(X))]
    for T in tgt:
        covered = 0.0
        tol_area = eps * T.perimeter
        for si in lookup(T.box, eps):
            S = src[si]
            if (S.box[0][0] > T.box[0][1] + eps or S.box[0][1] < T.box[0][0] - eps
                    or S.box[1][0] > T.box[1][1] + eps or S.box[1][1] < T.box[1][0] - eps):
                continue
            Q = _clip(S.poly, T.poly, eps)
            if not Q:
                continue
            area = 0.5 * sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(Q, Q[1:] + Q[:1]))
            if area <= tol_area:
                continue
            covered += area
            rule = _tri_rule(T.pdeg + S.pdeg)
            for A, B, C in ((Q[0], Q[i], Q[i + 1]) for i in range(1, len(Q) - 1)):
                jac = (B[0] - A[0]) * (C[1] - A[1]) - (C[0] - A[0]) * (B[1] - A[1])     # twice its area
                if jac <= 0.0:
                    continue
                for (ra, rb), w in rule:
                    x = (A[0] + ra * (B[0] - A[0]) + rb * (C[0] - A[0]), A[1] + ra * (B[1] - A[1]) + rb * (C[1] - A[1]))
                    us = S.value(rows, x)
                    wj = w * jac
                    if p0:
                        acc = b[T.ci]
                        for c in range(ncomp):
                            acc[c] += wj * us[c]
                        continue
                    phi = T.basis(x)
                    for a, i in enumerate(T.idx):
                        acc, f = b[i], wj * phi[a]
                        for c in range(ncomp):
                            acc[c] += f * us[c]
        if abs(covered - T.area) > tol_area:
            raise ValueError(f"this side's interface cell {T.idx} lies beyond the partner's cells: they cover "
                             f"{covered / T.area:.12g} of its area (a target beyond the partner's cells is refused, "
                             f"not extrapolated)")
    if p0:                                             # the L2 projection onto P0: each cell's mean
        return [[v / tgt[ci].area for v in b[ci]] for ci in range(len(tgt))]
    M = [dict() for _ in X]
    for T in tgt:
        for w, _x, _J, phi, _dphi in _cell_rule(T.cell):
            for a, ia in enumerate(T.idx):
                row, f = M[ia], w * phi[a]
                for c, ib in enumerate(T.idx):
                    row[ib] = row.get(ib, 0.0) + f * phi[c]
    if any(not r for r in M):
        _i = next(i for i, r in enumerate(M) if not r)
        raise _no_cell_stop(sum(1 for r in M if not r), len(X), bool(cells), tuple(X[_i]), body=body)
    cols = _spd_solve(M, [[b[i][c] for i in range(len(X))] for c in range(ncomp)])
    return [[cols[c][i] for c in range(ncomp)] for i in range(len(X))]


def _evaluate_face(X, Xp, src_cells, src_degree, rows):
    """The partner's own face field (its degree-`src_degree` field on its declared `src_cells`, index lists into Xp)
    at this side's nodes X: rows of components, each from a partner cell containing the node (its own shape
    functions); a node beyond the partner's cells (past the coordinate identity) is refused."""
    _face_cells(Xp, src_cells, src_degree, "the partner's trace")          # the declared cells checked
    own = OwnElements(Xp, src_cells, src_degree)
    out = []
    for p in X:
        try:
            cell, r = own.locate(p)
        except ValueError:
            raise ValueError("the partner's trace: the point (" + ", ".join(f"{c:.6g}" for c in p) + ") lies beyond "
                             "its interface cells (refused, not extrapolated)") from None
        phi = _shape(cell.key, r)[0]
        out.append([sum(phi[a] * rows[i][c] for a, i in enumerate(cell.idx)) for c in range(len(rows[0]))])
    return out


# THE PRINCIPLE OF THE TRANSFER, stated once: data are transferred in the form in which the receiving side imposes
# them. Essential (Dirichlet) data are imposed nodally, so the receiving side evaluates the partner's own degree-k
# field at its own interface nodes (order k + 1, no boundary layer at the interface ends); natural (Neumann) data
# enter as a functional, so they are carried by the consistent L2 projection onto the receiving side's space (order
# k + 1). A field of degree 0 (constant on each cell) has no value at its cell boundaries, so it is carried by the
# projection for essential data too, and a receiving side of degree 0 takes the cell averages (the L2 projection onto
# P0). On matching meshes the transfer gives the partner's nodal (cell) values.
def apply_trace(x, xp, fp, degree, src_degree, essential, cells, src_cells, arc=None):
    """The partner's data `fp` at its nodes `xp` (Lagrange degree `src_degree` on its declared cells `src_cells`, its
    exports.json "degree" and "cells"; at degree 0 one row per cell, `xp` its cells' vertices) carried onto this
    side's interface nodes `x` (degree `degree`, its own declared interface cells `cells`, index lists into x) by the
    principle above: `essential` (data this side imposes as a Dirichlet condition) by evaluating the partner's own
    field at `x`; otherwise, or when either side is of degree 0, by the consistent L2 projection (project_trace;
    onto a side of degree 0, the cell averages). Positions: along the interface line, one number per node, or in the
    interface plane, a pair of in-plane coordinates per node (the cells then face cells: triangles, quadrilaterals).
    Order degree + 1. `fp` one value per node (cell) or one row of components; the result is a list of x's length,
    or of one entry per cell of `cells` for a side of degree 0 (of rows of fp's columns). A partner of one node (a
    point interface) gives its one value. Cells that do not fit their stated degree, a target beyond the partner's
    cells, are refused (ValueError naming what does not fit). On a circular arc, `arc` = (cx, cy, R) and positions are
    the nodes' (x, y) (_apply_trace_arc: each side read on the arc's normal line)."""
    if arc is not None:
        return _apply_trace_arc(x, xp, fp, degree, src_degree, essential, cells, src_cells, arc)
    k, ks = int(degree), int(src_degree)
    rows = [[float(v) for v in r] if hasattr(r, "__len__") else [float(r)] for r in fp]
    vector = bool(len(fp)) and hasattr(fp[0], "__len__")
    ncomp = len(rows[0]) if rows else 1
    face = any(hasattr(p, "__len__") for p in list(x[:1]) + list(xp[:1]))
    if k == 0 and cells is None:
        raise ValueError("this side's interface: its interface cells are not declared (node index lists in VTK "
                         "order): a side of degree 0 takes one value per cell")
    if len(xp) == 1 and ks != 0:                       # a point interface: its one value
        out = [list(rows[0]) for _ in range(len(cells) if k == 0 else len(x))]
    elif face:
        X = [(float(p[0]), float(p[1])) for p in x]
        Xp = [(float(p[0]), float(p[1])) for p in xp]
        if essential and k > 0 and ks > 0:
            out = _evaluate_face(X, Xp, src_cells, ks, rows)
        else:
            out = _project_face(X, cells, k, Xp, src_cells, ks, rows)
    else:
        xs = [float(v) for v in x]
        P = [float(v) for v in xp]
        cols = []
        for comp in range(ncomp):
            col = [r[comp] for r in rows]
            if essential and k > 0 and ks > 0:
                cols.append(evaluate_trace(P, col, xs, ks, src_cells))
            else:
                cols.append(project_trace(P, col, xs, k, ks, cells, src_cells))
        out = [[cols[c][i] for c in range(ncomp)] for i in range(len(cols[0]))]
    return out if vector else [r[0] for r in out]   # lists (standard library only); a caller wraps them as it needs


# ── THE TRANSFER OF A WHOLE-BODY FIELD BETWEEN TWO MESHES OF ONE BODY ────────────────────────────────────────────
#
# Two sides that occupy the same body (a field coupling: the thermal and the mechanical half of a thermoelastic body)
# exchange whole-body fields on their own meshes. The principle is the one stated above for an interface, by what the
# receiving side does with the data. A FIELD VALUE, data it uses as a field (a temperature in its constitutive law or
# as a coefficient, a displacement or strain it differentiates), is the partner's own field evaluated at its nodes by
# the partner's own cells' shape functions (evaluate_volume; OwnElements.evaluate at one point). A LOAD DENSITY, a
# volume source it integrates against its test functions as given data, is carried by the consistent L2 projection
# onto its own space on its own cells (project_volume): find u_t in V_t with (u_t, phi_i) = (u_s, phi_i) for every
# basis function phi_i of V_t, the integrals exact on the common refinement of the two meshes (each pair of cells
# intersected, the pieces cut into triangles, the conical Gauss rule of the two fields' degree; Farrell et al. 2009
# for the supermesh construction). So the load the receiving side assembles, (u_t, phi_i), is the partner's own field
# integrated against its test functions, and u_t converges at order k + 1 in L2 when the partner's field does
# (Brenner & Scott 2008, sec. 4.4 and 7.1). The integrals are exact on cells that are affine images of their reference
# cell (triangles, parallelograms). A body in the plane (nodes (x, y); triangles and quadrilaterals of 3/6 and 4/9
# nodes, or degree 0, one value per cell); a 3-D body is refused here (no polyhedral intersection is built). On
# matching meshes both give the partner's nodal values. A cell of the receiving side that the partner's cells do not
# cover, past the coordinate identity, is refused, not extrapolated.

def _volume_who(exc):
    """The message of an interface-transfer ValueError, worded for a whole-body field."""
    return ValueError(str(exc).replace("this side's interface cell", "this side's cell")
                      .replace("this side's interface", "this side's body")
                      .replace("the partner's trace", "the partner's field")
                      .replace("its interface cells", "its cells")
                      .replace("interface nodes", "nodes"))


def _plane_points(pts, who):
    out = []
    for p in pts:
        if not hasattr(p, "__len__") or len(p) != 2:
            raise ValueError(f"{who}: a body in the plane has nodes (x, y); a 3-D body's volume transfer is not built "
                             f"here (no polyhedral intersection)")
        out.append((float(p[0]), float(p[1])))
    return out


def project_volume(x, xp, fp, degree, src_degree, cells, src_cells):
    """A LOAD DENSITY carried onto this side's mesh: the consistent L2 projection of the partner's whole-body field
    (`fp` at its nodes `xp`, Lagrange degree `src_degree` on its declared cells `src_cells`, its exports.json "degree"
    and "cells"; at degree 0 one value per cell) onto this side's degree-`degree` space on its own cells `cells` (node
    index lists into its nodes `x`, VTK order), the integrals exact on the common refinement of the two meshes (see
    above). `fp` one value per node (cell) or one row of components; the result is a list of x's length (of rows of
    fp's columns), or of one entry per cell of `cells` at degree 0 (the cell averages). Pure Python."""
    X = _plane_points(x, "this side's body")
    Xp = _plane_points(xp, "the partner's field")
    rows = [[float(v) for v in r] if hasattr(r, "__len__") else [float(r)] for r in fp]
    vector = bool(len(fp)) and hasattr(fp[0], "__len__")
    if cells is None:
        raise ValueError("this side's body: its cells are not declared (node index lists in VTK order)")
    try:
        out = _project_face(X, cells, int(degree), Xp, src_cells, int(src_degree), rows, body=True)
    except ValueError as exc:
        raise _volume_who(exc) from None
    return out if vector else [r[0] for r in out]


def evaluate_volume(x, xp, fp, src_degree, src_cells):
    """A FIELD VALUE carried onto this side's nodes: the partner's own whole-body field (`fp` at its nodes `xp`, degree
    `src_degree` >= 1 on its declared cells `src_cells`) at this side's nodes `x`, each from a partner cell containing
    it (its own shape functions); a node beyond the partner's cells is refused. A field of degree 0 has no value at its
    cell boundaries: it is refused here (project_volume carries it)."""
    if int(src_degree) == 0:
        raise ValueError("the partner's field is of degree 0 (one value per cell): a piecewise-constant field has no "
                         "value at its cell boundaries, so it is projected (project_volume), not evaluated")
    X = _plane_points(x, "this side's body")
    Xp = _plane_points(xp, "the partner's field")
    rows = [[float(v) for v in r] if hasattr(r, "__len__") else [float(r)] for r in fp]
    vector = bool(len(fp)) and hasattr(fp[0], "__len__")
    try:
        out = _evaluate_face(X, Xp, src_cells, int(src_degree), rows)
    except ValueError as exc:
        raise _volume_who(exc) from None
    return out if vector else [r[0] for r in out]


# ── THE SAME ON A CIRCULAR ARC ────────────────────────────────────────────────────────────────────────────────────────
#
# Where the interface is a circular arc about a centre c (declared in config.json "interface" with the arcs of the
# outer "boundary"), positions are the nodes' own (x, y) and the transfer reads each side at its own point on the arc's
# normal line, the ray from c at the angle theta: a side's isoparametric facets lie within O(h^(k+1)) of the arc, not on
# it. Essential data at a receiving node: the partner's own field at the partner's point on the ray through that node
# (on a straight interface that point is the node itself). Natural data: the consistent L2 projection, its integrals
# taken over the arc in theta (ds = R dtheta) on the common refinement of the two sides' cells (the sub-intervals
# between consecutive vertex angles of either), by the (k+2)-point Gauss rule of each, each side read at its own point
# on the ray: the points and weights openPASO's checks integrate with (core.interface_refinement). The projection
# preserves the integral over the arc of what it carries (the constants lie in the target space). A cell whose angle
# about c turns back along it or that subtends half a turn or more, cells that overlap in angle, and a target beyond
# the partner's cells are refused (ValueError naming it): the normal line must meet each side's cells exactly once.

def _wrap_angle(a):
    """An angle in [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class _ArcCell:
    """One declared line cell (VTK order [end, end(, mid)]; degree 0: its two vertices, one value) on a circle about
    `centre`: its angle interval [lo, hi] (lo in [-pi, pi)), sigma = +1 when its angle increases from its first node to
    its second, and its map."""

    def __init__(self, idx, X, degree, ci, centre, who):
        self.idx, self.k, self.ci = [int(i) for i in idx], int(degree), ci
        self.key = (1, 2) if self.k == 0 else cell_key(1, len(self.idx), self.k)
        geo = self.idx[:2] if self.k == 0 else self.idx
        cx, cy = float(centre[0]), float(centre[1])
        self.P = [(float(X[i][0]) - cx, float(X[i][1]) - cy) for i in geo]        # relative to the centre
        e0, e1 = self.P[0], self.P[1]
        cr = lambda a, b: a[0] * b[1] - a[1] * b[0]                              # noqa: E731
        dot = lambda a, b: a[0] * b[0] + a[1] * b[1]                             # noqa: E731
        if len(self.P) == 2:
            g = [cr(e0, e1)]
            halves = [math.atan2(cr(e0, e1), dot(e0, e1))]
        else:
            m = self.P[2]
            A = e0
            B = (-3.0 * e0[0] - e1[0] + 4.0 * m[0], -3.0 * e0[1] - e1[1] + 4.0 * m[1])
            C = (2.0 * e0[0] + 2.0 * e1[0] - 4.0 * m[0], 2.0 * e0[1] + 2.0 * e1[1] - 4.0 * m[1])
            g0, g1, g2 = cr(A, B), 2.0 * cr(A, C), cr(B, C)
            g = [g0, g0 + g1 + g2]
            if g2 != 0.0 and 0.0 < -g1 / (2.0 * g2) < 1.0:
                xs = -g1 / (2.0 * g2)
                g.append(g0 + g1 * xs + g2 * xs * xs)
            halves = [math.atan2(cr(e0, m), dot(e0, m)), math.atan2(cr(m, e1), dot(m, e1))]
        self.sigma = 1.0 if all(v > 0.0 for v in g) else (-1.0 if all(v < 0.0 for v in g) else 0.0)
        self.sweep = sum(halves)
        where = f"{who}: the cell {self.idx}"
        if self.sigma == 0.0:
            raise ValueError(f"{where}: its angle about the arc's centre does not change monotonically along it (the "
                             f"arc's normal lines meet it more than once: its cells are too coarse for the arc)")
        if any((h > 0.0) != (self.sigma > 0.0) or h == 0.0 for h in halves) or abs(self.sweep) >= math.pi:
            raise ValueError(f"{where}: it subtends half a turn or more about the arc's centre (its cells are too "
                             f"coarse for the arc)")
        self.a0 = math.atan2(e0[1], e0[0])
        self.lo = _wrap_angle(self.a0 + min(self.sweep, 0.0))
        self.hi = self.lo + abs(self.sweep)

    def point(self, theta, tol):
        """(xi, (x, y) relative to the centre): where the ray at angle theta meets the cell. Newton's method on
        F(xi) = e_perp . x(xi), safeguarded by bisection on [0, 1] (rtsafe, Numerical Recipes sec. 9.4), stopped when a
        step moves the point by at most the coordinate identity `tol`."""
        st, ct = math.sin(theta), math.cos(theta)
        s = self.sigma

        def at(r):
            phi, dphi = _shape(self.key, (r,))
            x = (sum(p * q[0] for p, q in zip(phi, self.P)), sum(p * q[1] for p, q in zip(phi, self.P)))
            dx = (sum(d[0] * q[0] for d, q in zip(dphi, self.P)), sum(d[0] * q[1] for d, q in zip(dphi, self.P)))
            return x, dx
        r = min(1.0, max(0.0, _wrap_angle(theta - self.a0) / self.sweep))
        lo, hi, dxold = 0.0, 1.0, 1.0
        import sys
        for _ in range(2 * sys.float_info.mant_dig + 2):      # rtsafe: the bracket halves at least every other step
            x, dx = at(r)
            F = s * (-st * x[0] + ct * x[1])
            dF = s * (-st * dx[0] + ct * dx[1])
            if F == 0.0:
                break
            if F < 0.0:
                lo = r
            else:
                hi = r
            newton = r - F / dF if dF != 0.0 else None
            if newton is not None and dF > 0.0 and lo < newton < hi and abs(2.0 * F) <= abs(dxold * dF):
                new = newton
            else:
                new = 0.5 * (lo + hi)
            dxold = new - r
            speed = math.hypot(dx[0], dx[1])
            r = new
            if abs(dxold) * speed <= tol or (hi - lo) * speed <= tol:
                break
        x, _dx = at(r)
        if abs(-st * x[0] + ct * x[1]) > tol or ct * x[0] + st * x[1] <= 0.0:
            raise ValueError(f"the arc's normal line at the angle {theta:.6g} meets the cell {self.idx} nowhere")
        return r, x

    def basis(self, xi):
        """Its basis functions at the local coordinate xi (degree 0: its one function)."""
        return [1.0] if self.k == 0 else _shape(self.key, (xi,))[0]

    def value(self, rows, xi):
        """Its field at the local coordinate xi: its own row (degree 0), or its basis times its nodal rows."""
        if self.k == 0:
            return list(rows[self.ci])
        phi = self.basis(xi)
        return [sum(phi[a] * rows[i][c] for a, i in enumerate(self.idx)) for c in range(len(rows[0]))]


def _arc_cells(X, cells, degree, centre, radius, who):
    """[_ArcCell] of declared line cells on the arc, sorted by angle; ValueError naming a cell the arc's normal lines
    do not meet exactly once, two cells that overlap in angle, or cells that are not declared."""
    if cells is None:
        raise ValueError(f"{who}: its interface cells are not declared (node index lists in VTK order)")
    out = []
    for ci, c in enumerate(cells):
        c = [int(i) for i in c]
        if not c or min(c) < 0 or max(c) >= len(X):
            raise ValueError(f"{who}: the cell {c} names a node outside its {len(X)} interface nodes")
        out.append(_ArcCell(c, X, degree, ci, centre, who))
    out.sort(key=lambda e: e.lo)
    at = _arc_tol(X, centre, radius) / float(radius)
    run = -math.inf
    for i, e in enumerate(out):
        if i and e.lo < run - at:
            raise ValueError(f"{who}: two of its cells overlap along the arc near the angle {e.lo:.6g} (the arc's "
                             f"normal line meets both)")
        run = max(run, e.hi)
    if out and out[0].lo + 2.0 * math.pi < run - at:
        raise ValueError(f"{who}: two of its cells overlap along the arc near the angle {out[0].lo:.6g}")
    return out


def _arc_tol(X, centre, radius):
    """The coordinate identity (absolute) of points on an arc: coord_tol of the arc's radius as its extent and of
    the points' and the centre's coordinates."""
    return coord_tol(None, float(radius), [p[:2] for p in X] + [centre])


def _covering(cells, theta, at):
    """The cell whose angle interval holds theta (within `at`), and theta shifted by a turn into its interval."""
    for e in cells:
        for s in (0.0, -2.0 * math.pi, 2.0 * math.pi):
            if e.lo - at <= theta + s <= e.hi + at:
                return e, min(e.hi, max(e.lo, theta + s))
    return None, None


def arc_quadrature(x, cells, degree, xp, src_cells, src_degree, arc):
    """The common refinement of two sides' cells on a circular arc `arc` = (cx, cy, R) and its (k+2)-point Gauss rule
    in theta (k the larger degree), weights times R: a list of (theta, weight, target cell, its local coordinate, its
    point (x, y), source cell, its local coordinate, its point) per Gauss point, the cells as indices into `cells` and
    `src_cells` (node index lists into the 2-D points x and xp). ValueError where the source's cells do not cover a
    target cell, or as _arc_cells."""
    cx, cy, R = float(arc[0]), float(arc[1]), float(arc[2])
    tol = max(_arc_tol(x, (cx, cy), R), _arc_tol(xp, (cx, cy), R))
    at = tol / R
    tgt = _arc_cells(x, cells, degree, (cx, cy), R, "this side's interface")
    src = _arc_cells(xp, src_cells, src_degree, (cx, cy), R, "the partner's trace")
    k = max(int(degree), int(src_degree))
    pts, wts = _gauss_01(k + 2)
    out = []
    for T in tgt:
        covered = 0.0
        for S in src:
            for s in (-2.0 * math.pi, 0.0, 2.0 * math.pi):
                lo, hi = max(T.lo, S.lo + s), min(T.hi, S.hi + s)
                if hi - lo <= at:
                    continue
                covered += hi - lo
                for p, w in zip(pts, wts):
                    th = lo + p * (hi - lo)
                    rt, xt = T.point(th, tol)
                    rs, xs = S.point(th - s, tol)
                    out.append((th, w * (hi - lo) * R, T.ci, rt, (xt[0] + cx, xt[1] + cy), S.ci, rs,
                                (xs[0] + cx, xs[1] + cy)))
        if abs(covered - (T.hi - T.lo)) > at:
            raise ValueError(f"this side's interface cell {T.idx} lies beyond the partner's cells: they cover "
                             f"{covered / (T.hi - T.lo):.12g} of its angle (a target beyond the partner's cells is "
                             f"refused, not extrapolated)")
    return out


def _evaluate_arc(x, xp, src_cells, src_degree, rows, arc):
    """The partner's own field at this side's nodes x on the arc: at the partner's point on the arc's normal line
    through each node (the ray from the centre), by its own cell's shape functions there."""
    cx, cy, R = float(arc[0]), float(arc[1]), float(arc[2])
    tol = max(_arc_tol(x, (cx, cy), R), _arc_tol(xp, (cx, cy), R))
    src = _arc_cells(xp, src_cells, src_degree, (cx, cy), R, "the partner's trace")
    out = []
    for p in x:
        th = math.atan2(float(p[1]) - cy, float(p[0]) - cx)
        S, ths = _covering(src, th, tol / R)
        if S is None:
            raise ValueError("the partner's trace: the arc's normal line through the point (" + ", ".join(
                f"{float(c):.6g}" for c in p) + ") meets none of its cells (refused, not extrapolated)")
        xi, _pt = S.point(ths, tol)
        out.append(S.value(rows, xi))
    return out


def _project_arc(x, cells, degree, xp, src_cells, src_degree, rows, arc):
    """The consistent L2 projection, onto this side's degree-`degree` space on its declared arc cells, of the partner's
    field, its integrals over the arc on the common refinement (arc_quadrature): rows at this side's nodes, or one row
    per cell at degree 0 (its averages over the arc)."""
    R = float(arc[2])
    if int(src_degree) == 0 and len(rows) != len(src_cells):
        raise ValueError(f"the partner's trace is of degree 0 and has {len(rows)} rows for its {len(src_cells)} cells "
                         f"(one per cell)")
    tgt = {e.ci: e for e in _arc_cells(x, cells, degree, (arc[0], arc[1]), R, "this side's interface")}
    src = {e.ci: e for e in _arc_cells(xp, src_cells, src_degree, (arc[0], arc[1]), R, "the partner's trace")}
    ncomp = len(rows[0])
    p0 = int(degree) == 0
    b = [[0.0] * ncomp for _ in range(len(cells) if p0 else len(x))]
    M = [dict() for _ in x]
    meas = [0.0] * len(cells)
    for _th, w, ti, rt, _xt, si, rs, _xs in arc_quadrature(x, cells, degree, xp, src_cells, src_degree, arc):
        us = src[si].value(rows, rs)
        if p0:
            meas[ti] += w
            for c in range(ncomp):
                b[ti][c] += w * us[c]
            continue
        T = tgt[ti]
        phi = T.basis(rt)
        for a, ia in enumerate(T.idx):
            f = w * phi[a]
            for c in range(ncomp):
                b[ia][c] += f * us[c]
            row = M[ia]
            for c_, ib in enumerate(T.idx):
                row[ib] = row.get(ib, 0.0) + f * phi[c_]
    if p0:
        return [[v / meas[ci] for v in b[ci]] for ci in range(len(cells))]
    if any(not r for r in M):
        _i = next(i for i, r in enumerate(M) if not r)
        raise _no_cell_stop(sum(1 for r in M if not r), len(x), bool(cells), tuple(x[_i]))
    cols = _spd_solve(M, [[b[i][c] for i in range(len(x))] for c in range(ncomp)])
    return [[cols[c][i] for c in range(ncomp)] for i in range(len(x))]


def _apply_trace_arc(x, xp, fp, degree, src_degree, essential, cells, src_cells, arc):
    """apply_trace on a circular arc `arc` = (cx, cy, R): positions are the nodes' (x, y)."""
    k, ks = int(degree), int(src_degree)
    rows = [[float(v) for v in r] if hasattr(r, "__len__") else [float(r)] for r in fp]
    vector = bool(len(fp)) and hasattr(fp[0], "__len__")
    X = [(float(p[0]), float(p[1])) for p in x]
    Xp = [(float(p[0]), float(p[1])) for p in xp]
    if k == 0 and cells is None:
        raise ValueError("this side's interface: its interface cells are not declared (node index lists in VTK "
                         "order): a side of degree 0 takes one value per cell")
    if essential and k > 0 and ks > 0:
        out = _evaluate_arc(X, Xp, src_cells, ks, rows, arc)
    else:
        out = _project_arc(X, cells, k, Xp, src_cells, ks, rows, arc)
    return out if vector else [r[0] for r in out]
