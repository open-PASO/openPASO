"""FEBio 4 VECTOR participant for the openPASO `couple` driver.

Plane-strain linear elasticity -div(sigma(u)) = b (b: B_SRC) on ONE rectangle,
split from its partner by the line config.json declares, x = IFACE_X. Both
channels carry a VECTOR:

    values        = displacement u = (u_x, u_y) at the interface nodes
    normal_fluxes = interface traction export (SIGN CONVENTION below)

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (`{}` on iteration 1: the fallbacks below), writes a FEBio 4.0
deck, runs `febio4 -i deck.feb`, parses the ASCII <logfile>, writes
exports.json LAST.

PLANE STRAIN IN A 3-D CODE: ONE layer of hex8 (DEGREE 1) or hex27 (DEGREE 2) of
thickness ZTHICK, u_z = 0 on EVERY node (on the boundary nodes alone it is not
plane strain, and FEBio says nothing). FEBio's hex27 order: corners, edge
midpoints (4 bottom, 4 top, 4 vertical), side-face centres, bottom, top,
centre.

SIGN CONVENTION: q_out = -(sigma . n_own), n_own = S * e_AX. The two sides'
exports cancel componentwise; the NEUMANN side applies the partner's numbers UNCHANGED
(its boundary term is +(sigma . n_own) . v = +q_out_partner . v).

THE TRACTION EXPORT IS THE CONSISTENT (REACTION) TRACTION, PER NODE:

    int_Gamma q . phi_i ds = -R_i / ZTHICK,     R = A u_h - b (UNCONSTRAINED)

solved with the trace mass matrix (openpaso_density); Gamma is the slab's interface FACE, whose integral is
ZTHICK times the line's, and R sums a node's z-layers.
On the Dirichlet side FEBio's node log "Rx", "Ry" is that residual at the
PRESCRIBED dofs, but a <nodal_load> never reaches it there: the body
force's consistent nodal load is subtracted by hand, the array the deck carries
(a <body_load> does reach it: nothing comes off then). The two interface CORNERS
lie on the outer boundary too: their rows are dropped, each corner value the
degree-k polynomial through the next k + 1 nodes. The Neumann side cannot use
the reaction (FEBio reports Rx = Ry = 0 at free dofs): it exports the density of
-Fc, the consistent nodal force it built from the partner's traction.

LOADS ARE CONSISTENT NODAL FORCES, <nodal_load type="nodal_force"> through vec3
NodeData maps: the partner's traction as int_Gamma t_h . phi_i ds, B_SRC (a
force per unit VOLUME; ZTHICK cancels) as int_Omega b . phi_i dV.

APPROXIMATED: `isotropic elastic` is St.Venant-Kirchhoff, linear only as
|grad u| -> 0. The recovered traction has a floor near 1e-7 relative: with
FEBio as the DIRICHLET side ask `couple` for no tolerance below 1e-7.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, the material, the outer displacement, the body force) come from config.json alone, read by the served
#    block THE PROBLEM'S DATA below, and a datum config.json does not state stops this script before it solves,
#    naming the key. As shipped this is the LEFT / Dirichlet side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import u, export traction) | "neumann"
PARTNER   = "right"       # SETTING: the partner's `name` in your couple(...) call
ZTHICK    = 0.07          # SETTING: the slab's thickness in z; ANY positive value (plane strain: the problem is 2-D)
NX, NY    = 26, 26        # SETTING: this subdomain's OWN mesh; need not match the partner (nx, ny per level)
UI_X, UI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface displacement
TI_X, TI_Y = 0.0, 0.0     # SETTING: iteration-1 fallback interface traction export
FEBIO     = "febio4"      # SETTING: the FEBio binary path `discover(query='list')` prints
LINSOLVE  = "skyline"     # SETTING: this install's default; NOT "pardiso"
# ─────────────────────────────────────────────────────────────────────────

# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served): x0, x1, y0, y1, the interface (the block below), E and
#    nu (or lam and mu), u_outer (the outer-data block below), source_ux, source_uy (in x, y), read through
#    openpaso_interface.problem_data. It sets X0, X1, Y0, Y1, E_MOD, NU, U_OUTER and B_SRC (the body force per unit
#    volume; FEBio's own <body_load type="body force"> with force f solves
#    -div sigma = -density * f: f = -b / density).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
_C = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _C.update(**json.loads(_txt or "{}"))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_C):
    raise SystemExit(retired_stop(_C))
from openpaso_interface import problem_data
try:
    _D = problem_data(_C, need=("box", "material", "body_force", "u_outer"),
                      kinematics=("small_strain", "finite_strain"))
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
# ── THE INTERFACE (served): config.json's, read as openPASO's checks read it: one whole box edge. None declared:
#    the n = 1 case (no imports, no exports, NO_INTERFACE; field and cells files).
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_C)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _C.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
if str(_C.get("side", "")).strip().lower() in ("dirichlet", "neumann"):
    SIDE = str(_C["side"]).strip().lower()
PARTNER = str(_C.get("partner") or PARTNER).strip()
if "E" in _D:
    E_MOD, NU = _D["E"], _D["nu"]
else:
    _l, _m = _D["lam"], _D["mu"]
    E_MOD, NU = _m * (3 * _l + 2 * _m) / (_l + _m), _l / (2 * (_l + _m))
U_OUTER = _C.get("u_outer")
_bx, _by = (compile(str(_C[_k]).replace("^", "**"), _k, "eval") for _k in ("source_ux", "source_uy"))


def B_SRC(x, y):
    """The body force config.json states, (b_x, b_y) at NumPy arrays x, y."""
    env = {_n: getattr(np, _n) for _n in ("pi", "sin", "cos", "exp", "sqrt", "abs", "log", "tanh")}
    env.update(x=x, y=y)
    return (eval(_bx, {"__builtins__": {}}, env) + 0.0 * x, eval(_by, {"__builtins__": {}}, env) + 0.0 * x)


print(_D["said"])

LAM = E_MOD * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))   # plane strain
MU = E_MOD / (2.0 * (1.0 + NU))

AX = 0 if IFACE_AXIS == "x" else 1         # the coordinate the interface FIXES
AL = 1 - AX                                # the coordinate that RUNS ALONG it
LO, HI = (X0, X1) if AX == 0 else (Y0, Y1)         # this subdomain, across the interface
ALO, AHI = (Y0, Y1) if AX == 0 else (X0, X1)       # this subdomain, along it
ON_RIGHT = abs(IFACE_X - HI) < abs(IFACE_X - LO) if COUPLED else None   # interface at this side's MAX of that axis?
OUTER_X = (LO if ON_RIGHT else HI) if COUPLED else None   # the opposite face, on the same axis
S = (1.0 if ON_RIGHT else -1.0) if COUPLED else None     # outward normal at interface = S * e_AX
from openpaso_interface import coord_tol   # the coordinate identity of the print digits config.json declares
TOL = coord_tol(_C.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
# ── THE OUTER DATA (served): U_OUTER (config.json "u_outer") in the problem file's form, read by openpaso_interface.
#    outer_data, the one reader: OUTER maps each outer edge (left, right, bottom, top: the box's edges less the
#    interface) to a function of (x, y) giving (u_x, u_y), or to None where the edge is traction free; an edge the
#    per-edge data do not name stops this script. END_HELD: whether the outer condition holds each of the interface's
#    two ends (at ALO and AHI along it).
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _C.get("print_digits"))
try:
    OUTER = outer_data(U_OUTER, OUTER_PIECES, ncomp=2, key="u_outer", interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("traction free" if _g is None else "held")
                                        for _p, _g in OUTER.items()))
END_HELD = ((OUTER.get(("bottom", "left")[AX]) is not None, OUTER.get(("top", "right")[AX]) is not None)
            if COUPLED else (False, False))

DECK = "cpl.feb"
LOG_U = "cpl_u.csv"        # ux, uy at the interface nodes
LOG_F = "nodal_out.csv"    # x;y;z;ux;uy;uz over the WHOLE mesh (the field dump reads it)
LOG_R = "cpl_r.csv"        # Rx, Ry at the interface nodes (Dirichlet side)
LOG_E = "cpl_e.csv"        # sx, sxy per element (Neumann side)


# ── THE PER-LEVEL RULE (served). config.json {"level": k, "nx": .., "ny": .., "degree": ..}: the dumps carry k.
_cfg = _C   # read and checked above
try:
    LEVEL, NX, NY = (int(_cfg.get(k, v)) for k, v in (("level", 1), ("nx", NX), ("ny", NY)))
except (ValueError, TypeError) as _cfg_exc:
    raise SystemExit(f"config.json / OPENPASO_CONFIG_JSON: level, nx, ny or degree could not be read "
                     f"({_cfg_exc!r}); nothing was solved")
from openpaso_interface import declared_degree, refuse_unserved_element
DEGREE, _why_deg = declared_degree(_cfg)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is config.json's. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (hex8) and 2 (hex27); nothing was solved")
refuse_unserved_element(_cfg)



# ── imports

def _partner_block(imp):
    """The partner's block from imports.json, by the name the driver actually used."""
    if not isinstance(imp, dict) or not imp:
        return None
    if PARTNER in imp:
        return imp[PARTNER] or None
    others = [k for k in imp if isinstance(imp.get(k), dict)]
    if len(others) == 1:     # named differently in couple(...) than here: read it, say so
        import sys as _sys
        print(f"NOTE: PARTNER is {PARTNER!r}; imports.json is keyed {others[0]!r}: "
              f"reading that block.", file=_sys.stderr)
        return imp[others[0]] or None
    if others:
        raise SystemExit(f"imports.json holds blocks named {others} and none is "
                         f"PARTNER={PARTNER!r}: set PARTNER to the partner's name "
                         f"in your couple(...) call.")
    return None


def read_imports():
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        return _partner_block(json.loads(p.read_text() or "{}"))
    except json.JSONDecodeError:
        return None


def sample(imp, key, fallback, y):
    """The partner's VECTOR data at THIS side's interface points y, (len(y), ncomp), on both sides' declared cells."""
    fb = np.asarray(fallback, float).ravel()
    if not imp or not imp.get("coordinates"):
        return np.tile(fb, (len(y), 1))
    ys = np.array([c[AL] for c in imp["coordinates"]], float)   # the coordinate ALONG the interface
    vs = np.asarray(imp.get(key) or [], float)
    if vs.ndim == 1:
        vs = vs.reshape(-1, 1)
    if vs.shape[0] != ys.size or vs.shape[1] != fb.size:
        return np.tile(fb, (len(y), 1))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp["degree"], essential=(key == "values"), cells=iface_cells,
                                  src_cells=imp["cells"]), float).reshape(len(y), -1)


# Uses: the box, NX, NY, DEGREE, ZTHICK, E_MOD, NU, B_SRC, OUTER, FACE_OF, TOL, AX, IFACE_X and COUPLED.
# Its deck writer writes FEBio XML (<febio_spec version="4.0">): the knowledge tool serves its grammar with
# topic 'physics', solver 'febio' and physics 'elasticity'.
# Leaves:
#   `Mesh`  a class of this side's slab: the served lines make one with no argument and read its members (listed at
#     the end of this file), xyz the node coordinates by FEBio's node id from 1 (row 0 unused) and m_z the 1-D mass
#     matrix of the degree-DEGREE elements on the z-levels among them.
# The lines after it stop when imports.json holds several blocks and none is PARTNER's, or when this side's nodes do not
# cover the declared interface from end to end, once.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def _n(v):
    """Full-precision XML number. NEVER use repr()/!r: numpy 2 scalars
    stringify as 'np.float64(0.0)' and FEBio rejects the deck."""
    return format(float(v), ".17g")


def u_dirichlet(x, y):
    """The prescribed displacement at points of the held outer edges: each point's held edge's data (OUTER)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ux, uy = np.zeros(x.shape), np.zeros(y.shape)
    for _p, _g in OUTER.items():
        if _g is not None:
            _on = np.abs((x, y)[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) <= TOL
            ux[_on], uy[_on] = _g(x[_on], y[_on])
    return ux, uy


# ------------------------------------------------------------------- mesh
class Mesh:
    """One layer of hex8 (DEGREE 1) or hex27 (DEGREE 2) over [X0,X1] x [Y0,Y1] x [0,ZTHICK]. 1-based ids.

    The nodes form a lattice of DEGREE*NX+1 by DEGREE*NY+1 points in the plane and DEGREE+1 z-levels; an
    element is the (DEGREE+1)^3 lattice block it spans, its nodes listed in FEBio's order (ref)."""

    # FEBio's node order, built from DEGREE: the 8 corners (z=0 face counter-clockwise, then z=ZTHICK), and at
    # DEGREE 2 (FECore FEHex27) the midpoints of 12 edges (4 bottom, 4 top, 4 vertical), of 4 side faces, of the
    # bottom and top faces, and of the body: each node the mean of the corners it is listed with.
    _C8 = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    _MID = ([(a, (a + 1) % 4) for a in range(4)] + [(4 + a, 4 + (a + 1) % 4) for a in range(4)]
            + [(a, a + 4) for a in range(4)] + [(a, (a + 1) % 4, 4 + (a + 1) % 4, 4 + a) for a in range(4)]
            + [(0, 1, 2, 3), (4, 5, 6, 7), tuple(range(8))])

    @classmethod
    def ref(cls, P):
        """Lattice offsets (0..P per axis) of an element's nodes, in FEBio's order."""
        groups = [(a,) for a in range(8)] + (cls._MID if P == 2 else [])
        return [tuple(sum(P * cls._C8[a][d] for a in g) // len(g) for d in range(3)) for g in groups]

    def __init__(self):
        P = DEGREE
        MX, MY, NZL = P * NX, P * NY, P + 1
        self.xs = np.linspace(X0, X1, MX + 1)
        self.ys = np.linspace(Y0, Y1, MY + 1)
        self.zs = np.linspace(0.0, ZTHICK, NZL)

        # NODE NUMBERING IS A PERFORMANCE DECISION, NOT A COSMETIC ONE.
        # FEBio numbers equations in node order and the fallback direct solver
        # is `skyline`, whose cost is O(n * bandwidth^2). Numbering the slab
        # layer-by-layer (all of z=0, then all of z=ZTHICK) puts the nodes
        # of every through-thickness edge a whole layer apart, which on a 64x64
        # mesh is a bandwidth of ~12700 dofs and a solve that does not finish.
        # Running the THICKNESS index fastest, then the shorter in-plane
        # direction, keeps the bandwidth at a few rows of the shorter direction.
        fast_i = NX <= NY
        if fast_i:
            def nid(i, j, k):
                return 1 + k + NZL * i + NZL * (MX + 1) * j
        else:
            def nid(i, j, k):
                return 1 + k + NZL * j + NZL * (MY + 1) * i

        self.nid = nid
        self.nodes = [(nid(i, j, k), self.xs[i], self.ys[j], self.zs[k])
                      for k in range(NZL) for j in range(MY + 1)
                      for i in range(MX + 1)]
        self.nodes.sort()
        self.xyz = np.zeros((len(self.nodes) + 1, 3))     # 1-based lookup
        for (n, x, y, z) in self.nodes:
            self.xyz[n] = (x, y, z)
        self.elems = []
        e = 1
        for j in range(NY):
            for i in range(NX):
                self.elems.append((e, [nid(P * i + a, P * j + b, c) for a, b, c in self.ref(P)]))
                e += 1
        # the column of elements that touches the interface, in ascending y
        i_col = NX - 1 if ON_RIGHT else 0
        self.iface_elems = [1 + i_col + NX * j for j in range(NY)]

        # the outer edges OUTER holds (each a face of the slab)
        outer = set()
        for _p, _g in OUTER.items():
            if _g is None:
                continue
            _a, _e = FACE_OF[_p]
            for k in range(NZL):
                if _a == 0:
                    outer.update(nid(0 if _e == 0 else MX, j, k) for j in range(MY + 1))
                else:
                    outer.update(nid(i, 0 if _e == 0 else MY, k) for i in range(MX + 1))
        self.outer = sorted(outer)
        # the interface face is the tensor product of the along-interface lattice ys and the z-levels zs:
        # its 1-D mass matrices (degree DEGREE, exact Gauss) give the nodal weights and the consistent forces
        self.m_along = self._mass1d(self.ys)
        self.m_z = self._mass1d(self.zs)

    @staticmethod
    def _lag(t, nodes):
        """1-D Lagrange basis on the reference nodes `nodes` at points t: (values, derivatives), (len(t), len(nodes))."""
        t = np.atleast_1d(np.asarray(t, float))
        V = np.ones((t.size, len(nodes)))
        D = np.zeros((t.size, len(nodes)))
        for a, xa in enumerate(nodes):
            for b, xb in enumerate(nodes):
                if b == a:
                    continue
                f = (t - xb) / (xa - xb)
                D[:, a] = D[:, a] * f + V[:, a] / (xa - xb)
                V[:, a] *= f
        return V, D

    def _mass1d(self, s):
        """The 1-D mass matrix of the degree-DEGREE Lagrange elements on the lattice coordinates s."""
        P = DEGREE
        g, w = np.polynomial.legendre.leggauss(P + 2)
        ref = np.linspace(-1.0, 1.0, P + 1)
        Nq, _ = self._lag(g, ref)
        M = np.zeros((len(s), len(s)))
        for e in range(0, len(s) - 1, P):
            h = s[e + P] - s[e]
            M[e:e + P + 1, e:e + P + 1] += 0.5 * h * (Nq.T * w) @ Nq
        return M

    # ---- interface surface integrals -----------------------------------
    def iface_weights(self):
        """w[node] = int_Gamma phi_node dA over the interface face."""
        w = np.zeros(len(self.nodes) + 1)
        wa, wz = self.m_along.sum(1), self.m_z.sum(1)
        for j, ids in enumerate(self.iface_pair):
            for k, n in enumerate(ids):
                w[n] = wa[j] * wz[k]
        return w

    def iface_mass_apply(self, t_node):
        """F_i = int_Gamma t_h . phi_i dA with t_h the interpolant (degree DEGREE) of the nodal traction
        samples: the consistent nodal force vector, i.e. exactly `inner(g, v) * ds` of the FEniCSx/scikit-fem
        siblings. t_node maps node id -> (tx, ty), equal on the z-layers of one point. Returns node id -> (Fx, Fy)."""
        F = np.zeros((len(self.nodes) + 1, 2))
        T = np.array([t_node[ids[0]] for ids in self.iface_pair], float)      # (MY + 1, 2)
        Fa, wz = self.m_along @ T, self.m_z.sum(1)
        for j, ids in enumerate(self.iface_pair):
            for k, n in enumerate(ids):
                F[n] = Fa[j] * wz[k]
        return F

    # ---- volume integral of the body force -----------------------------
    def body_load(self):
        """F_i = int_Omega B_SRC . phi_i dV over the elements: the consistent nodal force vector of the body
        force, i.e. exactly `inner(b, v) * dx` of the FEniCSx/scikit-fem siblings.

        Tensor Gauss with DEGREE+2 points per direction (3 for hex8, 4 for hex27) on the straight-sided
        elements: b times a shape function is integrated exactly for a source polynomial up to degree
        DEGREE+3 per direction. Returns a (nnodes + 1, 2) array indexed by node id, so row 0 is the 1-based
        padding row and stays zero. B_SRC may return arrays (the documented contract) or two plain floats
        (a constant body force); both broadcast."""
        P = DEGREE
        conn = np.array([c for (_, c) in self.elems], dtype=int)       # (ne, (P+1)^3)
        X = self.xyz[conn]                                             # (ne, nen, 3)
        lo, hi = X.min(axis=1), X.max(axis=1)                          # each element is an axis-aligned box
        g, w = np.polynomial.legendre.leggauss(P + 2)
        Nq, _ = self._lag(g, np.linspace(-1.0, 1.0, P + 1))            # (ng, P + 1)
        off = np.array(self.ref(P))                                    # (nen, 3) lattice offsets
        Fx = np.zeros(len(self.nodes) + 1)
        Fy = np.zeros(len(self.nodes) + 1)
        jac = np.prod(0.5 * (hi - lo), axis=1)                         # (ne,)
        for a in range(len(g)):
            for b in range(len(g)):
                for c in range(len(g)):
                    N = Nq[a, off[:, 0]] * Nq[b, off[:, 1]] * Nq[c, off[:, 2]]      # (nen,)
                    r = np.array([g[a], g[b], g[c]])
                    xg = lo + 0.5 * (r + 1.0) * (hi - lo)                           # (ne, 3)
                    dv = jac * (w[a] * w[b] * w[c])
                    bx, by = B_SRC(xg[:, 0], xg[:, 1])
                    np.add.at(Fx, conn, N[None, :] * (np.broadcast_to(np.asarray(bx, float), dv.shape) * dv)[:, None])
                    np.add.at(Fy, conn, N[None, :] * (np.broadcast_to(np.asarray(by, float), dv.shape) * dv)[:, None])
        return np.column_stack([Fx, Fy])


# -------------------------------------------------------------- deck text
def write_deck(mesh, u_if, f_if, f_bd):
    """u_if: node id -> (ux, uy) for the interface Dirichlet set (dirichlet
    side). f_if: node id -> (Fx, Fy) consistent nodal forces (neumann side).
    f_bd: the body force's consistent nodal forces as a (nnodes + 1, 2) array
    indexed by node id, or None when B_SRC is identically zero — in which case
    no map and no load are written at all and the deck is the one this file
    produced before B_SRC existed."""
    ux_o, uy_o = u_dirichlet(mesh.xyz[mesh.outer, 0], mesh.xyz[mesh.outer, 1])
    L = ['<?xml version="1.0" encoding="ISO-8859-1"?>',
         '<febio_spec version="4.0">',
         '  <Module type="solid"/>',
         '  <Control><analysis>STATIC</analysis><time_steps>1</time_steps>'
         '<step_size>1</step_size>'
         '<solver type="solid"><symmetric_stiffness>symmetric'
         # FEBio's STOPPING TESTS, stated settings of this run, FEBio's own values (FESolidSolver2): they decide when
         # FEBio's Newton iteration stops, and no openPASO verdict (openPASO's checks judge the result). It stops when
         # the displacement increment is at most dtol of the displacement (||du||^2 <= dtol^2 ||U||^2) and the energy of
         # the increment at most etol of the first one (|du . R| <= etol |u_1 . R_0|); rtol 0 turns the residual test
         # off; min_residual ends a step whose squared residual lies below it. Measured: a step with no
         # load has a residual of round-off (squared 9.8e-26) and converges only by that floor (with min_residual 0 no
         # step converged: the increment stalls at round-off, |du| about 1.4e-15); below an amplitude of about 3e-8 the
         # squared residual after one step lies under the floor too (1.8e-24 at 1e-7), so FEBio returns the linearised
         # solution there, not the St. Venant-Kirchhoff one, which it resolves at 1e-5 (field 1.006e-5 off the linear one)
         '</symmetric_stiffness><dtol>1e-12</dtol><etol>1e-12</etol>'
         '<rtol>0</rtol><min_residual>1e-20</min_residual>'
         # full Newton (no quasi-Newton updates) at every degree
         + '<qn_method type="BFGS"><max_ups>0</max_ups></qn_method>'
         + f'<linear_solver type="{LINSOLVE}"/></solver></Control>',
         '  <Globals><Constants><T>0</T><R>0</R><Fc>0</Fc></Constants></Globals>',
         f'  <Material><material id="1" name="Mat" type="isotropic elastic">'
         f'<density>1</density><E>{_n(E_MOD)}</E><v>{_n(NU)}</v>'
         f'</material></Material>',
         '  <Mesh>',
         '    <Nodes name="Object1">']
    L += [f'      <node id="{n}">{_n(x)},{_n(y)},{_n(z)}</node>'
          for (n, x, y, z) in mesh.nodes]
    L += ['    </Nodes>',
          f'    <Elements type="{"hex8" if DEGREE == 1 else "hex27"}" mat="1" name="Part1">']
    L += [f'      <elem id="{e}">{",".join(str(c) for c in conn)}</elem>'
          for (e, conn) in mesh.elems]
    L += ['    </Elements>',
          '    <NodeSet name="all_nodes">'
          + ",".join(str(n[0]) for n in mesh.nodes) + '</NodeSet>',
          '    <NodeSet name="outer">'
          + ",".join(str(n) for n in mesh.outer) + '</NodeSet>']
    if COUPLED:                  # the n = 1 case has no interface: no set, map, condition, load or log on it
        L += ['    <NodeSet name="iface_free">'
              + ",".join(str(n) for n in mesh.iface_free) + '</NodeSet>',
              '    <NodeSet name="iface_all">'
              + ",".join(str(n) for n in mesh.iface_all) + '</NodeSet>']
    L += ['  </Mesh>',
          '  <MeshDomains><SolidDomain name="Part1" mat="Mat"/></MeshDomains>',
          '  <MeshData>']
    # PER-NODE maps. `lid` is the 1-based index INTO THE NODE SET as it was
    # declared above — NOT the node id.
    for name, col in (("ox_map", ux_o), ("oy_map", uy_o)):
        L.append(f'    <NodeData name="{name}" node_set="outer" '
                 f'data_type="scalar">')
        L += [f'      <node lid="{lid}">{_n(v)}</node>'
              for lid, v in enumerate(col, 1)]
        L.append('    </NodeData>')
    if not COUPLED:
        pass
    elif SIDE == "dirichlet":
        for name, comp in (("ix_map", 0), ("iy_map", 1)):
            L.append(f'    <NodeData name="{name}" node_set="iface_free" '
                     f'data_type="scalar">')
            L += [f'      <node lid="{lid}">{_n(u_if[n][comp])}</node>'
                  for lid, n in enumerate(mesh.iface_free, 1)]
            L.append('    </NodeData>')
    else:
        L.append('    <NodeData name="f_map" node_set="iface_free" '
                 'data_type="vec3">')
        L += [f'      <node lid="{lid}">{_n(f_if[n][0])},{_n(f_if[n][1])},0'
              f'</node>' for lid, n in enumerate(mesh.iface_free, 1)]
        L.append('    </NodeData>')
    if f_bd is not None:
        # The body force, over ALL nodes — including the prescribed ones. At a
        # prescribed dof the load changes nothing (the constraint replaces the
        # equation), but leaving those nodes out would be a DIFFERENT load
        # vector, and this array is also what the reaction export subtracts.
        # `mesh.nodes` in this order IS the all_nodes node set declared above,
        # so lid and node id line up.
        L.append('    <NodeData name="b_map" node_set="all_nodes" '
                 'data_type="vec3">')
        L += [f'      <node lid="{lid}">{_n(f_bd[nd[0]][0])},'
              f'{_n(f_bd[nd[0]][1])},0</node>'
              for lid, nd in enumerate(mesh.nodes, 1)]
        L.append('    </NodeData>')
    L.append('  </MeshData>')

    L += ['  <Boundary>',
          # PLANE STRAIN: u_z = 0 on every node of the single element layer.
          '    <bc name="planar" type="zero displacement" node_set="all_nodes">'
          '<x_dof>0</x_dof><y_dof>0</y_dof><z_dof>1</z_dof></bc>',
          '    <bc name="ox" type="prescribed displacement" node_set="outer">'
          '<dof>x</dof><value lc="1" type="map">ox_map</value>'
          '<relative>0</relative></bc>',
          '    <bc name="oy" type="prescribed displacement" node_set="outer">'
          '<dof>y</dof><value lc="1" type="map">oy_map</value>'
          '<relative>0</relative></bc>']
    if COUPLED and SIDE == "dirichlet":
        L += ['    <bc name="ix" type="prescribed displacement" '
              'node_set="iface_free">'
              '<dof>x</dof><value lc="1" type="map">ix_map</value>'
              '<relative>0</relative></bc>',
              '    <bc name="iy" type="prescribed displacement" '
              'node_set="iface_free">'
              '<dof>y</dof><value lc="1" type="map">iy_map</value>'
              '<relative>0</relative></bc>']
    L.append('  </Boundary>')

    loads = []
    if COUPLED and SIDE == "neumann":
        # APPLY the partner's numbers UNCHANGED, as the consistent nodal force
        # vector of +int_Gamma q_out_partner . v ds (see the header).
        loads += ['    <nodal_load name="iface_f" type="nodal_force" '
                  'node_set="iface_free">',
                  '      <value lc="1" type="map">f_map</value>',
                  '    </nodal_load>']
    if f_bd is not None:
        # A SECOND load, not a merged one. FEBio accumulates every model load
        # into the same residual (FEMechModel::ExternalForces walks the list
        # and each FENodalLoad adds its own values), so the two ADD on the
        # interface nodes they share, and the entry above still carries the
        # partner's numbers verbatim — which is what makes the deck auditable
        # against the coupling contract.
        loads += ['    <nodal_load name="body_f" type="nodal_force" '
                  'node_set="all_nodes">',
                  '      <value lc="1" type="map">b_map</value>',
                  '    </nodal_load>']
    if loads:
        L += ['  <Loads>'] + loads + ['  </Loads>']

    L += ['  <LoadData><load_controller id="1" type="loadcurve">'
          '<interpolate>LINEAR</interpolate><extend>CONSTANT</extend>'
          '<points><pt>0,0</pt><pt>1,1</pt></points>'
          '</load_controller></LoadData>',
          '  <Output><logfile>',
          f'    <node_data data="ux;uy" delim="," file="{LOG_U}" '
          f'node_set="{"iface_all" if COUPLED else "all_nodes"}"/>',
          f'    <node_data data="x;y;z;ux;uy;uz" delim="," file="{LOG_F}"/>']
    if not COUPLED:
        pass
    elif SIDE == "dirichlet":
        L.append(f'    <node_data data="Rx;Ry" delim="," file="{LOG_R}" '
                 f'node_set="iface_all"/>')
    else:
        L.append(f'    <element_data data="sx;sxy" delim="," file="{LOG_E}"/>')
    L += ['  </logfile></Output>', '</febio_spec>']
    Path(DECK).write_text("\n".join(L) + "\n")


# ------------------------------------------------------------ log parsing
def parse_log(path, ncol):
    """FEBio ASCII logfile: '*Step ...' / '*Data =' blocks, then 'id,v1,v2,...'.
    Returns {node id: (v1, ..., vncol)} for the LAST step in the file."""
    out = {}
    txt = Path(path).read_text()
    blocks = txt.split("*Step")
    body = blocks[-1] if len(blocks) > 1 else txt
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("*"):
            continue
        parts = line.split(",")
        if len(parts) < ncol + 1:
            continue
        try:
            out[int(float(parts[0]))] = tuple(float(p) for p in parts[1:ncol + 1])
        except ValueError:
            continue
    return out
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ── run
mesh = Mesh()
imp = read_imports() if COUPLED else None
# THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this block: from mesh.xyz, not the hole.
#    y_if: the bottom z-level's nodes on x = IFACE_X, along it; iface_pair[j]: the ids at y_if[j] of every z-level,
#    bottom first; interior_j: the points no outer value holds (END_HELD); iface_free: their ids.
mesh.y_if, mesh.iface_pair, mesh.iface_all, mesh.interior_j, mesh.iface_free = [], [], [], [], []   # n = 1: none
if COUPLED:
    from openpaso_interface import interface_nodes
    _P = np.asarray(mesh.xyz[1:], float)              # node id n is row n - 1
    _on = np.where(np.abs(_P[:, 0] - IFACE_X) <= TOL)[0]
    _bot = _on[np.abs(_P[_on, 2] - _P[:, 2].min()) <= TOL]
    mesh.y_if = np.asarray(interface_nodes(_P[_bot, :2], TOL, 0, IFACE_X, (Y0, Y1))[1], float)
    for _y in mesh.y_if:
        _at = _on[np.abs(_P[_on, 1] - _y) <= TOL]
        mesh.iface_pair.append(tuple(int(_r) + 1 for _r in _at[np.argsort(_P[_at, 2])]))
    mesh.iface_all = [n for pair in mesh.iface_pair for n in pair]
    mesh.interior_j = [j for j, _y in enumerate(mesh.y_if) if not ((abs(_y - Y0) <= TOL and END_HELD[0])
                                                                 or (abs(_y - Y1) <= TOL and END_HELD[1]))]
    mesh.iface_free = [n for j in mesh.interior_j for n in mesh.iface_pair[j]]
y_if = mesh.y_if

# the interface cells, VTK [end0, end1(, mid)]: each element's nodes on the z = 0
# line, as positions in mesh.iface_pair
_pos = {ids[0]: j for j, ids in enumerate(mesh.iface_pair)} if COUPLED else {}
iface_cells = []
for _e, _conn in mesh.elems:
    _c = [_pos[n] for n in _conn if n in _pos]
    if len(_c) == DEGREE + 1:
        iface_cells.append(_c)

u_if, f_if = {}, {}
if COUPLED and SIDE == "dirichlet":
    u_line = sample(imp, "values", (UI_X, UI_Y), y_if)
    for j, ids in enumerate(mesh.iface_pair):
        u_if.update({n: (float(u_line[j, 0]), float(u_line[j, 1])) for n in ids})
elif COUPLED:
    t_line = sample(imp, "normal_fluxes", (TI_X, TI_Y), y_if)
    t_node = {}
    for j, ids in enumerate(mesh.iface_pair):
        t_node.update({n: (float(t_line[j, 0]), float(t_line[j, 1])) for n in ids})
    Fc = mesh.iface_mass_apply(t_node)
    for n in mesh.iface_all:
        f_if[n] = (float(Fc[n, 0]), float(Fc[n, 1]))

# The body force, integrated once (None: the deck carries none).
f_bd = mesh.body_load()
if not np.any(f_bd):
    f_bd = None

Path(DECK).with_suffix(".log").unlink(missing_ok=True)             # FEBio's log of an earlier run is not this one's

# Uses: mesh, u_if, f_if, f_bd, DECK, LOG_U, LOG_R, LOG_E, LOG_F, FEBIO, and hole 1's deck writer and log reader.
# Leaves:
#   `ulog`  a dict from each FEBio node id to its logged displacement (ux, uy).
# The lines after it stop when a node is held or free otherwise than the data say.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
write_deck(mesh, u_if, f_if, f_bd)
for f in (LOG_U, LOG_R, LOG_E, LOG_F):
    Path(f).unlink(missing_ok=True)

r = subprocess.run([FEBIO, "-i", DECK], capture_output=True, text=True,
                   timeout=3600)
if "N O R M A L   T E R M I N A T I O N" not in (r.stdout or ""):
    sys.stderr.write(f"FEBio did not terminate normally (rc={r.returncode})\n"
                     f"{(r.stdout or '')[-1500:]}\n")
    sys.exit(1)

ulog = parse_log(LOG_U, 2)
if not ulog:
    sys.stderr.write(f"empty FEBio node logfile {LOG_U}\n")
    sys.exit(2)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
# ── FEBio's OWN OUTPUT, ECHOED (served): FEBio writes its whole console to <deck>.log, and this script's output is the
#    level's run log
_flog = Path(DECK).with_suffix(".log")
if _flog.is_file():
    print(f"── FEBio log {_flog.name} ──\n" + _flog.read_text(errors="ignore")[-60000:])

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. The dofs judged are x and y (u_z = 0 is the plane
#   strain), as a <bc> of the deck holds them. (The values it holds are the deck's own and are not compared here: the
#   audit's boundary check judges the field on the held pieces after the level.)
from openpaso_interface import febio_held_nodes, held_boundary_reason
_dxyz, _dheld = febio_held_nodes(Path(DECK).read_text())
_why = held_boundary_reason([_dxyz[_n][:2] for _n in sorted(_dxyz)],
                            [[_d in _dheld.get(_n, ()) for _d in "xy"] for _n in sorted(_dxyz)], OUTER,
                            ((X0, X1), (Y0, Y1)), TOL, _GAMMA, SIDE == "dirichlet", cfg=_C, unknowns=("ux", "uy"))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held node is one a <bc> of the deck holds in x and in y: the deck "
                     f"must hold exactly the nodes of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and no node of the interface between its ends" if COUPLED else "")
                     + ". Nothing was exported.")
U = np.array([np.mean([ulog[n] for n in ids], 0) for ids in mesh.iface_pair], float) if COUPLED else None
_lay = lambda a: np.array([np.sum([a[n] for n in ids], 0) for ids in mesh.iface_pair], float)


def _density(F):   # nodal forces summed over z -> traction (header)
    from openpaso_density import trace_density
    good = np.array(mesh.interior_j, dtype=int)
    return np.asarray(trace_density(y_if, iface_cells, F / ZTHICK, [j not in set(good) for j in range(len(y_if))])), good


if COUPLED and SIDE == "dirichlet":
    # Uses: LOG_R.
    # Leaves:
    #   `rlog`  a dict from each FEBio node id to its logged reaction (Rx, Ry).
    # The lines after it stop when on the Dirichlet role with a body force the logged reactions are exactly zero at
    # every interface node.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    rlog = parse_log(LOG_R, 2)
    if not rlog:
        sys.stderr.write(f"empty FEBio reaction logfile {LOG_R}: this build "
                         f"did not produce the Rx/Ry node log data\n")
        sys.exit(2)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    w = mesh.iface_weights()
    R, W = _lay(rlog), _lay(w)
    if f_bd is not None and R.size and not np.any(R):
        raise SystemExit("REACTION: Rx, Ry are exactly 0.0 at every interface node of a loaded side; FEBio "
                         "logs 0.0 only at a dof no prescribed displacement holds (measured): log Rx;Ry "
                         "of the prescribed interface nodes (LOG_R).")
    if f_bd is not None and "<body_load" not in (Path(DECK).read_text() if Path(DECK).is_file() else ""):
        R -= _lay(f_bd)
    Q, good = _density(-R)
elif COUPLED:
    w = mesh.iface_weights()
    Fq, W = _lay(Fc), _lay(w)
    Q, good = _density(-Fq)

    # Uses: LOG_E, mesh, y_if, S and DEGREE.
    # Leaves:
    #   `Q_stress`  the element stresses as interface traction (the export's sign), averaged onto the interface nodes,
    #     shape (number of interface nodes, 2).
    # The lines after it stop when a value of the solved field is not finite, when an exported value or traction is not
    # finite, when the interface weights W do not sum to the interface face's area, when on the Neumann role the nodal
    # force Fq built from the import is zero in floating point at every interface node no outer value holds, while the
    # import's own load there is not, when on the Neumann role the interface forces do not sum to the partner's traction
    # times W, to the floating-point zero, when on the Dirichlet role the exported traction is not zero and is the
    # partner's array negated, bit for bit, when on the Dirichlet role the exported traction is exactly zero at every
    # interface point while this side carries a body force or the displacement it was handed is not one rigid motion, or
    # when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    elog = parse_log(LOG_E, 2)
    if not elog:
        sys.stderr.write(f"empty FEBio element logfile {LOG_E}\n")
        sys.exit(2)
    se = np.array([elog[e] for e in mesh.iface_elems], float)   # (NY, 2)
    Q_stress = np.zeros((len(y_if), 2))
    cnt = np.zeros(len(y_if))
    for jj in range(len(mesh.iface_elems)):
        for o in range(DEGREE + 1):          # the element's interface nodes along y
            Q_stress[DEGREE * jj + o] += -S * se[jj]
            cnt[DEGREE * jj + o] += 1.0
    Q_stress /= cnt[:, None]
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    if len(good):
        d = float(np.max(np.abs(Q[good] - Q_stress[good])))
        sc = max(1e-30, float(np.max(np.abs(Q[good]))))
        print(f"[febio neumann] applied-load vs own-stress traction: max diff {d:.3e} ({d / sc:.2%} of peak)")

if COUPLED:
    print(f"[febio {SIDE}] interface n={len(U)} "
          f"ux=[{U[:,0].min():.6g},{U[:,0].max():.6g}] "
          f"uy=[{U[:,1].min():.6g},{U[:,1].max():.6g}] "
          f"tx=[{Q[:,0].min():.6g},{Q[:,0].max():.6g}] "
          f"ty=[{Q[:,1].min():.6g},{Q[:,1].max():.6g}]")

# PER-LEVEL PERSISTENCE.
try:
    if not Path(LOG_F).is_file():
        print(f'[febio {SIDE}] NO {LOG_F}: no field to hand in. Add <node_data data="x;y;z;ux;uy;uz" '
              f'delim="," file="{LOG_F}"/> inside <Output><logfile> and run this level again.')
        raise FileNotFoundError(LOG_F)   # the handler keeps neither file
    _acc = {}
    for _ln in Path(LOG_F).read_text().split("*Step")[-1].splitlines():
        try:   # `<node id>,x,y,z,ux,uy,uz`
            _v = [float(_t) for _t in _ln.split(",")[:7]]
            _acc.setdefault(tuple(mesh.xyz[int(_v[0])][:2]), []).append(_v[4:6])
        except (ValueError, IndexError):
            continue
    _P = sorted(_acc)
    _uv = [tuple(np.mean(_acc[p], 0)) for p in _P]
    from openpaso_interface import refuse_non_finite
    refuse_non_finite(_uv)
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        from openpaso_interface import number_format   # the digits config.json declares (17 where none)
        _num = number_format(_cfg.get("print_digits"))
        _f.write("x,y,ux,uy\n" + "".join(",".join(_num(_v) for _v in (*p, *u)) + "\n" for p, u in zip(_P, _uv)))
    print(f"[febio {SIDE}] field_level{LEVEL}.csv: {len(_acc)} in-plane nodes")
    # THE LEVEL'S CELLS, rows of the field file: each element's face z = 0, whose nodes in FEBio's order (header) are
    # VTK's quad / quad9.
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _ix, _BOT = {p: i for i, p in enumerate(_P)}, {8: [0, 1, 2, 3], 27: [0, 1, 2, 3, 8, 9, 10, 11, 24]}
    _cells = [[_ix[tuple(mesh.xyz[_conn[a]][:2])] for a in _BOT[len(_conn)]] for _e, _conn in mesh.elems]
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE: own trace and own-element traction, sigma(u_h) n, or P N at a declared finite strain.
    if COUPLED:
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(_P, _cells, DEGREE), _uv,
                             [((IFACE_X, Y0), (IFACE_X, Y1)) if AX == 0 else ((X0, IFACE_X), (X1, IFACE_X))],
                             _cfg, lam=LAM, mu=MU)
except Exception as _dump_exc:
    for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[febio_elastic dump] level {LEVEL} dump failed: {_dump_exc!r}; no field file until it is fixed and run "
          f"again.")

# `NDOF = <integer>` on a line of its OWN, per level: two dofs per in-plane node of the node log.
try:
    print(f"\nNDOF = {2 * len(_acc)}")
except NameError:
    print(f"[febio {SIDE}] cannot report NDOF: the deck logged no whole-mesh node data.")

# (a <body_load> aside; 96: the midpoint rule of a printed number): the weak-form check of the
# result judges the source.
_gap = None
try:
    import xml.etree.ElementTree as _ET
    _chk_deck = Path(DECK).read_text()
    _xy = {int(_n.get("id")): _n.text.split(",")[:2] for _n in _ET.fromstring(_chk_deck).iter("node") if _n.get("id")}
    _fb = dict(f_bd.items() if isinstance(f_bd, dict) else enumerate(f_bd)) if f_bd is not None else {}
    _P = np.array([_xy[_i] for _i in _fb if _i in _xy], float).reshape(-1, 2)
    _F = np.array([np.ravel(_fb[_i])[:2] for _i in _fb if _i in _xy], float).reshape(-1, 2)
    _q = [a + (b - a) * (np.arange(96) + 0.5) / 96 for a, b in ((X0, X1), (Y0, Y1))]
    _QX, _QY = (_v.ravel() for _v in np.meshgrid(*_q, indexing="ij"))
    _psi = lambda x, y: np.array([x * 0 + 1, (x - X0) / (X1 - X0) - 0.5, (y - Y0) / (Y1 - Y0) - 0.5])
    _b = np.array([np.broadcast_to(np.asarray(_c, float), _QX.shape) for _c in B_SRC(_QX, _QY)])
    _b = _b * (X1 - X0) * (Y1 - Y0) * ZTHICK / _QX.size
    if "<body_load" not in _chk_deck and np.abs(_b).max() > 0:
        _gap = np.abs(_F.T @ _psi(*_P.T).T - _b @ _psi(_QX, _QY).T).max() / np.abs(_b).sum(1).max()
except Exception:   # noqa: BLE001 -- no deck or no load it can read: nothing printed
    pass
if _gap is not None:
    print(f"BODY LOAD (printed, not judged): f_bd's sums against 1, x, y differ from B_SRC's by {_gap:.2e} of "
          f"their size (a 96 x 96 midpoint rule)")
if not COUPLED:          # the n = 1 case ends here
    print(NO_INTERFACE)
    sys.exit(0)
# ── EXPORT SELF-CHECK ─ keep this block.
_chk_vals = np.asarray(U, float).ravel()
_chk_flux = np.asarray(Q, float).ravel()
if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or tractions; nothing was exported")
# TWO IDENTITIES (sum_i phi_i = 1), each judged at the floating-point zero of its terms: REL_FLOOR times their
# magnitudes (Higham 2002).
from openpaso_interface import REL_FLOOR
_chk_area = (AHI - ALO) * ZTHICK
if abs(float(np.sum(W)) - _chk_area) > REL_FLOOR * (float(np.sum(np.abs(W))) + _chk_area):
    raise SystemExit(f"EXPORT SELF-CHECK: the interface weights W sum to {float(np.sum(W)):.6g}, not to "
                     f"the interface face's area {_chk_area:.6g} (length times ZTHICK): a nodal force "
                     f"over them is not a traction")
_chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
            if Path("imports.json").is_file() else {})
_chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                            for _d in _chk_imp.values()])
            if _chk_imp else np.zeros(0))
# Fq, THE NODAL FORCE BUILT FROM THE IMPORT, by the same zero. FEBio's system is not read: a deck without its load
# runs and exports, its field judged after the level by the catalogue's interface checks.
_chk_s = (np.abs(mesh.m_along) @ np.abs(t_line)) * np.abs(mesh.m_z).sum() if SIDE == "neumann" else 0.0  # Fq's terms
if SIDE == "neumann" and _chk_qin.size:
    _chk_on = np.asarray(mesh.interior_j, int)
    _chk_t = np.asarray(t_line, float)
    _chk_zr = REL_FLOOR * _chk_s[_chk_on]
    _chk_ri = np.abs(np.asarray(Fq, float)[_chk_on])
    _chk_fi = np.abs((mesh.m_along @ _chk_t) * ZTHICK)[_chk_on]
    if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
        raise SystemExit(f"EXPORT SELF-CHECK: Fq, the nodal force built from the import, is zero in floating point at "
                         f"the {_chk_on.size} interface nodes no outer value holds (|Fq_i| at most "
                         f"{float(_chk_ri.max()):.1e}, within REL_FLOOR of its terms), while the import's own load int "
                         f"g phi_i ds there is up to {float(_chk_fi.max()):.1e}. Do not couple on")
if SIDE == "neumann" and (np.abs(np.sum(Fq, axis=0) - np.sum(t_line * W[:, None], axis=0))
                          > REL_FLOOR * (_chk_s.sum(axis=0) + np.sum(np.abs(t_line * W[:, None]), axis=0))).any():
    raise SystemExit(f"EXPORT SELF-CHECK: the interface forces sum to {np.sum(Fq, axis=0)}, the partner's "
                     f"traction times W to {np.sum(t_line * W[:, None], axis=0)}: not the traction handed in")
# (Dirichlet only: a Neumann side may reproduce a CONSTANT applied load bit for bit.)
if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
        and np.any(_chk_flux) and np.array_equal(_chk_flux, -_chk_qin):
    raise SystemExit("EXPORT SELF-CHECK: the exported traction is the partner's "
                     "array negated, bit for bit: a copy, not a recovery from "
                     "this side's own assembled system")
_chk_rigid = 0.0
for _d in _chk_imp.values():
    _u, _p = np.asarray(_d.get("values") or [], float), np.asarray(_d.get("coordinates") or [], float)
    if _u.ndim == 2 and _u.shape[1] == 2 and _p.shape == _u.shape and len(_u) > 2 and np.any(_u):
        _m = np.zeros((2 * len(_u), 3))
        _p = _p - _p.mean(axis=0)   # centred: the rotation column apart from the translations (conditioning)
        _m[0::2, 0], _m[1::2, 1], _m[0::2, 2], _m[1::2, 2] = 1.0, 1.0, -_p[:, 1], _p[:, 0]
        _fit = _m @ np.linalg.lstsq(_m, _u.ravel(), rcond=None)[0] - _u.ravel()
        _chk_rigid = max(_chk_rigid, float(np.abs(_fit).max() / np.abs(_u).max()))
_chk_body = f_bd is not None
# one rigid motion: its misfit is zero in floating point
if SIDE == "dirichlet" and _chk_flux.size and not np.any(_chk_flux) and (_chk_body or _chk_rigid > REL_FLOOR):
    raise SystemExit("EXPORT SELF-CHECK: the exported traction is exactly 0.0 at every interface "
                     "point, while " + ("this side carries a body force" if _chk_body else
                                        f"the displacement it was handed is not one rigid motion (it "
                                        f"differs from the nearest one by {_chk_rigid:.1e} of its size)")
                     + ": a reaction recovered from a solve is not zero there")

from openpaso_interface import refuse_empty_interface
Path("exports.json").write_text(json.dumps(refuse_empty_interface({
    "field_name": "displacement",
    "n_points": int(len(y_if)),
    "coordinates": [([float(IFACE_X), float(y)] if AX == 0 else [float(y), float(IFACE_X)])
                    for y in y_if],
    "cells": iface_cells,   # node index lists into coordinates, VTK order
    "values": [[float(a_), float(b_)] for a_, b_ in U],
    "degree": DEGREE,
    "cell_dim": 1,
    "normal_fluxes": [[float(a_), float(b_)] for a_, b_ in Q],
}), indent=2))
