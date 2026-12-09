"""DUNE-fem participant for the openPASO `couple` driver — 3-D scalar conduction
across a PLANAR interface.  Serves either side of the split.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1, so an
iteration-1 fallback is mandatory), writes exports.json LAST and exits 0.
Needs dune-fem importable in the interpreter named in `command` (conda-forge
`dune-fem`).  DUNE JIT-COMPILES ITS UFL FORMS ON FIRST USE, AND THIS FILE'S
FORMS TAKE SEVERAL MINUTES COLD: measured 7 to 12 minutes for its first run on
this install (16 form modules), and 4 to 6 minutes more when the 3-D grid and
its space are not yet in DUNE's cache.  That is not a hang, and a timeout
shorter than that stops it mid-compile: PETSc then prints "Caught signal
number 15 Terminate", which is the timeout ending the run, not a crash.  The
forms here do not depend on NX/NY/NZ, so a mesh-refinement study compiles once
and then reuses the cache.  Two things DO compile anew, measured on this
install: another grid type is another grid and space (aluConformGrid's 3-D
grid module alone took 2.5 minutes), and a number written INTO a UFL
expression is part of its module (moving only the interface plane recompiled
three of this file's modules, 67 s).

Physics: steady conduction  -div(K grad T) + c T = f  on one BOX subdomain of a box
split by a plane (c: config.json "reaction", 0 where it states none).  Structured cube grid, Q1 or Q2 (DEGREE) Lagrange; the interface carries
either a Dirichlet trace or a natural (flux) load.

======================================================================
WHY A SEPARATE 3-D FILE — what is genuinely different, not just bigger
======================================================================
The 2-D participants (participant_dune.py, participant_fenics.py,
participant_kratos*.py) all assume the interface is a LINE at x = const sampled
by ONE coordinate.  Three of their steps are wrong in 3-D and each fails
quietly:

1. ORDERING.  The driver relaxes export vectors ENTRY BY ENTRY, so the export
   order must be identical on every iteration.  In 2-D `argsort(y)` does it.
   In 3-D the interface is a plane and a sort on one coordinate leaves the
   other in whatever order the mesh happened to number its dofs — stable within
   a run, so nothing complains, but the coupling then relaxes point i of this
   iteration against a DIFFERENT physical point of the last one.  Here the
   order is a tolerance-quantised `lexsort` over BOTH in-plane coordinates.

2. RESAMPLING A NON-MATCHING PARTNER.  In 3-D the partner's interface nodes
   are a 2-D point set: `np.interp` on either axis alone sorts that cloud by
   one coordinate and averages across the other, producing a smooth,
   plausible, WRONG boundary condition.  `resample_plane` below reads it as
   the partner's own field on the face cells its exports.json declares
   (triangles or quadrilaterals of its "degree", or one value per cell at
   degree 0) and carries it by openpaso_interface.apply_trace on both sides'
   face cells: the temperature this side imposes is that field evaluated at
   its nodes by the partner's own shape functions, the flux it applies the
   field's L2 projection onto its trace space (a field of degree 0 projected
   for both), the integrals exact on the common refinement of the two sides'
   cells.  Measured on the problem of the MEASURED section below, this file
   the Neumann half (m = 8/16/32) against participant_kratos_3d.py at DEGREE 1
   (P1 tetrahedra, triangle faces, 3m/4) as the Dirichlet half: converged in
   36 / 35 / 35 iterations, L2(T) over the whole box 3.85e-03, 9.79e-04,
   2.46e-04 (order 1.98, 1.99), the applied flux's integral the partner's to
   7.1e-16 relative or better.  From the face of a P2 tetrahedral partner
   (6-node triangles, 3m/4 against m = 4/8/16 here, Q2), the temperature this
   side imposes converges at 2.74, 2.91 and the flux it applies at 2.96, 2.99.

3. THE DENSITY LIVES ON FACES.  The export solves M q = -r with M the mass
   matrix of this side's interface FACE cells (in 2-D they are line segments):
   openpaso_density.trace_density reads the cells' node positions, so no area
   or length formula is written down here.  A rim line an outer Dirichlet face
   holds is dropped and extended along the lattice (below).  The print reports
   w.sum(), w_i = int_Gamma phi_i ds assembled, which must equal the interface
   area.

THE SIGN, WHICH IS THE ONLY THING A NEUMANN PARTICIPANT CAN GET SILENTLY WRONG.
Every participant exports its outward normal flux density with respect to ITS
OWN outward normal,  q = -(K grad T) . n_own,  so the two sides of a shared
interface carry OPPOSITE signs.  On this subdomain
      int_Omega K grad T . grad v = int_Omega f v + int_dOmega (K grad T . n) v ds,
and on the interface n_own = -n_partner, so  K grad T . n_own = +q_partner:
the partner's number is applied UNCHANGED, as `+ g*v*ds`, no minus sign
anywhere.  If you ever flip that sign to "make the temperatures look right",
you have built a coupling that drives heat the wrong way across the interface
and still converges.  The self-check printed at the end is the guard: it
evaluates the discrete divergence theorem on this subdomain and must come out
near zero (7.6e-09 relative or less in the runs below).

`main()` returns a dict of everything a verification script needs (grid view,
space, solution, interface dofs, in-plane points, area weights, the flux, the
rim mask) so the participant can be imported and checked
against a manufactured solution.  The coupling itself only ever needs the file
handshake.

======================================================================
MEASURED — this file did not ship until it converged in a real coupling
======================================================================
Manufactured two-material 3-D conduction: box [0,1]^3 split by the plane
x = 0.5, one constant k on each half, exact Dirichlet on all five non-interface
faces of each half, so the whole RIM of the interface plane is an outer
Dirichlet edge — the 3-D corner case made as large as it can be.

AS THE NEUMANN HALF, in a real Dirichlet-Neumann coupling through
src/core/coupling_driver.run_coupling against a second copy of this file as the
Dirichlet half (k = 1.7 against 2.9 here), on DELIBERATELY NON-MATCHING
interface grids (m = 8/16/32 cells per unit length here against 3m/4 there),
Q1, the driver's default (Anderson), tol = 1e-9: converged in 21 / 22 / 22
iterations, both participants "responsive".  L2(T) over the WHOLE box (both
subdomains) 3.06e-03, 7.66e-04, 1.91e-04: order 2.00, 2.00.

AS THE DIRICHLET HALF, handed the exact interface trace on a partner lattice,
m = 8/16/32 (L2 over the interface; middle = 0.25 <= y, z <= 0.75):

  partner 3m/4 (non-matching)
  L2(T) this subdomain   2.123e-03  5.253e-04  1.306e-04   order 2.01  2.01
  flux, middle           2.766e-02  1.176e-02  5.684e-03   order 1.23  1.05
  flux, WHOLE interface  6.038e-02  2.559e-02  1.168e-02   order 1.24  1.13
  int_Gamma q ds         -6.16952   -6.20059   -6.21066    (exact -6.21494)
  partner m (matching)
  flux, middle           3.828e-03  1.016e-03  2.548e-04   order 1.91  2.00
  flux, WHOLE interface  1.208e-02  2.497e-03  5.593e-04   order 2.27  2.16

On the non-matching lattice the temperature this side holds is the partner's
own Q1 field, whose error is a kink at each partner line, of amplitude O(h^2),
and the discrete Dirichlet-to-Neumann map differentiates it into an O(h) flux
error; the temperature keeps its order.  Match the interface lattices when the
flux is the quantity of interest.

CONSERVATION: interface area 1 at every level (the print's w.sum()); the
discrete divergence theorem to 2.4e-11 to 7.6e-09 relative on both halves
(`scheme` solves with CG, not a direct solve); the flux transfer keeps the
integral (the L2 projection: 1.4e-15 relative or better).  The EXCHANGE
balance against the partner, |int q_D + int q_N| over the larger integral, is
the difference of the two sides' flux-integral errors (each exported integral
against the exact one), so it has no order of its own; it is bounded by their
sum, which falls with h.  Measured with this file the Neumann half against
participant_kratos_3d.py at DEGREE 1 (item 2 above): balance 6.5e-05,
1.5e-06, 1.1e-06, while each side's error was 3.1e-03, 5.3e-04, 8.1e-05 of the
integral, of opposite signs, their sum 6.2e-03, 1.0e-03, 1.6e-04 (order 2.6,
2.7).  The Neumann half's error includes its rim rule: it drops its rim rows
and extends their values, so its density's integral differs from that of the
flux it applied by a discretisation amount.  On a Q2 pair with matching faces
(Kratos Q2 Dirichlet, this file Q2 Neumann, a polynomial solution) the two
errors were 3e-11 to 2e-08 against an integral of 0.0215 at every level, and
the balance read 1.7e-08, 9.0e-07, 5.5e-07: no trend.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from dune.grid import structuredGrid
from dune.fem import assemble
from dune.fem.space import lagrange
import dune.fem.scheme as _schemes


def _with_its_lines(scheme):
    """DUNE-fem's own console lines, on in every scheme built here (served): a scheme prints them only where it is told to
    (measured; no global switch does it), and this script's console is what shows which code ran the side."""
    def build(*forms, parameters=None, **kw):
        return scheme(*forms, parameters={"linear.verbose": True, **(parameters or {})}, **kw)
    return build


_schemes.galerkin = _with_its_lines(_schemes.galerkin)
from dune.fem.scheme import galerkin  # noqa: E402
from dune.fem.operator import galerkin as operator_galerkin
from dune.ufl import DirichletBC, Constant
from ufl import (TrialFunction, TestFunction, SpatialCoordinate,
                 conditional, dot, ds, dx, grad, gt, lt)

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
SIDE       = "neumann"       # SETTING: "dirichlet" (import T, export flux) | "neumann"
PARTNER    = "left"          # SETTING: the partner's `name` in your couple(...) call
NX, NY, NZ = 8, 8, 8         # SETTING: this subdomain's OWN mesh; need NOT match the partner (nx, ny, nz per level)
T_INIT     = 295.0           # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT     = 0.0             # SETTING: iteration-1 fallback interface flux density
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": ..,
#    "nz": .., "degree": ..} next to this script overrides the mesh knobs and DEGREE and names the level.
#    The dumps beside exports.json carry that level in their NAME, so a mesh
#    study leaves one file per level instead of the fine mesh overwriting the
#    coarse ones.
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL = int(_cfg.get("level", LEVEL))
        NX = int(_cfg.get("nx", NX))
        NY = int(_cfg.get("ny", NY))
        NZ = int(_cfg.get("nz", NZ))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0 .. Z1 (the box
#    x0 .. z1), K (k: one number, THIS subdomain's one material; a coupled side's interface file takes it), REACTION
#    (the c of + c T: 0 where config.json states no "reaction", the equation's term absent) and C_UFL, its UFL constant,
#    the one your form takes (a bare float in a form folds: 0.0 * u * v * dx is a domainless Zero the scheme cannot
#    integrate), F_SRC (source_expr: a function of NumPy arrays x, y, z of the node coordinates, returning an array of
#    their shape; source_function below carries it as a discrete function) and T_OUTER (outer, read by THE OUTER DATA
#    below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import NO_REGIONS_NODAL_SOURCE, problem_data   # NO_REGIONS_NODAL_SOURCE: why it takes no regions
try:
    _D = problem_data(_cfg, dim=3, need=("box", "k", "source_expr", "outer"), regions=NO_REGIONS_NODAL_SOURCE)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1), (Z0, Z1) = _D["box"]
K, REACTION, F_SRC, T_OUTER = _D["k"], _D["reaction"], _D["source"], _cfg.get("outer")
C_UFL = Constant(REACTION, name="c")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"DEGREE = {DEGREE}: this contract serves 1 (Q1) and 2 (Q2)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (planar faces, the
#    format of "boundary": {"vertices": [[x, y, z], ..], "faces": [[i, j, k, l]]}) or "iface" (a face of the box
#    config.json states: left, right, bottom, top, back, front) names it, and openPASO's checks judge the same
#    declaration (openpaso_interface.interface_geometry, the one reader). This contract couples on one whole face of
#    its box (box_face): IFACE_AXIS its normal axis, IFACE_POS its position.
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_face, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg, dim=3)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_POS = 0, None                       # the interface plane (normal axis, position): a coupled side's
if COUPLED:
    try:
        IFACE_AXIS, IFACE_POS = box_face(_GAMMA, ((X0, X1), (Y0, Y1), (Z0, Z1)), _cfg.get("print_digits"))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")


def source_function(space, xd):
    """Carry F_SRC as a DISCRETE FUNCTION, the way the 2-D sibling does.

    A discrete function for a DUNE-specific reason: its dofs are run-time
    data, so editing F_SRC never re-triggers the C++ JIT, where a UFL
    expression of the source is compiled into the form. Sampling at the nodes
    is the source's interpolant in this space, a load error of the same order
    as the discretization error itself. F_SRC called on the components of
    SpatialCoordinate is the other route (the served block above): the source
    itself as a UFL expression.
    """
    ffun = space.interpolate(0, name="f_src")
    ffun.as_numpy[:] = np.broadcast_to(
        np.asarray(F_SRC(xd[0], xd[1], xd[2]), float), xd[0].shape)
    return ffun

LO = np.array([X0, Y0, Z0], float)
HI = np.array([X1, Y1, Z1], float)
NE = [int(NX), int(NY), int(NZ)]
AX = int(IFACE_AXIS)
TAN = [a for a in (0, 1, 2) if a != AX]          # the two IN-PLANE axes
LEN = HI - LO
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), float(np.max(LEN)), [LO, HI])   # config.json declares
EPS = TOL                                        # the boundary indicators': the same identity
AXN = "xyz"

# Is the interface this box's HIGH face on AX?  The outward normal there is
# +e_AX, on the LOW face it is -e_AX (a coupled side only).
ON_HI = S = IFACE_FACE = None
if COUPLED:
    ON_HI = abs(IFACE_POS - HI[AX]) < abs(IFACE_POS - LO[AX])
    S = 1.0 if ON_HI else -1.0
    IFACE_FACE = f"{AXN[AX]}{1 if ON_HI else 0}"

# ── THE OUTER DATA (served) ─ keep this block. "outer" (T_OUTER): a number or an expression in x, y, z for every
#    outer face, or per face {"left": .., "back": null, ..} (x = X0/X1 left/right, y bottom/top, z back/front), null
#    natural. OUTER[face] is its data, None natural (openpaso_interface.outer_data); DIRICHLET_FACES, outer_value too.
from openpaso_interface import box_pieces, held_faces, outer_at, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1), (Z0, Z1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, names=("x", "y", "z"), key="outer",
                       interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items())
      + " (from config.json)")
DIRICHLET_FACES = held_faces(OUTER)


def outer_value(x, y, z):
    """The outer data at points of the held faces (openpaso_interface.outer_at)."""
    return outer_at(OUTER, ((X0, X1), (Y0, Y1), (Z0, Z1)), TOL, x, y, z)


# ── driver handshake ────────────────────────────────────────────────────────

def _partner_block(imp):
    """The partner's block from imports.json, by the name the driver actually used."""
    if not isinstance(imp, dict) or not imp:
        return None
    if PARTNER in imp:
        return imp[PARTNER] or None
    others = [k for k in imp if isinstance(imp.get(k), dict)]
    if len(others) == 1:     # named differently in couple(...) than here: read it, say so
        import sys as _sys
        print(f"NOTE: PARTNER is {PARTNER!r} but imports.json is keyed {others[0]!r} "
              f"-- reading that block; align PARTNER with the name in your "
              f"couple(...) call.", file=_sys.stderr)
        return imp[others[0]] or None
    if others:
        raise SystemExit(f"imports.json holds blocks named {others} and none is "
                         f"PARTNER={PARTNER!r}: set PARTNER to the partner's name "
                         f"in your couple(...) call.")
    return None


def read_imports():
    """imports.json is {partner_name: InterfaceData}; `{}` on iteration 1,
    so the caller must fall back to an initial guess. InterfaceData is the partner's exports.json block: "coordinates" (its interface nodes), "values" and
    "normal_fluxes" (one row per node), "degree" and "cells" (node index lists into "coordinates", VTK order:
    a degree-2 cell [end, end, middle]; the cells tile the interface from its first node to its last)."""
    p = Path("imports.json")
    if not p.is_file():
        return None
    try:
        return _partner_block(json.loads(p.read_text() or "{}"))
    except json.JSONDecodeError:
        return None


def resample_plane(imp, key, fallback, pts, cells):
    """The partner's interface data at THIS side's interface nodes `pts` ((N,2), their two in-plane coordinates), by
    the transfer principle (item 2 of the header; openpaso_interface.apply_trace on both sides' declared face cells):
    `values` (the data this side imposes) are the partner's own field, its "degree" on its exports.json "cells",
    evaluated at the nodes; `normal_fluxes` (data entering as a functional) are its L2 projection onto this side's
    degree-DEGREE trace space on its own interface cells `cells` (index lists into pts, VTK order), the integrals
    exact on the common refinement of the two sides' cells. A partner of degree 0 (one value per cell) is projected
    for both. Nothing is interpolated linearly, extrapolated or read from the nearest point: a node beyond the
    partner's cells is refused."""
    n = len(pts)
    if not imp or not imp.get("coordinates"):
        return np.full(n, float(fallback))
    co = np.asarray(imp["coordinates"], float)
    if co.ndim != 2 or co.shape[1] < 3:
        # A 2-D partner on a 3-D interface.  Failing loudly is the point: the
        # alternative is to silently drop a coordinate and couple two different
        # geometries to each other.
        sys.exit(f"partner '{PARTNER}' exported {co.shape[1] if co.ndim == 2 else '?'}"
                 f"-component coordinates; a 3-D planar interface needs [x,y,z]")
    # `or []` and not `.get(key, [])`: a partner that writes the key with an
    # explicit null gets [] here instead of a TypeError out of np.asarray, and
    # falls through to the fallback like any other unusable import.
    vs = np.asarray(imp.get(key) or [], float).ravel()
    # its rows: one per point, or (degree 0, a field constant on each cell) one per cell
    if vs.size != (len(imp.get("cells") or []) if imp.get("degree") == 0 else co.shape[0]):
        return np.full(n, float(fallback))
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(np.asarray(pts, float).tolist(), co[:, TAN].tolist(), vs.tolist(), DEGREE,
                                  imp["degree"], key == "values", cells, imp["cells"]), float)


def order_plane(pts):
    """Deterministic order of interface points over BOTH in-plane coordinates.

    Quantised so that dofs nominally on the same row cannot be split apart by
    round-off into an order that changes with the grid manager's mood.  The
    driver relaxes entry by entry, so this order IS part of the contract.
    """
    q = np.round(np.asarray(pts, float) / TOL)
    return np.lexsort((q[:, 1], q[:, 0]))


# Uses: AXN, LO, HI and EPS.
# Leaves: no name the served lines read.
# The lines after it stop when on a coupled side IFACE_POS is not a face of the box along its axis, when on a coupled
# side DIRICHLET_FACES lists the interface's face, or when NX, NY or NZ is less than one.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def face_indicator(x, name):
    """UFL 0/1 indicator of the named box face, e.g. "y1" -> the plane y = Y1."""
    a = AXN.index(name[0])
    pos = HI[a] if name[1] == "1" else LO[a]
    return conditional(lt(abs(x[a] - float(pos)), EPS), 1.0, 0.0)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def main():
    if COUPLED and abs(IFACE_POS - LO[AX]) > TOL and abs(IFACE_POS - HI[AX]) > TOL:
        sys.exit(f"IFACE_POS={IFACE_POS} is not a {AXN[AX]}-face of this box "
                 f"[{LO[AX]},{HI[AX]}] — nothing is shared with the partner")
    if COUPLED and IFACE_FACE in DIRICHLET_FACES:
        sys.exit(f"DIRICHLET_FACES lists '{IFACE_FACE}', which IS the interface. "
                 f"The outer condition would overwrite the coupling and the run "
                 f"would still exit 0 with a plausible export.")
    if min(NE) < 1:
        sys.exit(f"NX,NY,NZ = {tuple(NE)}: need at least one element per axis")

    # Uses: the box LO..HI, NE (the cells per axis) and DEGREE.
    # Leaves:
    #   `gridView`  the grid of the box with NE cells per axis, hexahedra (a structuredGrid builds them): the served
    #     lines read its elements.
    #   `space`  the Lagrange space of degree DEGREE on gridView: the served lines read each cell's dofs through its
    #     mapper.
    #   `x`  the SpatialCoordinate of space: the served lines write the faces' indicators on it.
    #   `xd`  an array of shape (3, number of dofs), row a the a-th coordinate of every dof of space.
    # The lines after it stop when this side's space has no node on the declared interface plane, or when an element of
    # the grid is not a hexahedron.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    gridView = structuredGrid(list(LO), list(HI), NE)
    space = lagrange(gridView, order=DEGREE)
    x = SpatialCoordinate(space)

    # dof -> coordinate map: nodal interpolation of the coordinate functions
    xd = np.array([np.array(space.interpolate(x[a], name=f"c{a}").as_numpy)
                   for a in range(3)])                       # (3, ndof)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    # THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes): which dofs
    # lie on the interface plane is the coupling's bookkeeping, not the solve's, so they are read here from the
    # space's own dofs (xd), never built in a hole: every dof on the plane x[AX] = IFACE_POS, once, ordered on the
    # plane below; a mesh with no dof on it stops there.
    if COUPLED:                                       # the n = 1 case has no interface
        from openpaso_interface import interface_nodes
        _rows, _pts = interface_nodes(xd.T, TOL, AX, IFACE_POS, dim=3)
        iface_dofs, pts_all = np.asarray(_rows, dtype=np.intp), np.asarray(_pts, float)   # (n,), (n, 3)
        order = order_plane(pts_all[:, TAN])
        iface_dofs = iface_dofs[order]
        pts3 = pts_all[order]
        pts = pts3[:, TAN]

    # THE CELLS IN VTK ORDER. DUNE-fem's Lagrange space numbers an element's dofs at the lattice points j/k of its
    # reference cube [0, 1]^3 lexicographically, x fastest, then y (dune/fem/space/lagrange/genericlagrangepoints.hh:
    # a product of lines, its first factor fastest, a line's points 0, 1/k, .., 1 in order); vtk_permutation puts
    # that order into VTK's. In that order an element's dofs on one of its faces are that face's lattice points,
    # its lower in-plane axis fastest: the same order on the face's square.
    from openpaso_interface import vtk_permutation
    if any(not _e.type.isCube for _e in gridView.elements):
        sys.exit("the cells below read DUNE-fem's Lagrange order on hexahedra (the cube grid structuredGrid builds); "
                 "this grid has other elements")
    _r = [_j / DEGREE for _j in range(DEGREE + 1)]
    _lex3 = vtk_permutation([(_x, _y, _z) for _z in _r for _y in _r for _x in _r])
    _lex2 = vtk_permutation([(_x, _y) for _y in _r for _x in _r])
    _map = space.mapper()
    own_cells = [[int(_m[_a]) for _a in _lex3] for _m in (list(_map(_e)) for _e in gridView.elements)]
    # the interface cells: each element's dofs on the interface plane, where they form a face of it, as positions
    # in iface_dofs, in VTK's quadrilateral order
    _pos = {int(_d): _i for _i, _d in enumerate(iface_dofs)} if COUPLED else {}
    iface_cells = [[_c[_a] for _a in _lex2]
                   for _c in ([_pos[int(_d)] for _d in _map(_e) if int(_d) in _pos] for _e in gridView.elements)
                   if len(_c) == (DEGREE + 1) ** 2] if COUPLED else []

    # Uses: xd, DIRICHLET_FACES, AXN, LO, HI and TOL.
    # Leaves:
    #   `outer_mask`  a boolean array over the dofs of space, True at every dof on a face DIRICHLET_FACES names.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    outer_mask = np.zeros(xd.shape[1], bool)
    for name in DIRICHLET_FACES:
        a = AXN.index(name[0])
        pos = HI[a] if name[1] == "1" else LO[a]
        outer_mask |= np.abs(xd[a] - pos) < TOL
    outer_dofs = np.where(outer_mask)[0]
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    edge = outer_mask[iface_dofs] if COUPLED else np.zeros(0, bool)   # interface dofs ALSO on an outer face

    # Uses: space, xd, K, C_UFL (the reaction, 0 where the problem declares none) and source_function.
    # Leaves:
    #   `v`  the test function of space: the Neumann role's lines add the partner's flux with it.
    #   `a_form`  the bilinear form of conduction with K and the reaction C_UFL, a UFL form with no condition in it.
    #   `b_vol`  the linear form of the source alone, in v: the recovery subtracts it.
    #   `b_form`  the right-hand side the solve uses, b_vol: the Neumann role's lines add the interface term to it.
    # The lines after it stop when imports.json holds several blocks and none is PARTNER's.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    u, v = TrialFunction(space), TestFunction(space)
    a_form = Constant(K, name="k_cond") * dot(grad(u), grad(v)) * dx + C_UFL * u * v * dx
    fsrc = source_function(space, xd)
    # THE VOLUME LOAD ALONE, kept under its own name.  The Neumann branch below
    # adds the partner's interface term into `b_form`; the flux recovery
    # subtracts THIS, on both sides — subtracting the combined form is what made
    # the reaction look like zero on the Neumann side.
    b_vol = fsrc * v * dx
    b_form = b_vol
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    imp = read_imports() if COUPLED else None         # the n = 1 case reads no imports

    # Uses: space, xd, outer_mask and outer_value.
    # Leaves:
    #   `gd`  the writable dof array of the one discrete function hole 6's DirichletBC imposes, holding the outer data at
    #     every dof outer_mask marks: the Dirichlet role's lines write the partner's trace into it.
    # The lines after it stop when the partner's exported coordinates have fewer than three components.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # ── ONE Dirichlet carrier for BOTH the outer faces and (on the Dirichlet
    # side) the interface.  Two overlapping DirichletBCs would leave the RIM of
    # the interface — where the plane meets the outer Dirichlet faces — decided
    # by list order, which is not a decision anyone made.  Here the rule is
    # explicit and documented: on the rim the OUTER condition wins, because
    # that is the modeller's known data while the interface value is only the
    # partner's current iterate.  The FORM never changes between iterations
    # (only this function's dof values do), so DUNE never re-JITs.
    gdir = space.interpolate(0, name="dirichlet_data")
    gd = gdir.as_numpy
    gd[:] = 0.0
    gd[outer_dofs] = outer_value(xd[0][outer_dofs], xd[1][outer_dofs],
                                 xd[2][outer_dofs])
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # ── THE HELD OUTER FACES AND THE INTERFACE, AS THE FORM READS THEM (served) ─ keep this block. ind is the sum of
    #    the 0/1 indicators of the outer faces the outer data hold (DIRICHLET_FACES), None where none is held; iface_ind
    #    the indicator of the interface plane (None in the n = 1 case, which has none); both written on x at the
    #    coordinate identity EPS. They are the outer data's and the interface's, so they are served here, and no
    #    hole defines them.
    ind = None
    for _f in DIRICHLET_FACES:
        _a = AXN.index(_f[0])
        _t = conditional(lt(abs(x[_a] - float(HI[_a] if _f[1] == "1" else LO[_a])), EPS), 1.0, 0.0)
        ind = _t if ind is None else ind + _t
    iface_ind = (conditional(lt(abs(x[AX] - float(IFACE_POS)), EPS), 1.0, 0.0)
                 if COUPLED else None)             # the n = 1 case has no interface plane

    if not COUPLED:
        pass                                          # the n = 1 case: no partner, nothing applied at an interface
    elif SIDE == "dirichlet":
        free = iface_dofs[~edge]
        gd[free] = resample_plane(imp, "values", T_INIT, pts, iface_cells)[~edge]
        ind = iface_ind if ind is None else ind + iface_ind
    else:
        # APPLY the partner's number UNCHANGED: + int_Gamma g v ds  (see the
        # sign block in the header).  The carrier is a discrete function so the
        # form is fixed; only its dof values move between iterations.  `b_vol`
        # above still holds the VOLUME load alone — the flux recovery subtracts
        # that, not this, and the distinction is the whole point.
        gflx = space.interpolate(0, name="iface_flux")
        gf = gflx.as_numpy
        gf[:] = 0.0
        q_in = resample_plane(imp, "normal_fluxes", Q_INIT, pts, iface_cells)
        gf[iface_dofs] = q_in
        b_form = b_form + conditional(lt(abs(x[AX] - float(IFACE_POS)), EPS),
                                      gflx * v, 0.0) * ds

    # Uses: a_form, b_form, space, the discrete function whose dofs gd holds, and ind (the held faces' indicators
    #   summed, with the interface's on the Dirichlet role, None where nothing is held).
    # Leaves:
    #   `scheme`  the scheme solved with, its one DirichletBC holding that discrete function where ind is above 0.5:
    #     the served lines read which dofs it holds, its dirichletBlocks.
    #   `uh`  the solved temperature, a discrete function of space.
    # The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
    # outer data there, when a value of the solved field is not finite, when an exported value or flux is not finite,
    # when on the Neumann role the recovered interface load is zero in floating point at every interface node no outer
    # value holds, while the import's own load there is not, when on the Dirichlet role the exported flux is the
    # partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    if ind is None:
        sys.exit("no Dirichlet condition anywhere: a pure-Neumann conduction "
                 "problem is singular and the solve would return an arbitrary "
                 "constant offset with no error raised")
    bcs = [DirichletBC(space, gdir, conditional(gt(ind, 0.5), 1, 0))]

    # THE SOLVE IS DIRECT (SuiteSparse UMFPACK): a Krylov solve at dune-fem's default tolerance, which no declaration states,
    # left the elastic side's exact Q2 traction 4.9e-9 off (17 times the readiness check's bound; a direct solve: 4.9e-15)
    scheme = galerkin([a_form == b_form] + bcs, solver=("suitesparse", "umfpack"))
    uh = space.interpolate(0, name="temperature")
    scheme.solve(target=uh)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. Read here, after the hole
    #   that builds the scheme and solves, and before anything is recovered, exported or written, from the scheme
    #   itself: DUNE-fem keeps the dofs a scheme's DirichletBCs hold in scheme.dirichletBlocks, one block per node with
    #   one entry per component, above 0 where held (measured on dune-fem 2.12.0: there from the scheme's construction
    #   on, the same after the solve; a scheme with no DirichletBC has none), and a held dof carries the value the
    #   solved field has there. Held values are imposed values: a dof held on an outer face carries that face's data at
    #   its own point, to the floating-point zero.
    from openpaso_interface import held_boundary_reason
    _blk = getattr(scheme, "dirichletBlocks", None)
    _why = held_boundary_reason(xd.T, [[_c > 0 for _c in _b] for _b in _blk] if _blk is not None
                                else [[False]] * xd.shape[1], OUTER, ((X0, X1), (Y0, Y1), (Z0, Z1)), TOL, _GAMMA,
                                SIDE == "dirichlet", values=np.asarray(uh.as_numpy, float), cfg=_cfg)
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a DirichletBC of your scheme holds "
                         f"(scheme.dirichletBlocks): its DirichletBCs must hold exactly the faces the outer data hold"
                         + (", and the interface" if COUPLED and SIDE == "dirichlet" else
                            ", and not the interface" if COUPLED else "") + ". Nothing was exported or written.")
    from openpaso_interface import refuse_non_finite
    # served: a solved field that is not finite stops every side here, with one code too
    refuse_non_finite(uh.as_numpy)

    # w_i = int_Gamma phi_i ds, for the print's area = w.sum(): `v*ds`
    # restricted to the interface IS the integral, whatever the cell shape.
    if COUPLED:
        wfun = assemble(conditional(lt(abs(x[AX] - float(IFACE_POS)), EPS), v, 0.0) * ds)
        w = np.array(wfun.as_numpy)[iface_dofs]

    # THE UNCONSTRAINED RESIDUAL r = A u_h - b_vol, assembled ONCE: BOTH sides'
    # interface flux and BOTH sides' conservation check are the same vector read
    # two ways.  `scheme` cannot supply it — it carries the DirichletBCs and so
    # overwrites exactly the constrained rows that ARE the reaction.  A second
    # operator built from the SAME form MINUS the bcs gives it in one
    # application.  The load it is taken against is the VOLUME one, b_vol, NOT
    # the b_form the scheme solved: see the recovery immediately below.
    op_free = operator_galerkin([a_form == b_vol])        # volume load, no bcs
    rfun = space.interpolate(0, name="residual")
    op_free(uh, rfun)
    rv = np.array(rfun.as_numpy)

    # ── THE CONSISTENT (REACTION) FLUX — ONE FORMULA, BOTH SIDES ────────────
    # WHY NOT AN L2 PROJECTION OF THE GRADIENT.  The gradient of a Q1/P1
    # solution is only O(h) accurate ON the boundary — the superconvergence
    # points are interior — and the boundary trace is exactly what the coupling
    # reads.  This recovery is second order there, the rim included (THE ORDER,
    # below).
    #
    # From  a(u,v) - (f,v) = int_dOmega (K grad u . n) v ds
    #                      = -int_Gamma qn v ds
    # it follows that for every basis function phi_i on the interface
    #     int_Gamma qn phi_i ds = -r_i,   r = A u_h - b_vol
    # with r the UNCONSTRAINED residual assembled just above; the export is the
    # density whose functional this is (M qn = -r, M the face's mass).
    #
    # THE LOAD IS THE VOLUME ONE, AND THAT IS THE WHOLE DIFFERENCE.  Using this reaction on the Dirichlet side only and an L2-projected gradient on the Neumann side rests on the reasoning that the Neumann interface dofs
    # are free, so r comes out ~0 there.  That holds only when the residual is
    # taken against a load that ALREADY CONTAINS the interface term.  Against
    # b_vol those same free rows carry exactly the interface functional the
    # partner applied,  (A u - b_vol)_i = int_Gamma g phi_i ds,  and the export
    # comes back as -g — this file's sign convention, the two sides' fluxes
    # cancelling.  On the Dirichlet side there is no interface term, so
    # b_form == b_vol and the two cases are one expression.
    #
    # WHAT IS MEASURED, AND WHAT IS ONLY ALGEBRA. Handing the NEUMANN side a
    # flux and asking for it back is an ASSEMBLY IDENTITY, not a convergence
    # test: on free interface rows r = A u - b_vol IS M_Gamma g, so the export
    # is the L2 projection of -g onto the trace space for ANY correct assembly
    # of ANY equation: no evidence of an order. That fixture is kept (tests/test_interface_flux_recovery.py) for what it really tests:
    # sign convention, interface weight, facet set, blocked dofs.
    #
    # THE ORDER is measured on the DIRICHLET side against an ANALYTIC interface
    # flux the participant is never handed: this file on the MEASURED block's
    # problem, handed the exact trace on a matching partner lattice, Q1,
    # m = 8/16/32, max error over every interface node, the rim included:
    #   8.289e-02  2.064e-02  5.143e-03   ORDER 2.01 2.01
    #
    # THE RETIRED L2-PROJECTED GRADIENT was about first order away from the
    # ends and did not converge in a max norm that includes the near-end nodes.
    # Not re-measured since the branch was deleted.
    if COUPLED:                                      # the n = 1 case recovers no interface flux
        r = rv[iface_dofs]

        # THE CONSISTENT DENSITY on the face's lattice: int Q phi_i ds = -r_i at every
        # interface dof. A rim line lying wholly on an outer Dirichlet face carries that
        # face's reaction too (BOTH sides: the outer condition wins there): its rows are
        # dropped, its values the degree-k polynomial through the next k + 1 lines
        # (openpaso_density.trace_density), on the interface cells above.
        from openpaso_density import trace_density
        Q = np.asarray(trace_density([tuple(p) for p in pts], iface_cells, -r, edge))

        T = np.array(uh.as_numpy)[iface_dofs]

    # ── CONSERVATION SELF-CHECK: the discrete divergence theorem ─────────────
    # Summing the unconstrained residual of the FULL system, A u - b_form, over
    # ALL dofs gives int_Omega c u_h - sum_i (b_form)_i, because sum_i a(phi_i, v)
    # = int K grad(sum_i phi_i) . grad v + int c (sum_i phi_i) v = int c v (the
    # phi_i are a partition of unity; c = 0 without a reaction).  That residual
    # vanishes on free rows, so over the CONSTRAINED rows alone
    #     sum_{fixed} r_i + int_Omega f dOmega + int_Gamma q_applied ds - int_Omega c u_h dOmega = 0
    # exactly, at round-off, for ANY mesh — the interface term being present
    # only on the Neumann side (on the Dirichlet side those rows are themselves
    # fixed and already counted).  It is not a discretisation check: it fails
    # only if the flux was applied with the wrong sign or magnitude, or if the
    # load was never assembled.
    #
    # `rv` above is taken against the VOLUME load, which is what makes the flux
    # recovery work on both sides, so the applied interface load has to be put
    # back HERE as a VECTOR — not just as its sum — before the constrained rows
    # can be read as reactions: an interface dof on the rim is a constrained row
    # that also carries part of that load.  On the Dirichlet side there is no
    # interface term and `gvec` is zero, so this is the same statement as ever.
    gvec = np.zeros_like(rv)
    if COUPLED and SIDE != "dirichlet":
        gvec = np.array(assemble(
            conditional(lt(abs(x[AX] - float(IFACE_POS)), EPS), gflx * v, 0.0)
            * ds).as_numpy)
    fixed = outer_mask.copy()
    if COUPLED and SIDE == "dirichlet":
        fixed[iface_dofs] = True
    react = float((rv - gvec)[fixed].sum())
    bvol = np.array(assemble(b_vol).as_numpy)
    load_vol = float(bvol.sum())
    load_if = float(gvec.sum())
    load_c = float(np.array(assemble(C_UFL * uh * v * dx).as_numpy).sum())   # int c u_h: the reaction's share
    imb = abs(react + load_vol + load_if - load_c)
    scale = max(abs(react), abs(load_vol), abs(load_if), abs(load_c))
    # With no volumetric source, no applied interface flux and no reaction (all data
    # zero: no number decides it) the identity has no load term — heat may still be
    # FLOWING, but it flows in and out through Dirichlet faces whose reactions cancel —
    # so it reads 0 = 0 and proves nothing about the coupling.  The RATIO is then
    # |imbalance| / |imbalance| = 1 while meaning nothing, so say so instead of
    # printing a 1.0 that reads as a 100% conservation error.
    if not np.any(bvol) and not np.any(gvec) and load_c == 0.0:
        bal = (f"balance trivially satisfied (no source, no applied "
               f"interface flux and no reaction: the identity reads 0 = 0 and proves nothing "
               f"about the coupling; |imbalance|={imb:.3e})")
    else:
        bal = f"balance {imb:.3e} abs / {imb / scale:.3e} rel"

    if COUPLED:
        print(f"[dune3d {SIDE}] interface n={len(iface_dofs)} area={w.sum():.6g} "
              f"edge_dofs={int(edge.sum())} T=[{T.min():.6g},{T.max():.6g}] "
              f"q=[{Q.min():.6g},{Q.max():.6g}] {bal}")
    else:
        print(f"[dune3d] {bal}")

    # THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN.
    # The audit reads that exact shape, and they read it PER
    # LEVEL: it is how anyone checking the result tells a refined mesh from the same mesh run
    # three times. A number inside a prose sentence does not count, and a
    # wrong number is worse than none: an NDOF that is the same at every level
    # cannot tell a refined mesh from an unrefined one.
    try:
        print(f"\nNDOF = {int(len(np.array(uh.as_numpy)))}")
    except Exception as _ndof_exc:
        print(f"[dune3d] could not report NDOF: {_ndof_exc!r}. Your task's"
              f" execution log needs `NDOF = <integer>` on a line of its own,"
              f" so print your own degree-of-freedom count here.")

    # PER-LEVEL PERSISTENCE: this level's whole field, and its interface trace
    # and flux, named by LEVEL. exports.json is overwritten by the next level;
    # these files are not. Interpolate THESE onto the probe points your task
    # names -- never a file the next level overwrites.
    # A DUMP DEFECT MUST NOT COST YOU THE SOLVE. exports.json is the driver's
    # proof that this participant succeeded, and it is written after these files,
    # so an exception here would throw away a coupling iteration that worked.
    try:
        _uh = np.array(uh.as_numpy)
        with open(f"field_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,z,u\n")
            from openpaso_interface import number_format   # the digits config.json declares (17 where none)
            _num = number_format(_cfg.get("print_digits"))
            for _i in range(len(_uh)):
                _f.write(f"{_num(xd[0][_i])},{_num(xd[1][_i])},{_num(xd[2][_i])},{_num(_uh[_i])}\n")
        # THE LEVEL'S CELLS (cells_level<k>.json beside the field file): every element, its dofs (the rows of the
        # field file) in VTK order
        from openpaso_interface import OwnElements3D, write_cells, write_side_interface_3d
        write_cells(f"cells_level{LEVEL}.json", own_cells, DEGREE)
        # THE INTERFACE FILE (the contract): this side's own trace and own outward conormal flux at the
        # interface points (config.json "interface_points", else every node of its interface faces), each from an
        # element of its own grid containing the point -- not the flux it exports.
        if COUPLED:                                   # the n = 1 case has no interface file
            write_side_interface_3d(f"interface_level{LEVEL}.csv",
                                    OwnElements3D(list(zip(*xd)), own_cells, DEGREE),
                                    [float(_v) for _v in _uh],
                                    (AX, IFACE_POS, (LO[TAN[0]], HI[TAN[0]]), (LO[TAN[1]], HI[TAN[1]])), _cfg, k=K)
    except Exception as _dump_exc:
        # AND KEEP BOTH FILES OR NEITHER. A dump that failed part-way can leave a
        # truncated file, a whole field file with no interface file, or a file an
        # earlier run wrote, and any of them could be read as this level's result.
        # So every file of this level goes, whatever it holds.
        for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
            try:
                Path(_partial).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[dune_ per-level dump] level {LEVEL} dump failed: "
              f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
              f"continues, but this level has no field file to hand in. Fix the\n"
              f"names the dump reads and run this level again.")
    # ── EXPORT SELF-CHECK ─ keep this block, and note it is NOT the conservation
    #    check above. That one tests the discrete divergence theorem, and it says
    #    so itself when there is no source and no applied load: the identity
    #    reads 0 = 0 and proves nothing. So it passes exactly the case this
    #    catches -- a Neumann side whose recovered load is zero in floating
    #    point where one was imported: the no-load answer and a flux of ~0.
    #    Also a non-finite field, and a flux that is
    #    the partner's array negated rather than recovered from this side's own
    #    system.
    if not COUPLED:                                   # the n = 1 case: nothing is exported
        print(NO_INTERFACE)
        return {"gridView": gridView, "space": space, "uh": uh, "x": x,
                "imbalance": imb, "imbalance_rel": imb / scale if scale > 0 else 0.0}
    _chk_vals = np.asarray(T, float).ravel()
    _chk_flux = np.asarray(Q, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or "
                         "fluxes; the solve did not produce a usable field, so "
                         "nothing was exported")
    _chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
                if Path("imports.json").is_file() else {})
    _chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                                for _d in _chk_imp.values()])
                if _chk_imp else np.zeros(0))
    # THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (|A||u| + |b|)_i, the
    # scale of a computed residual (Higham 2002, the componentwise bound for a computed residual; REL_FLOOR openPASO's
    # floating-point zero): its round-off scales with |A||u|, not with the flux. On the interface rows no outer value
    # holds, r = A u - b_vol is the load the import made there. Zero at every such row, while the import's own load on
    # this side's interface cells, int g phi_i ds, is not zero by the same rule: A u equals the volume load there, and
    # the stop says what its vectors show (one measured cause: an interface measure covering no facet). An import
    # whose own load is zero by that rule cannot be told from round-off, and nothing is said (measured: a flux of
    # 1e-15).
    def _face_load(P, cells, q):
        """int g_h phi_i dA at every interface node of a plane interface: g_h the function of the nodal values q on this
        side's own interface cells (index lists into P, the nodes' two in-plane coordinates): P1 triangles (3 nodes,
        exactly), or axis-aligned quadrilaterals of (k + 1)^2 nodes, phi_i the tensor-product Lagrange basis on the
        cell's node lattice (a node's lattice index its position in the cell's box), by the cell's (k + 1) x (k + 1)-point
        Gauss rule (exact: the integrand has degree 2k in each direction)."""
        P, q = np.asarray(P, float), np.asarray(q, float)
        f = np.zeros_like(q)
        for c in cells:
            c = np.asarray(c, int)
            if len(c) == 3:                              # a P1 triangle: int g_h phi_i = |T| (2 g_i + g_j + g_k) / 12
                e1, e2 = P[c[1]] - P[c[0]], P[c[2]] - P[c[0]]
                f[c] += 0.5 * abs(e1[0] * e2[1] - e1[1] * e2[0]) * (q[c] + q[c].sum(axis=0)) / 12.0
                continue
            X, k = P[c], int(round(len(c) ** 0.5)) - 1
            lo_, hi_ = X.min(axis=0), X.max(axis=0)
            ij = np.rint((X - lo_) / (hi_ - lo_) * k).astype(int)
            xg, wg = np.polynomial.legendre.leggauss(k + 1)
            tg, ref = 0.5 * (xg + 1.0), np.linspace(0.0, 1.0, k + 1)
            L1 = np.array([np.prod([(tg - ref[m]) / (ref[a] - ref[m]) for m in range(k + 1) if m != a], axis=0)
                           for a in range(k + 1)])
            phi = np.einsum("ap,bq->abpq", L1, L1)[ij[:, 0], ij[:, 1]].reshape(len(c), -1)
            wq = np.outer(0.5 * wg, 0.5 * wg).ravel() * float(np.prod(hi_ - lo_))
            gq = phi.T @ q[c]
            f[c] += phi @ (gq * wq.reshape(-1, *([1] * (gq.ndim - 1))))
        return f


    if SIDE == "neumann" and _chk_qin.size:
        from openpaso_interface import REL_FLOOR
        from dune.fem.operator import linear as _chk_linear
        _chk_A = _chk_linear(op_free)                 # the unconstrained operator op_free applies, assembled
        op_free.jacobian(uh, _chk_A)
        _chk_on = np.where(~np.asarray(edge, bool))[0]          # the interface dofs no outer value holds
        _chk_ids = np.asarray(iface_dofs, int)[_chk_on]
        _chk_zr = REL_FLOOR * (abs(_chk_A.as_numpy) @ np.abs(np.asarray(uh.as_numpy, float))
                               + np.abs(np.asarray(assemble(b_vol).as_numpy, float)))[_chk_ids]
        _chk_ri = np.abs(np.asarray(rv, float)[_chk_ids])
        _chk_fi = np.abs(_face_load(pts, iface_cells, q_in)[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface flux is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported flux makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery "
                         "from this side's own assembled system")

    # exports.json LAST: the driver takes its existence as proof of success.
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "degree": DEGREE,               # the trace's Lagrange degree along the interface
        "n_points": int(len(iface_dofs)),
        "coordinates": [[float(p[0]), float(p[1]), float(p[2])] for p in pts3],
        "cells": iface_cells,           # the interface cells: node index lists into `coordinates`
        "cell_dim": 2,                  # face cells: the plane interface of a 3-D side
        "values": [float(t) for t in T],
        "normal_fluxes": [float(q) for q in Q],
    }), indent=2))

    return {"gridView": gridView, "space": space, "uh": uh, "x": x,
            "iface_dofs": iface_dofs, "coords": pts3, "pts": pts,
            "weights": w, "T": T, "q": Q, "edge": edge,
            "imbalance": imb, "imbalance_rel": imb / scale if scale > 0 else 0.0}


if __name__ == "__main__":
    main()
