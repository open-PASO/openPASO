"""Kratos Multiphysics participant for the openPASO `couple` driver — 3-D scalar
conduction across a PLANAR interface.  Serves either side of the split.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1, so an
iteration-1 fallback is mandatory), writes exports.json LAST and exits 0.
Needs KratosMultiphysics + ConvectionDiffusionApplication importable in the
interpreter named in `command`. DO NOT GUESS THAT INTERPRETER: take it from
`discover(query='list')`, which reports the one this install actually imports
Kratos with. A system python3 is a common trap — it usually exists, so nothing
looks wrong, and it raises ModuleNotFoundError because the Kratos build targets
a different Python version than the system one.

Physics: steady conduction  -div(K grad T) = f  on one BOX subdomain of a box
split by a plane.  DEGREE 1: structured hexahedral grid cut into tetrahedra
(LaplacianElement3D4N), interface faces FluxCondition3D3N.  DEGREE 2: 27-node
Q2 hexahedra (LaplacianElement3D27N), interface faces FluxCondition3D9N.  The
interface carries either a Dirichlet trace or the natural load.

======================================================================
WHY A SEPARATE 3-D FILE — what is genuinely different, not just bigger
======================================================================
The 2-D participants (participant_kratos.py, participant_kratos_neumann.py,
participant_fenics.py, participant_dune.py) all assume the interface is a LINE
at x = const sampled by ONE coordinate.  Three of their steps are wrong in 3-D
and each fails quietly:

1. ORDERING.  The driver relaxes export vectors ENTRY BY ENTRY, so the export
   order must be identical on every iteration.  In 2-D `argsort(y)` does it.
   In 3-D the interface is a plane and a sort on one coordinate leaves the
   other one in whatever order the mesh happened to number its nodes — stable
   within a run, so nothing complains, but the coupling then relaxes point i of
   this iteration against a DIFFERENT physical point of the last one.  Here the
   order is a tolerance-quantised `lexsort` over BOTH in-plane coordinates.

2. CARRYING A NON-MATCHING PARTNER'S DATA.  In 3-D the partner's interface
   nodes are a 2-D point set: `np.interp` on either axis alone sorts that cloud
   by one coordinate and averages across the other, which produces a smooth,
   plausible, WRONG boundary condition.  `resample_plane` below carries the
   partner's trace by the transfer principle (its docstring states it).  A BILINEAR interpolant of
   the partner's nodes costs the exported flux half its order while the
   temperature field keeps its own, which is what makes it hard to notice:
   its error is a kink on the scale of one partner cell, of amplitude h^2,
   and the discrete Dirichlet-to-Neumann map differentiates it into an O(h)
   flux error.  The partner's own field of degree 1 is such an interpolant,
   and its kinks reach this side's flux the same way where its cells do not
   nest in this side's.  A nearest node is only O(h) and caps the whole
   coupling at first order.

3. FACE INTEGRALS.  In 2-D an interface integral runs along a LINE, its
   weights EDGE LENGTHS (hy, and hy/2 at the two ends).  In 3-D it runs over
   the interface FACES.  The exported flux density solves the faces' own mass
   matrix (consistent_density), and the conservation self-check integrates
   the flux this side applies with  w_i = int_Gamma phi_i ds  (area_weights:
   FACE AREAS), whose sum the run prints as the interface area.  MEASURED on
   the coupling below: the weights sum to 1.000000000 on both halves of the
   unit-square interface at every level, and the 2-D edge-length rule carried
   over (hy at a node, hy/2 at the two ends of each line) gives the applied
   flux an integral 8.97, 16.98 and 32.99 times the true one at 8, 16 and 32
   cells per side: smooth, the right shape, and wrong by a factor that grows
   under refinement.  The printed area is the standing check.

THE SIGN, WHICH IS THE ONLY THING A NEUMANN PARTICIPANT CAN GET SILENTLY WRONG.
Every participant exports its outward normal flux density with respect to ITS
OWN outward normal,  q = -(K grad T) . n_own,  so the two sides of a shared
interface carry OPPOSITE signs.  On this subdomain
      int_Omega K grad T . grad v = int_Omega f v + int_dOmega (K grad T . n) v ds,
and on the interface n_own = -n_partner, so  K grad T . n_own = +q_partner.
The partner's number is therefore applied UNCHANGED — no minus sign anywhere.
FluxCondition3D3N enforces exactly  K grad T . n = FACE_HEAT_FLUX (verified by
a 3-D patch test: T fixed to 0 on x=0, FACE_HEAT_FLUX=1 on the x=1 face of a
unit cube, K=1, no source -> T(x=1) = +1.000000 on every node, i.e. dT/dx=+1
not -1), so

      FACE_HEAT_FLUX  :=  the imported `normal_fluxes`, sign unchanged
                          (carried onto this side's nodes by resample_plane).

If you ever flip that sign to "make the temperatures look right", you have
built a coupling that drives heat the wrong way across the interface and still
converges.  The conservation self-check printed at the end is the guard.

======================================================================
MEASURED — this file did not ship until it converged in a real coupling
(measured again with its density recovery, its rim rule and the transfer of
item 2)
======================================================================
Manufactured two-material 3-D conduction: box [0,1]^3 split by the plane
x = 0.5, one constant k on each half, exact Dirichlet on all five
non-interface faces of each half, so the whole RIM of the interface plane is
an outer Dirichlet edge — the 3-D corner case made as large as it can be.
This file on BOTH halves (the DIRICHLET half on the left, the NEUMANN half on
the right), P1 tetrahedra, coupled through the couple tool on DELIBERATELY
NON-MATCHING interface grids (n cells per unit length here against 4n/3
there), anderson, tol = 1e-9: converged in 28 / 29 / 28 iterations with both
participants reported "responsive".  The Dirichlet half's exported flux in L2
over the interface faces (INTERIOR: the faces with no rim node; RIM: the
others; unguarded: the density with no rim rule):

  n / m                    6/8        12/16      24/32     order
  L2(T) over the WHOLE box 2.853e-03  7.265e-04  1.825e-04  1.97  1.99
  flux, iface INTERIOR     1.486e-02  9.916e-03  5.564e-03  0.58  0.83
  flux, RIM faces          4.234e-02  1.334e-02  4.460e-03  1.67  1.58
  flux, WHOLE interface    4.487e-02  1.662e-02  7.131e-03  1.43  1.22
  flux, WHOLE unguarded    1.465e+00  9.801e-01  6.728e-01  0.58  0.54
  int_Gamma q ds           -1.653483  -1.653185  -1.652907  (exact -1.652829)

THE INTERIOR FLUX IS SET BY THE TRANSFER, not by the recovery (item 2: the
partner's P1 kinks on its non-nested cells), while the temperature converges
at second order.  THE
RIM (consistent_density's rule): without it (the unguarded row) the flux does not converge.  The interior is what
the recovery and the transfer give; the whole interface is what the partner
receives.

CONSERVATION, with the face-area weights: the interface area recovered as
1.000000000 on both halves at every level; each half's discrete divergence
theorem at round-off (relative 2.5e-14 / 2.8e-14 / 5.8e-14 here, 1.1e-14 /
1.9e-13 / 7.5e-13 on the Neumann half); the flux the Neumann half applied (the
L2 projection of this half's export onto its own cells) integrates to this
half's exported integral to 6.2e-15 / 6.0e-15 / 5.9e-15 relative, the
constants lying in the receiving trace space; the two halves' exported
densities, each with its rim rule, balance to 4.3e-04 / 6.0e-05 / 1.0e-05.
With this side as the Neumann half against a non-matching partner (4 cells
per axis against 9 at degree 1, 2 against 5 at degree 2), the flux it applied
integrates to the partner's own integral to 4.3e-16 and 3.0e-15 relative.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication  # noqa: F401

# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, the source, the outer data) come from config.json alone, read by the served block THE PROBLEM'S DATA
#    below, and a datum config.json does not state stops this script before it solves, naming the key.
SIDE       = "dirichlet"     # SETTING: "dirichlet" (import T, export flux) | "neumann"
PARTNER    = "right"         # SETTING: the partner's `name` in your couple(...) call
NX, NY, NZ = 8, 8, 8         # SETTING: this subdomain's OWN mesh; need NOT match the partner (nx, ny, nz per level)
T_INIT     = 295.0           # SETTING: iteration-1 fallback interface temperature (no partner export yet)
Q_INIT     = 0.0             # SETTING: iteration-1 fallback interface flux density
LIN_SOLVER = "amgcl"         # SETTING: "amgcl" (needed in 3-D past ~5k nodes) | "direct"
# ─────────────────────────────────────────────────────────────────────────

# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": ..,
#    "nz": .., "degree": ..} next to this script overrides the mesh knobs and names the level.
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
from openpaso_interface import retired_stop      # a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0 .. Z1 (the box
#    x0 .. z1), K (k: one number, THIS subdomain's one material; a coupled side's interface file takes it), source
#    (source_expr: a function of NumPy arrays x, y, z, sampled at the NODES and interpolated into the space, an
#    O(h^2) load error while f is smooth on this subdomain, whose one material puts any jump of f on the interface)
#    and T_OUTER (outer, read in its form by THE OUTER DATA below).
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import NO_REGIONS_NODAL, problem_data   # NO_REGIONS_NODAL: why it takes no regions
try:
    _D = problem_data(_cfg, dim=3, need=("box", "k", "source_expr", "outer"), regions=NO_REGIONS_NODAL)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1), (Z0, Z1) = _D["box"]
K, source, T_OUTER = _D["k"], _D["source"], _cfg.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])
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

LO = np.array([X0, Y0, Z0], float)
HI = np.array([X1, Y1, Z1], float)
NE = np.array([NX, NY, NZ], int)
from openpaso_interface import declared_degree   # the element is the problem's, declared in config.json
DEGREE, _why_deg = declared_degree(_cfg)        # ("element" or "degree", read as the checks read it)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from "
                     f"config.json. Nothing was solved")
if DEGREE not in (1, 2):
    sys.exit(f"DEGREE = {DEGREE}: this contract serves 1 (P1 tetrahedra) and 2 (Q2 hexahedra)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)
# THE NODE LATTICE: nid[i, j, k], i = 0..DEGREE*NX (and so on), the node at LO + (HI - LO) (i, j, k) / NL.
NL = DEGREE * NE
AX = int(IFACE_AXIS)
TAN = [a for a in (0, 1, 2) if a != AX]          # the two IN-PLANE axes
LEN = HI - LO
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
TOL = coord_tol(_cfg.get("print_digits"), float(np.max(LEN)), [LO, HI])   # config.json declares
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
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))
DIRICHLET_FACES = held_faces(OUTER)


def outer_value(x, y, z):
    """The outer data at points of the held faces (openpaso_interface.outer_at)."""
    return outer_at(OUTER, ((X0, X1), (Y0, Y1), (Z0, Z1)), TOL, x, y, z)

# Uses: KM.
# Leaves:
#   `HEX27`  the node order of Kratos's Hexahedra3D27 as lattice offsets (0, 1 or 2 per axis), 27 triples: the 8
#     corners, the 12 edge midpoints, the 6 face centres, the centre. The served lines read the hexahedra's faces and
#     check the hexahedra with it.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# The Kuhn split of build_model's notes (a negatively oriented LaplacianElement3D4N gave "LUSkylineFactorization:
# Error zero sum"; build_model() re-checks the sign rather than trusting this table).
KUHN = ((0, 1, 3, 7), (0, 1, 7, 5), (0, 2, 7, 3),
        (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 7, 6))
# Read from Kratos itself: geometry.GlobalCoordinates at the reference lattice.
HEX27 = ((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2),
         (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (0, 0, 1), (2, 0, 1), (2, 2, 1), (0, 2, 1),
         (1, 0, 2), (2, 1, 2), (1, 2, 2), (0, 1, 2), (1, 1, 0), (1, 0, 1), (2, 1, 1), (1, 2, 1),
         (0, 1, 1), (1, 1, 2), (1, 1, 1))

_MODEL = None            # keeps the KM.Model alive for the ModelPart's lifetime
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


# ── driver handshake ──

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

    Quantised so that nodes nominally on the same row cannot be split apart by
    round-off into an order that changes with the mesh generator's mood.  The
    driver relaxes entry by entry, so this order IS part of the contract.
    """
    q = np.round(np.asarray(pts, float) / TOL)
    return np.lexsort((q[:, 1], q[:, 0]))


# ── mesh ──
def build_model():
    """Structured hex grid of the box, cut into Kuhn tetrahedra.

    Returns (model_part, nid).  The Model owns the ModelPart, so it is parked in a module global: a
    ModelPart is a C++ object with no __dict__ to hang it on, and letting the
    Model be collected leaves the part dangling.

    THE KUHN SPLIT, a fact about a hexahedron.  With the corners of one hex
    numbered b = i + 2*j + 4*k (i, j, k = 0 or 1, its offset along x, y, z),
    its six tetrahedra, each of positive volume in this node order, are
    (0, 1, 3, 7) (0, 1, 7, 5) (0, 2, 7, 3) (0, 2, 6, 7) (0, 4, 5, 7) (0, 4, 7, 6)
    and the same six in every hex meet their neighbours face to face.
    check_tets() below tests the split you build before anything is solved.
    """
    # Uses: the box X0..X1 by Y0..Y1 by Z0..Z1, NE and NL (the cells and the node lattice per axis), DEGREE and KM.
    # Leaves: no name the served lines read: it is the body of build_model, which returns them for hole 4.
    # The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    global _MODEL
    _MODEL = KM.Model()
    mp = _MODEL.CreateModelPart("thermal")
    mp.ProcessInfo[KM.DOMAIN_SIZE] = 3
    st = KM.ConvectionDiffusionSettings()
    st.SetUnknownVariable(KM.TEMPERATURE)
    st.SetDiffusionVariable(KM.CONDUCTIVITY)
    st.SetVolumeSourceVariable(KM.HEAT_FLUX)
    # FluxCondition3D3N reads its load from the SURFACE source variable named
    # here; leave it FACE_HEAT_FLUX or the condition assembles nothing and the
    # interface silently becomes insulated.
    st.SetSurfaceSourceVariable(KM.FACE_HEAT_FLUX)
    mp.ProcessInfo.SetValue(KM.CONVECTION_DIFFUSION_SETTINGS, st)
    for v in (KM.TEMPERATURE, KM.CONDUCTIVITY, KM.HEAT_FLUX, KM.FACE_HEAT_FLUX,
              KM.REACTION_FLUX):
        mp.AddNodalSolutionStepVariable(v)
    mp.SetBufferSize(1)
    props = mp.CreateNewProperties(1)

    gx = [np.linspace(LO[a], HI[a], NL[a] + 1) for a in range(3)]
    nid = np.zeros(tuple(NL + 1), dtype=np.int64)
    c = 1
    for k in range(NL[2] + 1):
        for j in range(NL[1] + 1):
            for i in range(NL[0] + 1):
                mp.CreateNewNode(c, float(gx[0][i]), float(gx[1][j]), float(gx[2][k]))
                nid[i, j, k] = c
                c += 1

    P = np.stack(np.meshgrid(gx[0], gx[1], gx[2], indexing="ij"), axis=-1)
    e = 1
    if DEGREE == 2:
        for k in range(NE[2]):
            for j in range(NE[1]):
                for i in range(NE[0]):
                    mp.CreateNewElement("LaplacianElement3D27N", e,
                                        [int(nid[2 * i + a, 2 * j + b, 2 * k + cc]) for a, b, cc in HEX27], props)
                    e += 1
        return mp, nid
    for k in range(NE[2]):
        for j in range(NE[1]):
            for i in range(NE[0]):
                corner = [int(nid[i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)])
                          for b in range(8)]
                cp = [P[i + (b & 1), j + ((b >> 1) & 1), k + ((b >> 2) & 1)]
                      for b in range(8)]
                for t in KUHN:
                    a0, a1, a2, a3 = cp[t[0]], cp[t[1]], cp[t[2]], cp[t[3]]
                    if np.dot(np.cross(a1 - a0, a2 - a0), a3 - a0) < 0:
                        t = (t[0], t[1], t[3], t[2])     # keep volumes positive
                    mp.CreateNewElement(
                        "LaplacianElement3D4N", e,
                        [corner[t[0]], corner[t[1]], corner[t[2]], corner[t[3]]],
                        props)
                    e += 1
    return mp, nid
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def face_nodes(nid, name):
    """Node ids on the named box face, e.g. "y1" -> the plane y = Y1."""
    a = AXN.index(name[0])
    hi = name[1] == "1"
    sl = [slice(None)] * 3
    sl[a] = -1 if hi else 0
    return nid[tuple(sl)].ravel()


def interface_triangles(mp, iface_ids):
    """The interface faces, harvested from the elements themselves: triangles of the
    tetrahedra (DEGREE 1), 9-node quadrilaterals of the 27-node hexahedra (DEGREE 2,
    in Kratos's Quadrilateral3D9 order: corners round the face, edge midpoints, centre,
    which is VTK's; read from the HEX27 reference nodes, not from the node positions).

    A tet with exactly 3 nodes on the plane has that triple as one of its
    FACES, and because the plane is a domain boundary the face is a boundary
    face.  Reading the triangles off the elements instead of re-deriving them
    from the Kuhn table means an edit to build_model cannot silently
    desynchronise the quadrature weights from the mesh (verified: the harvested
    triangles of a unit-square interface sum to area 1.000000000000).
    """
    from openpaso_interface import vtk_permutation
    s = set(int(i) for i in iface_ids)
    tris = []
    for el in mp.Elements:
        on = [n for n in el.GetNodes() if n.Id in s]
        if len(on) == 3 and len(el.GetNodes()) == 4:
            tris.append([n.Id for n in on])
        elif len(on) == 9 and len(el.GetNodes()) == 27:
            # the face's nodes put in VTK quadrilateral order by their reference coordinates along the two
            # in-plane axes (HEX27: node a's lattice offsets, halved)
            loc = [a for a, n in enumerate(el.GetNodes()) if n.Id in s]
            perm = vtk_permutation([tuple(HEX27[a][t] / 2 for t in TAN) for a in loc])
            tris.append([on[p].Id for p in perm])
    return tris


def area_weights(mp, tris, index_of):
    """w_i = int_Gamma phi_i ds: for the P1 trace the sum of adjacent triangle
    areas / 3; for the Q2 trace of a 9-node face 1/36 of its area at a corner,
    4/36 at an edge midpoint, 16/36 at the centre.  THESE ARE FACE AREAS, not
    edge lengths (item 3 of the header says what reads them)."""
    w = np.zeros(len(index_of))
    for t in tris:
        p = np.array([[mp.Nodes[i].X, mp.Nodes[i].Y, mp.Nodes[i].Z] for i in t])
        if len(t) == 3:
            a = 0.5 * float(np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])))
            for i in t:
                w[index_of[i]] += a / 3.0
        else:
            a = float(np.linalg.norm(np.cross(p[1] - p[0], p[3] - p[0])))
            for i, c in zip(t, (1, 1, 1, 1, 4, 4, 4, 4, 16)):
                w[index_of[i]] += a * c / 36.0
    return w


def _gamma(n):
    """gamma_n = n u / (1 - n u), u = 2^-53, the bound of n roundings (Higham 2002, Lemma 3.1): the mesh tests'
    zeros. A cell volume from corner differences carries gamma_9 of its six terms' magnitudes (H / 6), a sum of n
    volumes gamma_(n-1) of theirs (Higham 2002, eq. 4.4), and the box's faces sit within TOL of the mesh's."""
    u = 2.0 ** -53
    return n * u / (1.0 - n * u)


def _triple_terms(a, b, c):
    """The sum of the magnitudes of the six terms of the triple product (a x b) . c, row by row: H in _gamma."""
    a, b, c = np.abs(a), np.abs(b), np.abs(c)
    return (c[:, 0] * (a[:, 1] * b[:, 2] + a[:, 2] * b[:, 1]) + c[:, 1] * (a[:, 2] * b[:, 0] + a[:, 0] * b[:, 2])
            + c[:, 2] * (a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0]))


def check_tets(mp):
    """THE MESH TEST: stop before the solve unless the tetrahedra fill this box
    exactly once.

    Kratos assembles any four nodes it is given and never says a mesh is wrong.
    Measured on this install with hex splits cut by hand: a flat tetrahedron
    gives NaN fluxes; a mix of positive and negative ones stops the solve with
    'Error zero sum' or skips it ('ATTENTION! setting the RHS to zero!', the
    field left at its start values); all of them negative gives the right
    field with the flux sign flipped; overlapping ones give a smooth field and
    a wrong flux.
    """
    els = list(mp.Elements)
    con = [[int(n.Id) for n in el.GetNodes()] for el in els]
    if not con or any(len(c) != 4 for c in con):
        print("[kratos3d] MESH TEST not judged: the model part holds no elements, "
              "or elements that are not 4-node tetrahedra.")
        return None
    eid = [int(el.Id) for el in els]
    con = np.asarray(con, dtype=np.int64)
    xyz = {int(n.Id): (float(n.X), float(n.Y), float(n.Z)) for n in mp.Nodes}
    P = np.array([[xyz[int(i)] for i in row] for row in con])
    vol = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]),
                    P[:, 3] - P[:, 0]) / 6.0
    box = float(np.prod(LEN))
    fix = " The Kuhn split in build_model's notes fills a hex exactly once."
    tiny = _gamma(9) * _triple_terms(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], P[:, 3] - P[:, 0]) / 6.0  # its zero
    bad = np.flatnonzero(vol <= tiny)
    if bad.size:
        e = int(bad[0])
        what = ("has zero volume: its four nodes lie in one plane" if vol[e] >= -tiny[e] else
                "has negative volume: its nodes run the other way round (swap two of them)")
        sys.exit(f"MESH TEST: tetrahedron {eid[e]} (nodes {con[e].tolist()}) {what}; "
                 f"{bad.size} of {len(vol)} tetrahedra fail this test.{fix}")
    if abs(vol.sum() - box) > (_gamma(len(vol) - 1) * np.abs(vol).sum() + tiny.sum()
                               + box * (_gamma(5) + 2.0 * TOL * float(np.sum(1.0 / LEN)))):
        sys.exit(f"MESH TEST: the tetrahedra add up to a volume of {vol.sum():.9g} and "
                 f"the box is {box:.9g}: they leave a gap or overlap.{fix}")
    # The faces of a positive tetrahedron (a, b, c, d), each turned outward:
    # (b, c, d), (a, d, c), (a, b, d), (a, c, b).  Two tetrahedra on opposite
    # sides of a face turn it opposite ways, so the turns cancel.
    pick = [1, 2, 3, 0, 3, 2, 0, 1, 3, 0, 2, 1]
    F = con[:, pick].reshape(-1, 3)
    FP = P[:, pick, :].reshape(-1, 3, 3)
    odd = ((F[:, 0] > F[:, 1]).astype(int) + (F[:, 0] > F[:, 2]) + (F[:, 1] > F[:, 2])) % 2
    S = np.sort(F, axis=1)
    m = int(S.max()) + 1
    uk, inv, cnt = np.unique((S[:, 0] * m + S[:, 1]) * m + S[:, 2],
                             return_inverse=True, return_counts=True)
    turn = np.bincount(inv, weights=1.0 - 2.0 * odd, minlength=len(uk))
    # FP is (face, vertex, coordinate): .all(1) runs over a face's three vertices, so a face is on
    # the box's surface when all three share one coordinate of LO or of HI (x == X0, ...).
    rim = ((np.abs(FP - LO) < TOL).all(1) | (np.abs(FP - HI) < TOL).all(1)).any(1)
    lone = (cnt[inv] == 1) & ~rim
    worse = ((cnt[inv] == 2) & (turn[inv] != 0)) | (cnt[inv] > 2)
    hit = np.flatnonzero(lone | worse)
    if hit.size:
        f = int(hit[0])
        who = [eid[int(k) // 4] for k in np.flatnonzero(inv == inv[f])]
        if lone[f]:
            what = ("lies inside the box and no other tetrahedron has it: the "
                    "tetrahedra there leave a gap or overlap, or two neighbouring "
                    "hexes cut their shared face along different diagonals")
        else:
            what = (f"is shared by tetrahedra {who}, not by two from opposite sides "
                    "of it: they overlap")
        sys.exit(f"MESH TEST: face {F[f].tolist()} of tetrahedron {eid[f // 4]} "
                 f"{what}.{fix}")
    print(f"[kratos3d] MESH TEST: {len(vol)} tetrahedra of positive volume fill "
          f"the box exactly once.")
    return None


def check_hexes(mp):
    """THE MESH TEST for DEGREE 2 (node a read back through the element's own geometry). A node list in
    another order is accepted by Kratos and solved without a word, and the field is then wrong."""
    els = list(mp.Elements)
    if not els or any(len(el.GetNodes()) != 27 for el in els):
        sys.exit("MESH TEST: DEGREE 2 needs every element a 27-node hexahedron.")
    # Measured: the pip Kratos 10.3.0 uses ONE point (stiffness rank 3 of 26; a wrong field, no error).
    if len(els[0].GetIntegrationPoints()) < 27:
        sys.exit(f"KRATOS BUILD: this Kratos ({KM.__file__}) integrates the 27-node element with "
                 f"{len(els[0].GetIntegrationPoints())} point(s) instead of 27; run with a Kratos built "
                 f"with openPASO's Q2 patch (KRATOS_PYTHON).")
    vol, vol_abs, vol_zero = 0.0, 0.0, 0.0
    for el in els:
        g = el.GetGeometry()
        for a, o in enumerate(HEX27):
            x = g.GlobalCoordinates(KM.Array3([float(o[0] - 1), float(o[1] - 1), float(o[2] - 1)]))
            if max(abs(x[0] - g[a].X), abs(x[1] - g[a].Y), abs(x[2] - g[a].Z)) > TOL:
                sys.exit(f"MESH TEST: element {el.Id}: its node {a} (id {g[a].Id}) is not at the "
                         f"place Kratos's Hexahedra3D27 order gives it; build the node list "
                         f"from the HEX27 table.")
        c = [np.array([g[a].X, g[a].Y, g[a].Z]) for a in (0, 1, 3, 4)]
        v = float(np.dot(np.cross(c[1] - c[0], c[2] - c[0]), c[3] - c[0]))
        z = _gamma(8) * float(_triple_terms(*(np.atleast_2d(c[k] - c[0]) for k in (1, 2, 3)))[0])   # its zero
        if v <= z:
            sys.exit(f"MESH TEST: element {el.Id} has non-positive volume {v:.3g}: its corners "
                     f"run the other way round.")
        vol, vol_abs, vol_zero = vol + v, vol_abs + abs(v), vol_zero + z
    box = float(np.prod(LEN))
    if abs(vol - box) > (_gamma(len(els) - 1) * vol_abs + vol_zero
                         + box * (_gamma(5) + 2.0 * TOL * float(np.sum(1.0 / LEN)))):
        sys.exit(f"MESH TEST: the hexahedra add up to a volume of {vol:.9g} and the box is "
                 f"{box:.9g}: they leave a gap or overlap.")
    # EVERY FACE OFF THE BOX'S BOUNDARY IS RUN ONCE EACH WAY (as every edge in 2-D): each face's corners, HEX27's first
    # eight, turned outward. A lattice stepped by 1 instead of 2 keeps the volumes above and fails this.
    rings, runs = [], {}
    for ax, end in [(a, e) for a in range(3) for e in (0, 2)]:
        u, w = [a for a in range(3) if a != ax]
        ring = [next(k for k in range(8) if HEX27[k][ax] == end and (HEX27[k][u], HEX27[k][w]) == p)
                for p in ((0, 0), (2, 0), (2, 2), (0, 2))]
        rings.append(ring[::-1] if (end == 2) != (ax != 1) else ring)   # outward: the ring's normal is +x, -y, +z
    for el in els:
        g = el.GetGeometry()
        for ring in rings:
            ids = [int(g[k].Id) for k in ring]
            m = ids.index(min(ids))
            a, b, c, d = ids[m:] + ids[:m]
            xyz = np.array([[g[k].X, g[k].Y, g[k].Z] for k in ring])
            r = runs.setdefault((a, min(b, d), c, max(b, d)), [0, 0, [], bool(
                (np.abs(xyz - LO) < TOL).all(0).any() or (np.abs(xyz - HI) < TOL).all(0).any())])
            r[b > d] += 1
            r[2].append(el.Id)
    inner = [k for k, r in runs.items() if not r[3]]
    odd = [k for k in inner if runs[k][0] != runs[k][1]]
    if odd:
        p, q, held, _rim = runs[odd[0]]
        sys.exit(f"MESH TEST: the face with corner nodes {list(odd[0])} is off the box's boundary; of the hexahedra "
                 f"{held} holding it, {p} run it one way and {q} the other (corners turned outward by HEX27's "
                 f"order). Hexahedra filling the box once, node to node, run each such face once each way; "
                 f"{len(odd)} of the {len(inner)} such faces are not.")
    print(f"[kratos3d] MESH TEST: {len(els)} 27-node hexahedra in Kratos's order fill the box.")


def consistent_density(R, edge, pts, cells):
    """The density q on the interface with int_Gamma q phi_i ds = R_i (openpaso_density.trace_density, the mass of
    the interface's own cells: P1 triangles of the tetrahedra, 9-node faces of the hexahedra). A rim node on an
    outer Dirichlet face carries that face's reaction too: its row is dropped, its value the degree-k polynomial
    through the next k + 1 lattice lines. Returns (with that rule, without it)."""
    from openpaso_density import trace_density
    P, B = [tuple(p) for p in np.asarray(pts, float)], np.asarray(R, float).tolist()
    return (np.asarray(trace_density(P, cells, B, [bool(e) for e in edge])),
            np.asarray(trace_density(P, cells, B)))


# Uses: LIN_SOLVER and KM.
# Leaves: no name the served lines read: the linear solver hole 6 builds the strategy with.
# The lines after it stop when on a coupled side IFACE_POS is not a face of the box along its axis, when on a coupled
# side DIRICHLET_FACES lists the interface's face, or when NX, NY or NZ is less than one.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
def linear_solver():
    if LIN_SOLVER == "direct":
        return KM.SkylineLUFactorizationSolver()
    # A skyline LU on a 3-D tet mesh is O(n^{7/3}) (19.6 s against AMGCL's 2.0 s at 15625 nodes); the tolerance is
    # TIGHT: the exported flux is A u - b, so any slack in u shows up undivided in what the partner consumes.
    return KM.AMGCLSolver(KM.Parameters("""{
        "solver_type": "amgcl", "smoother_type": "spai0", "krylov_type": "cg",
        "coarsening_type": "aggregation", "max_iteration": 5000,
        "tolerance": 1e-13, "verbosity": 0, "scaling": false }"""))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end


def main():
    if COUPLED and abs(IFACE_POS - LO[AX]) > TOL and abs(IFACE_POS - HI[AX]) > TOL:
        sys.exit(f"IFACE_POS={IFACE_POS} is not a {AXN[AX]}-face of this box "
                 f"[{LO[AX]},{HI[AX]}] — nothing is shared with the partner")
    if COUPLED and IFACE_FACE in DIRICHLET_FACES:
        sys.exit(f"DIRICHLET_FACES lists '{IFACE_FACE}', which IS the interface. "
                 f"The outer condition would overwrite the coupling and the run "
                 f"would still exit 0 with a plausible export.")
    if np.any(NE < 1) or NE[AX] < 1:
        sys.exit(f"NX,NY,NZ = {tuple(NE)}: need at least one element per axis, "
                 f"and >= 1 across the interface axis so the interface plane and "
                 f"the opposite face do not land on the same nodes")

    # Uses: build_model.
    # Leaves:
    #   `mp`  a ModelPart of the box: LaplacianElement3D4N tetrahedra (six per cell, of positive volume) at DEGREE 1,
    #     LaplacianElement3D27N hexahedra at DEGREE 2, its nodes carrying TEMPERATURE, CONDUCTIVITY, HEAT_FLUX,
    #     FACE_HEAT_FLUX and REACTION_FLUX.
    #   `nid`  an integer array of node ids of shape (NL[0] + 1, NL[1] + 1, NL[2] + 1), the lattice point's node in mp.
    # The lines after it stop when an element has zero or negative volume, when the elements' volumes do not add up to
    # the box's, when a tetrahedron's face inside the box is not shared by one tetrahedron from its other side, when at
    # degree 2 an element is not a 27-node hexahedron, when this Kratos integrates the 27-node element with fewer than
    # 27 points, when a 27-node hexahedron's node is not where Kratos's Hexahedra3D27 order puts it, when a face of the
    # hexahedra off the box's boundary is not run once each way, or when this side's space has no node on the declared
    # interface plane.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    mp, nid = build_model()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    check_tets(mp) if DEGREE == 1 else check_hexes(mp)   # THE MESH TEST (served), before anything is solved

    # THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes): which nodes
    # lie on the interface plane is the coupling's bookkeeping, not the solve's, so they are read here from the model
    # part's own nodes, never by a place in the mesh's numbering: every node on the plane x[AX] = IFACE_POS, once,
    # ordered on the plane below; a mesh with no node on it stops there.
    if COUPLED:                                      # the n = 1 case has no interface
        from openpaso_interface import interface_nodes
        _all = [(int(n.Id), [n.X, n.Y, n.Z]) for n in mp.Nodes]
        _rows, _pts = interface_nodes([_p for _i, _p in _all], TOL, AX, IFACE_POS, dim=3)
        ids_raw = np.array([_all[_r][0] for _r in _rows], dtype=int)
        pts_raw = np.asarray(_pts, float)            # (n, 3), row k for ids_raw[k]
        order = order_plane(pts_raw[:, TAN])
        ids = ids_raw[order]
        pts3 = pts_raw[order]
        pts = pts3[:, TAN]
        index_of = {int(i): n for n, i in enumerate(ids)}

        tris = interface_triangles(mp, ids)
        cells = [[index_of[int(i)] for i in c] for c in tris]       # the interface cells, as indices of `ids`
        w = area_weights(mp, tris, index_of)

    # Uses: mp and nid, K, source, DIRICHLET_FACES, face_nodes and outer_value.
    # Leaves:
    #   `mp`  with every node's CONDUCTIVITY K, its HEAT_FLUX the source there and its FACE_HEAT_FLUX zero, and the
    #     TEMPERATURE of every node of the faces DIRICHLET_FACES names fixed at the outer data there, no other node fixed.
    #   `outer_ids`  a set of the ids of those fixed nodes: the served lines tell the interface's rim from it.
    # The lines after it stop when imports.json holds several blocks and none is PARTNER's, when the partner's exported
    # coordinates have fewer than three components, or when a node is held or free otherwise than the data say, or held
    # at another value than the outer data there.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    # ── material, source, outer Dirichlet ──
    XYZ = np.array([[n.X, n.Y, n.Z] for n in mp.Nodes])
    fval = np.broadcast_to(np.asarray(
        source(XYZ[:, 0], XYZ[:, 1], XYZ[:, 2]), float), (len(XYZ),))
    for n, fv in zip(mp.Nodes, fval):
        n.SetSolutionStepValue(KM.CONDUCTIVITY, float(K))
        n.SetSolutionStepValue(KM.HEAT_FLUX, float(fv))
        n.SetSolutionStepValue(KM.FACE_HEAT_FLUX, 0.0)

    outer_ids = set()
    for name in DIRICHLET_FACES:
        fids = face_nodes(nid, name)
        fxyz = np.array([[mp.Nodes[int(i)].X, mp.Nodes[int(i)].Y,
                          mp.Nodes[int(i)].Z] for i in fids])
        gv = np.broadcast_to(np.asarray(
            outer_value(fxyz[:, 0], fxyz[:, 1], fxyz[:, 2]), float), (len(fids),))
        for i, val in zip(fids, gv):
            n = mp.Nodes[int(i)]
            n.SetSolutionStepValue(KM.TEMPERATURE, float(val))
            n.Fix(KM.TEMPERATURE)
            outer_ids.add(int(i))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

    # Interface nodes that ALSO sit on an outer Dirichlet face: in 3-D that is
    # the whole RIM of the interface plane, not the two corner nodes of 2-D.
    edge = np.array([int(i) in outer_ids for i in ids]) if COUPLED else np.zeros(0, bool)

    # ── the interface ──
    imp = read_imports() if COUPLED else None         # the n = 1 case reads no imports
    if not COUPLED:
        q_in = None                                   # no partner, nothing applied at an interface
    elif SIDE == "dirichlet":
        # The RIM is claimed by both conditions, and the rule is explicit: on the rim the OUTER condition wins (the
        # modeller's known data; the interface value is only the partner's current iterate).
        free = ~edge
        T_in = resample_plane(imp, "values", T_INIT, pts, cells)[free]
        for i, val in zip(ids[free], T_in):
            n = mp.Nodes[int(i)]
            n.SetSolutionStepValue(KM.TEMPERATURE, float(val))
            n.Fix(KM.TEMPERATURE)
        q_in = None
    else:
        q_in = resample_plane(imp, "normal_fluxes", Q_INIT, pts, cells)
        for i, val in zip(ids, q_in):
            mp.Nodes[int(i)].SetSolutionStepValue(KM.FACE_HEAT_FLUX, float(val))
        props = mp.GetProperties()[1]
        for c, t in enumerate(tris):
            mp.CreateNewCondition("FluxCondition3D3N" if len(t) == 3 else "FluxCondition3D9N",
                                  c + 1, t, props)

    # WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held
    #   on outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An
    #   outer piece the outer data hold is held, with its corners and with an end of the interface on it; the interface
    #   is held on the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state
    #   natural, or inside the domain, is free. Every component of a vector field follows its node's piece. With no
    #   interface declared (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the solve:
    #   a node whose TEMPERATURE is fixed (IsFixed) is held, at the value it carries.
    from openpaso_interface import held_boundary_reason
    _hn = list(mp.Nodes)
    _why = held_boundary_reason([[_n.X, _n.Y, _n.Z] for _n in _hn], [_n.IsFixed(KM.TEMPERATURE) for _n in _hn], OUTER,
                                ((X0, X1), (Y0, Y1), (Z0, Z1)), TOL, _GAMMA, SIDE == "dirichlet",
                                values=[_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in _hn], cfg=_cfg)
    if _why:
        raise SystemExit(f"OUTER BOUNDARY: {_why}. A held node is one whose TEMPERATURE is fixed "
                         f"(node.Fix(KM.TEMPERATURE)), at the value it carries: fix exactly the nodes of the faces the "
                         f"outer data hold (DIRICHLET_FACES), each at its data, and no other. Nothing was solved.")

    # Uses: mp, linear_solver and KM.
    # Leaves:
    #   `mp`  solved: every node's TEMPERATURE and every fixed node's REACTION_FLUX (the flux and the self-check read
    #     it): the temperature dofs added with REACTION_FLUX as their reaction (VariableUtils' AddDof, its second
    #     argument) and the strategy run with its reactions computed (CalculateReactionsFlag, its fourth argument).
    # The lines after it stop when a value of the solved field is not finite, when an exported value or flux is not
    # finite, when on the Neumann role the right-hand sides of the interface flux conditions are zero in floating point
    # at every interface node no outer value holds, while the import's own load there is not, when on the Dirichlet role
    # the exported flux is the partner's array negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    KM.VariableUtils().AddDof(KM.TEMPERATURE, KM.REACTION_FLUX, mp)
    scheme = KM.ResidualBasedIncrementalUpdateStaticScheme()
    builder = KM.ResidualBasedBlockBuilderAndSolver(linear_solver())
    strategy = KM.ResidualBasedLinearStrategy(mp, scheme, builder,
                                              True, False, False, False)
    strategy.Initialize()
    strategy.Solve()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    from openpaso_interface import refuse_non_finite
    # served: a solved field that is not finite stops every side here, with one code too
    refuse_non_finite([_n.GetSolutionStepValue(KM.TEMPERATURE) for _n in mp.Nodes])

    if COUPLED:                                      # the n = 1 case recovers no interface flux
        T = np.array([mp.Nodes[int(i)].GetSolutionStepValue(KM.TEMPERATURE) for i in ids])
        r = np.array([mp.Nodes[int(i)].GetSolutionStepValue(KM.REACTION_FLUX) for i in ids])

        if SIDE == "dirichlet":
            # ── THE CONSISTENT (REACTION) FLUX ──
            # NOT A GRADIENT RECOVERY: a projected or differenced P1 gradient is O(h) on the boundary (measured against
            # the manufactured solution below: order ~1, this recovery ~2).
            #
            # From  a(u,v) - (f,v) = int_dOmega (K grad u . n) v ds
            #                      = -int_Gamma qn v ds
            # it follows that for every basis function phi_i on the interface
            #     int_Gamma qn phi_i ds = -r_i,   r = A u_h - b
            # with r the UNCONSTRAINED residual on the constrained rows — which is
            # precisely what Kratos calls the REACTION: its builder recomputes the
            # RHS with NO Dirichlet condition applied and stores (A u_h - b)_i at
            # every fixed dof.  The export is the density whose functional this is,
            # the face's mass solved (consistent_density, which also takes the rim).
            Q, Q_raw = consistent_density(-r, edge, pts, cells)
        else:
            # ── NEUMANN SIDE: what the CONDITIONS actually assembled ──
            # Kratos stores REACTION_FLUX only on FIXED dofs, so the Dirichlet
            # branch's route is closed here — the interface dofs are free and read
            # back as zero.
            #
            # THE ECHO -q_in IS RIGHT IN ALGEBRA AND WORTHLESS AS EVIDENCE: it never passes through the solve, so wrong
            # facets, a wrong sign or a broken area weight leave it unchanged (an interface mutation that keeps the
            # self-convergence order at ~1.85 moves the flux mismatch from round-off to O(1) only when the conditions are
            # asked). So the conditions are asked: the sum of each one's own right-hand side MEASURES what entered the
            # system, int_Gamma g phi_i ds when built right, and consistent_density turns it into the density (for an
            # exact solve, on those rows the assembled load is A u - b_vol).
            info = mp.ProcessInfo
            rhs_i = np.zeros(max(n.Id for n in mp.Nodes) + 1)
            rhs_abs = np.zeros_like(rhs_i)        # the sum of the terms' magnitudes: the scale of that computed sum
            for cond in mp.Conditions:
                vec = KM.Vector()
                cond.CalculateRightHandSide(vec, info)
                for k, nd in enumerate(cond.GetNodes()):
                    rhs_i[nd.Id] += float(vec[k])
                    rhs_abs[nd.Id] += abs(float(vec[k]))
            # r: the assembled interface load. For an exact solve the discrete
            # equation on these rows reads (A u)_i = b_vol,i + r_i, so r is
            # A u - b_vol there, with a PLUS sign; the outward density's
            # functional is then -r_i.
            r = np.array([rhs_i[int(i)] for i in ids])
            Q, Q_raw = consistent_density(-r, edge, pts, cells)

    # ── CONSERVATION SELF-CHECK: the discrete divergence theorem ──
    # Summing the unconstrained residual r = A u - b over ALL nodes gives
    # sum_i r_i = -sum_i b_i, because sum_i A_ij = int K grad(sum_i phi_i) .
    # grad phi_j = 0 (the phi_i are a partition of unity).  r vanishes on free
    # rows, so over the FIXED rows alone
    #     sum_{fixed} r_i + int_Omega f dOmega + int_Gamma q_applied ds = 0
    # exactly, at round-off, for ANY mesh — where the interface term is present
    # only on the Neumann side (on the Dirichlet side the interface rows are
    # themselves fixed and already counted).  It is not a discretisation check.
    fixed_ids = set(outer_ids) | (set(int(i) for i in ids)
                                  if COUPLED and SIDE == "dirichlet" else set())
    react = sum(mp.Nodes[i].GetSolutionStepValue(KM.REACTION_FLUX) for i in fixed_ids)
    load_vol = 0.0
    for el in mp.Elements:
        nds = el.GetNodes()
        p = np.array([[n.X, n.Y, n.Z] for n in nds])
        if len(nds) == 4:
            det = float(np.linalg.det(np.column_stack((p[1] - p[0], p[2] - p[0],
                                                       p[3] - p[0]))))
            load_vol += (abs(det) / 6.0) * sum(
                n.GetSolutionStepValue(KM.HEAT_FLUX) for n in nds) / 4.0
        else:   # a brick (Kratos order): int N = vol 1/216 corner, 4/216 edge, 16/216 face, 64/216 centre
            vol = abs(float(np.linalg.det(np.column_stack((p[1] - p[0], p[3] - p[0], p[4] - p[0])))))
            load_vol += vol * sum(c * n.GetSolutionStepValue(KM.HEAT_FLUX) for c, n in
                                  zip((1,) * 8 + (4,) * 12 + (16,) * 6 + (64,), nds)) / 216.0
    load_if = 0.0 if q_in is None else float(np.dot(w, q_in))
    imb = abs(react + load_vol + load_if)
    scale = max(abs(react), abs(load_vol), abs(load_if))
    # With no volumetric source and no applied interface flux (both data zero: no
    # number decides it) the identity has no load term — heat may still be FLOWING,
    # but it flows in and out through Dirichlet faces whose reactions cancel — so it
    # reads 0 = 0 and proves nothing about the coupling.  The RATIO is then
    # |imbalance| / |imbalance| = 1 while meaning nothing, so say so instead of
    # printing a 1.0 that reads as a 100% conservation error.
    if (not any(n.GetSolutionStepValue(KM.HEAT_FLUX) for n in mp.Nodes)
            and (q_in is None or not np.any(np.asarray(q_in, float)))):
        bal = (f"balance trivially satisfied (no source and no applied "
               f"interface flux: the identity reads 0 = 0 and proves nothing "
               f"about the coupling; |imbalance|={imb:.3e})")
    else:
        bal = f"balance {imb:.3e} abs / {imb / scale:.3e} rel"

    if COUPLED:
        print(f"[kratos3d {SIDE}] interface n={len(ids)} tris={len(tris)} "
              f"area={w.sum():.6g} edge_nodes={int(edge.sum())} "
              f"T=[{T.min():.6g},{T.max():.6g}] q=[{Q.min():.6g},{Q.max():.6g}] {bal}")
    else:
        print(f"[kratos3d] {bal}")

    # THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN.
    # The audit reads that exact shape, and they read it PER
    # LEVEL: it is how anyone checking the result tells a refined mesh from the same mesh run
    # three times. A number inside a prose sentence does not count, and a
    # wrong number is worse than none: an NDOF that is the same at every level
    # cannot tell a refined mesh from an unrefined one.
    try:
        print(f"\nNDOF = {int(len(mp.Nodes))}")
    except Exception as _ndof_exc:
        print(f"[kratos3d] could not report NDOF: {_ndof_exc!r}. Your task's"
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
        with open(f"field_level{LEVEL}.csv", "w") as _f:
            _f.write("x,y,z,u\n")
            from openpaso_interface import number_format   # print_digits, else 17
            _num = number_format(_cfg.get("print_digits"))
            for _n in mp.Nodes:
                _f.write(f"{_num(_n.X)},{_num(_n.Y)},{_num(_n.Z)},{_num(_n.GetSolutionStepValue(KM.TEMPERATURE))}\n")
        # THE INTERFACE FILE (the contract): this side's own trace and its own outward
        # conormal flux q = -(K grad u_h) . n at the interface points (config.json
        # "interface_points": [[x, y, z], ..], declared_interface_points, else every
        # node of its own interface faces), each from an element of its own mesh
        # containing the point, with its own outward normal -- not the flux it exports
        # or receives. openpaso_interface is on the import path couple and couple_levels
        # give a participant.
        from openpaso_interface import OwnElements3D, vtk_permutation, write_cells, write_side_interface_3d
        _ix = {int(_n.Id): _i for _i, _n in enumerate(mp.Nodes)}
        # THE LEVEL'S CELLS (cells_level<k>.json): each element's nodes as rows of the field file, in VTK order,
        # put there from Kratos's own reference nodes (Tetrahedra3D4: (0,0,0) (1,0,0) (0,1,0) (0,0,1);
        # Hexahedra3D27: the HEX27 table, its lattice offsets halved)
        _perm = vtk_permutation([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)] if DEGREE == 1 else
                                [tuple(o / 2 for o in h) for h in HEX27])
        _cells = [[_ix[int(el.GetNodes()[a].Id)] for a in _perm] for el in mp.Elements]
        write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
        if COUPLED:                                   # the n = 1 case has no interface file
            write_side_interface_3d(f"interface_level{LEVEL}.csv",
                                    OwnElements3D([(_n.X, _n.Y, _n.Z) for _n in mp.Nodes], _cells, DEGREE),
                                    [float(_n.GetSolutionStepValue(KM.TEMPERATURE)) for _n in mp.Nodes],
                                    (AX, float(IFACE_POS), (float(LO[TAN[0]]), float(HI[TAN[0]])),
                                     (float(LO[TAN[1]]), float(HI[TAN[1]]))), _cfg, k=K)
    except Exception as _dump_exc:
        # AND KEEP ALL OF THEM OR NONE. A dump that failed part-way can leave a
        # truncated file, a whole field file with no interface file, or a file an
        # earlier run wrote, and any of them could be read as this level's result.
        # So all of this level's files go, whatever they hold.
        for _partial in (f"field_level{LEVEL}.csv", f"cells_level{LEVEL}.json", f"interface_level{LEVEL}.csv"):
            try:
                Path(_partial).unlink(missing_ok=True)
            except OSError:
                pass
        print(f"[kratos_ per-level dump] level {LEVEL} dump failed: "
              f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
              f"continues, but this level has no field file to hand in. Fix the\n"
              f"names the dump reads and run this level again.")
    # ── EXPORT SELF-CHECK ─ keep this block. The conservation check above reads 0 = 0 without a load, so it passes
    #    the case this catches: a Neumann side whose recovered load is zero in floating point where one was imported.
    if not COUPLED:                                   # the n = 1 case: nothing is exported
        print(NO_INTERFACE)
        return {"mp": mp, "nid": nid, "imbalance": imb, "imbalance_rel": imb / scale if scale > 0 else 0.0}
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
    # THE INTERFACE'S FLUX CONDITIONS ASSEMBLED A LOAD. On this side r is the sum of the flux conditions' own right-hand
    # sides at each interface node (above), zero in floating point where |r_i| <= REL_FLOOR times the sum of their
    # magnitudes (Higham 2002, the bound of a computed sum; REL_FLOOR openPASO's floating-point zero). Zero at every
    # interface node no outer value holds, while the import's own load there, int g phi_i ds, is not zero by the same
    # rule: the conditions assembled no load at those nodes, and the stop says so. An import whose own load is zero by
    # that rule cannot be told from round-off, and nothing is said.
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
        _chk_on = np.where(~np.asarray(edge, bool))[0]          # the interface nodes no outer value holds
        _chk_zr = REL_FLOOR * np.array([rhs_abs[int(i)] for i in ids])[_chk_on]
        _chk_ri = np.abs(np.asarray(r, float)[_chk_on])
        _chk_fi = np.abs(_face_load(pts, cells, q_in)[_chk_on])
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: r, the sum of the interface flux conditions' own right-hand sides at "
                             f"each node, is zero in floating point at the {_chk_on.size} interface nodes no outer value "
                             f"holds (|r_i| at most {_chk_x:.1e}, within REL_FLOOR of its terms), while the imported flux "
                             f"makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: the interface's "
                             f"flux conditions assembled no load at those nodes. Do not couple on")
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery "
                         "from this side's own assembled system")

    # exports.json LAST: the driver takes its existence as proof of success.
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": int(len(ids)),
        "coordinates": [[float(p[0]), float(p[1]), float(p[2])] for p in pts3],
        "values": [float(t) for t in T],
        "normal_fluxes": [float(q) for q in Q],
        "degree": DEGREE,
        "cells": cells,                 # the interface cells: node index lists into `coordinates`, VTK order
        "cell_dim": 2,                  # face cells: the plane interface of a 3-D side
    }), indent=2))

    return {"mp": mp, "nid": nid, "iface_ids": ids, "coords": pts3, "pts": pts,
            "weights": w, "T": T, "q": Q, "q_raw": Q_raw, "edge": edge,
            "tris": tris, "imbalance": imb, "imbalance_rel":
            imb / scale if scale > 0 else 0.0}


if __name__ == "__main__":
    main()
