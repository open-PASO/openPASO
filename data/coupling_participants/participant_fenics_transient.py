"""FEniCSx (dolfinx) TRANSIENT participant for the openPASO `couple` driver.

Transient conduction  rhoc dT/dt - div(K grad T) = F_SRC(x, y, t)  on ONE
rectangular subdomain of a domain split by the straight interface config.json
declares, x = IFACE_X.
Time integration is the theta-scheme; THETA = 0.5 is Crank-Nicolson and is
SECOND ORDER, which is what makes an order-2 space-time result reachable at all.

CONTRACT (do not change): runs in its work_dir with no arguments; a coupled side reads
imports.json (written every iteration; it is `{}` on iteration 1), writes
exports.json LAST, exits 0.

THE TIME-COUPLING DECISION — THIS FILE IMPLEMENTS A WAVEFORM EXCHANGE.
ONE run of this script marches the WHOLE coupling window T_START -> T_END and
exchanges the ENTIRE interface trace in one exports.json:

    values[i][n]        = T at interface point i at time level t^(n+1)
    normal_fluxes[i][n] = the THETA-AVERAGED outward normal flux density at
                          interface point i over step n  (see THE FLUX below)

both of shape (n_points, N_STEPS). The driver's fixed-point iteration therefore
converges the whole space-TIME interface trace at once — classical Dirichlet-
Neumann WAVEFORM RELAXATION. `values` and `normal_fluxes` carry the same layout
every iteration, which is what the driver requires.

WHY, AND NOT "COUPLE ONCE PER TIME STEP". Coupling once per time step means:
exchange, sub-iterate to convergence, THEN advance. Inside ONE `couple` call
that is not merely inconvenient, it is unreachable, for three checkable reasons:

  1. THE EXCHANGE HAS NO TIME AXIS. The driver rebuilds every payload through
     `InterfaceData.to_dict()`, which emits exactly five keys — field_name,
     n_points, coordinates, values, normal_fluxes. Any extra key you write
     (`"times"`, `"step"`) is dropped on the round trip and the partner never
     sees it. A per-step protocol needs to say WHICH step a payload belongs to,
     and there is nowhere to say it.
  2. A PARTICIPANT WITH HIDDEN TIME STATE BREAKS THE DRIVER'S OWN PROBES. The
     driver runs each participant SEVERAL TIMES ON IDENTICAL imports — once per
     replicate for `noise_replicates`, and again in
     `probe_interface_sensitivity`. A script that advances an internal step
     counter answers the same question differently every time, so the driver
     measures a residual "noise floor" that is really the time march, and the
     sensitivity probe reads a response that is really the next time step.
     Both mis-readings are silent. A waveform participant has no such state:
     measured on the coupled runs below, the probe's repeat-run noise came out
     EXACTLY 0.0 for both participants, so its interface sensitivity (S = 1.0
     for both) means what it says.
  3. THE DRIVER'S CONVERGENCE TEST IS "THE EXPORT STOPPED CHANGING". A
     participant that advances time whenever it likes satisfies that only by
     accident: one flat time step makes the residual dip, the driver declares
     convergence at step 3 of 20, and the reported answer is at the wrong TIME
     with nothing anywhere saying so. And because the driver is a JACOBI sweep
     (both participants see the PREVIOUS iteration's exports), two participants
     deciding independently when to advance can desynchronize in time.

WHAT PER-TIME-STEP COUPLING WOULD COST IF YOU WANT IT ANYWAY. It is a legitimate
design and it stays inside this contract, but the time loop moves OUT of the
participant and into a script you write around the driver: call `couple(...)`
N_STEPS times; before call n, write the step's t^n / t^(n+1) into a small
control file this script reads, and let the participant restart from the field
dump it writes (see FIELD DUMP below). Every call is then a plain steady-looking
fixed point over one step and every guard above still works. The price:
  * N_STEPS driver invocations instead of one, each paying its own start-up,
    its own sensitivity probe (one extra solve per participant per call) and
    its own noise-floor replicates if you use them;
  * restart files, i.e. real state on disk between calls, so the participant is
    no longer a pure function of imports.json — the property this file relies on;
  * you own the outer loop, so you own its correctness (a per-step call that
    fails to converge must abort the march, not continue).
  What you buy: exchange memory O(n_points) instead of O(n_points x N_STEPS);
  a residual that measures ONE step, so a hard step cannot hide behind easy
  ones; and per-step iteration counts.

WHAT THE WAVEFORM CHOICE COSTS HERE. exports.json holds 2 x n_points x N_STEPS
numbers — measured on the finest level of this file's own verification, 97
points x 80 steps = 15520 numbers and 422-430 KB of JSON per participant per
iteration — and every driver iteration re-solves the ENTIRE window, so the
total linear-solve count is n_iter x N_STEPS. Measured on the manufactured
two-material problem below, with h and dt halved together over four levels: the
whole window converged to an export residual of 5.6e-10 to 6.1e-10 in 19 driver
iterations AT EVERY LEVEL. The waveform
iteration count did not move with h or dt, nor with the WINDOW LENGTH at a
fixed dt (19 iterations for T_END = 1, 2 and 4 at lvl0), which is what makes
this cost predictable; the exchange does grow with the window, so for a long
horizon split the run into several windows (each one `couple` call, restarting
from the field dump) rather than one enormous window.

WHICH SIDE TAKES THE DIRICHLET ROLE DECIDES HOW FAST THIS CONVERGES, IF AT ALL,
and that is a property of the PAIR, not of this file. For two subdomains the
Dirichlet-Neumann iteration contracts like

    rho ~ (K_dirichlet / K_neumann) * (width_neumann / width_dirichlet)

so THE DIRICHLET ROLE BELONGS ON THE SOFTER SIDE: small K, or a wide
subdomain. Measured on the problem below (K = 1.7 across a width of 0.4 against a
conductivity of 0.35 across a width of 0.6, so rho ~ 7.3 the wrong way round), with nothing
changed between the runs but the two SIDE strings:
  * Dirichlet on the K = 1.7 side: the driver's residual GREW, from 1.3 at
    iteration 2 to 2.2, then fell slowly — NOT CONVERGED in 40 iterations
    (8.3e-04, 2.4e-04, 4.2e-04 at the 40th), at all three refinement levels
    tried. The participants were reported `responsive`, the exports were
    finite; the only signal was the residual history.
  * Dirichlet on the K = 0.35 side: converged to 6.1e-10 or less in 19
    iterations at every level, order 2.00 in space-time.
If the roles are FIXED because one backend can only take one of them, give the
driver iterations: measured at lvl0 on the wrong assignment above, the default
(Anderson) converged in 145 iterations (238 s) against 19 (31 s) with the roles
the right way round, to the same final-time field error, 1.58e-03; plain
relaxation (window=0) with theta0 = 0.12 ~ 1/(1+rho) converged in
313 iterations (509 s), and with theta0 = 0.5 its residual stayed above 1 for
40 iterations.

THE TWO PARTICIPANTS MUST BE GIVEN THE SAME t0, t_end, N_STEPS AND THETA.
Point 1 above is also a hole: the payload cannot carry the time grid, so a
partner configured with a different window produces a trace this script cannot
tell from a correct one unless its LENGTH differs. Equal dt is NOT checkable
from the payload and is on you.

THE FLUX IS THETA-AVERAGED, AND THAT IS NOT A DETAIL. The theta-scheme's
discrete residual on a constrained row is

    r_i = (M/dt + THETA*A) u^(n+1) - (M/dt - (1-THETA)*A) u^n
          - THETA*F^(n+1) - (1-THETA)*F^n
        = -[ THETA * int_Gamma q^(n+1) phi_i ds
             + (1-THETA) * int_Gamma q^n phi_i ds ]  + O(dt^2)

so the reaction recovers the THETA-WEIGHTED AVERAGE of the flux over the step,
NOT the flux at t^(n+1). That is exactly the quantity the Neumann side needs:
its own theta-scheme right-hand side asks for THETA*N^(n+1) + (1-THETA)*N^n,
i.e. the same average, applied UNCHANGED as `+ int g v ds`. So the two sides
match term for term with no time interpolation anywhere. Reading r_i as "the
flux at t^(n+1)" instead and handing that over is a first-order error in dt
injected straight into an otherwise second-order coupling — it does not look
like a bug, it looks like a scheme that stalled at order 1. The Neumann side's
free rows read back the same average (ONE FORMULA, BOTH SIDES, in the march).

FIELD DUMP. The contract carries interface data only, so a transient run that
returns nothing but the interface is useless: this script writes
`field_final.npz` (dof coordinates, the final-time nodal field, the nodal
volume weights int phi_i dx, and the time grid) BEFORE exports.json. Anything
written after exports.json is a contract violation.

  A PROBED RUN LEAVES THE CONVERGED FIELD ON DISK. run_coupling(probe=True)
  ends by calling probe_interface_sensitivity, which re-runs every participant
  TWICE more — once on the same imports, once with every exchanged number
  nudged by 1e-3 relative — and then restores each participant's whole work
  directory. Measured on the four levels below: field_final.npz and
  field_level<k>.csv were byte-identical before and after the probe, on both
  sides. The driver leaves the converged imports.json in place, and this
  participant is a pure function of it.

MEASURED (this file, through openPASO's own `run_coupling`, on a manufactured
two-material problem built for it: the rectangle [0, 1] x [0, 0.4] split by the
straight interface x = 0.6, k = 0.35 / rhoc = 0.8 on the Dirichlet side
against k = 1.7 / rhoc = 2.1, an exact solution quadratic in x and cosine in y
times 1 - exp(-2.5 t), zero initial condition, exact Dirichlet data on the outer
x-faces, natural y-faces, THETA = 0.5, T_END = 1, tol 1e-9; h = 1/30 and
dt = 0.1 at lvl0, h AND dt halved together over four levels, errors at the
FINAL TIME):

    quantity                              lvl0      lvl3     orders
    L2 field error, both subdomains     1.58e-03  2.51e-05  1.99 2.00 2.00
    L2 interface temperature            2.24e-03  3.57e-05  1.98 1.99 2.00
    max interface temperature           6.03e-03  1.31e-04  1.82 1.84 1.86
    L2 interface flux, middle half      1.49e-03  2.27e-05  2.06 1.99 2.00
    L2 interface flux, WHOLE interface  1.48e-02  6.93e-04  1.45 1.48 1.49
    max interface flux, WHOLE interface 1.11e-01  1.42e-02  0.98 0.99 0.99

(The flux rows are the Dirichlet side's export, the flux the Neumann side
applies, against the exact theta-average over the last step; the middle half
is 0.1 <= y <= 0.3. The Dirichlet side consumes the partner's `values`, never
its `normal_fluxes`; the Neumann side's flux export is measured in the BALANCE
below.)

THE TWO INTERFACE END NODES ARE FIRST ORDER HERE (P1), and they set every
whole-interface norm. Measured with the exact interface data fed in, over the
same four levels: the end nodes 1.06, 1.02, 1.00 (y = 0) and 0.51, 0.79, 0.90
(y = 0.4), the middle half 1.88, 2.00, 2.00. An O(h) error on a few nodes at
each end of an otherwise O(h^2) trace puts the whole-interface L2 at ~1.5; the
whole interface is what is judged, against the formal order of a degree-1 flux.
  THE CAUSE IS THE MESH, NOT THE RULE: handed the EXACT functional
  int q phi_i ds, the rule is 2.00 at every node. First order is the formal
  order of a degree-1 flux; the second order inside is superconvergence of a
  mesh whose squares are all cut along one diagonal, which an end node, with
  fewer triangles round it, does not get. Q1 quadrilaterals keep it at the end
  nodes (1.99 to 2.00), and so do triangles cut "crossed"; triangles whose
  diagonals alternate lose it everywhere (about 1.0). Treat the end nodes as
  suspect, and measure rather than assume on your own mesh.
  (The corner guard before the march is a DIFFERENT thing; where the outer data
  state the two y-faces natural it never fires.)

THE FLUX BALANCE IS AT THE FIXED-POINT TOLERANCE, not at some discretisation
order, on matching and non-matching interface meshes alike. Both sides export
the density of their own residual functional, the Neumann side's functional IS
the flux it applied, and that flux is the L2 projection of the Dirichlet side's
density onto its own trace space, which keeps the integral; so the two exports
cancel to whatever the driver's own iteration has converged to. Measured on the
runs of the table above, worst relative imbalance |int q_D ds + int q_N ds| /
max(|int q_D ds|, |int q_N ds|) over the time levels: 6.7e-10, 2.2e-09,
4.1e-09, 6.3e-09 (lvl0 to lvl3); 7.7e-10 to 2.0e-09 on the non-matching runs
below; 2.1e-09 to 7.2e-09 with the outer data holding every outer edge on both
sides (the end nodes held). It does not converge with h and must not be read as if it did: it is the
driver's fixed-point residual, not a discretisation error.

CROSS-CODE. The same protocol against the deal.II transient participant
(participant_dealii_transient.py, FEniCSx on the Dirichlet side and deal.II on
the Neumann side) converged in 19 iterations at every level and measured 1.99,
2.00 in the final-time field L2 over three levels, 1.99, 2.00 on the interface
flux in the middle half.

NON-MATCHING INTERFACE MESHES go through `sample_trace` (apply_trace) and
converge: 37, 73, 145 interface points against 25, 49, 97, h and dt halved
together, 19 iterations at every level. The field and the interface temperature
keep their order (L2 2.00, 2.00 and 2.00, 1.99; 0.89x and 1.02x the matching
runs' errors), but the Dirichlet side's exported flux falls to FIRST order
(middle half 1.04, 1.01 in L2; 14x the matching run's error at the first level,
55x at the third): the temperature it holds is the partner's own P1 field,
whose error is a kink at each partner node, of amplitude O(h^2), and the
discrete Dirichlet-to-Neumann map differentiates it into an O(h) flux error.
Matching interface meshes avoid it.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import dolfinx                # the MODULE, so dolfinx.log.set_log_level(...) resolves:
                              # a run log that must carry this code's own output needs it,
                              # and `from dolfinx import fem` alone leaves `dolfinx` undefined
import ufl
from dolfinx import default_scalar_type, fem, mesh as dmesh
from dolfinx.fem import petsc as _fp
from mpi4py import MPI
from petsc4py import PETSc


# ── EDIT THIS BLOCK ─ YOUR SETTINGS, each one yours to choose. No value of the problem is here: its data (the
#    box, k, rhoc, the source, the outer data, the initial data, the time interval t0, t_end) come from config.json
#    alone, read by the served block THE PROBLEM'S DATA below, and a datum config.json does not state stops this
#    script before it solves, naming the key. As shipped this is the LEFT / Dirichlet side; the payload that
#    served this script gives the block for the RIGHT / Neumann side.
SIDE      = "dirichlet"   # SETTING: "dirichlet" (import T, export flux) | "neumann"
PARTNER   = "right"       # SETTING: the partner's `name` in your couple(...) call
NX, NY    = 46, 26        # SETTING: this subdomain's OWN mesh; need not match the partner (nx, ny per level)
N_STEPS   = 20            # SETTING: steps in the interval ─┐ BOTH participants must be given the
THETA     = 0.5           # SETTING: 0.5 = Crank-Nicolson  ─┘ same two (config.json's n_steps, time_scheme win)
                          # (2nd order) | 1.0 = backward Euler (L-stable, 1st order: caps the space-time
                          # order at 1 when you refine dt with h)
Q_GUESS   = 0.0           # SETTING: iteration-1 fallback interface flux. There is no T_GUESS: the interface
                          # temperature at t0 is KNOWN (config.json's initial data), so the Dirichlet side's
                          # iteration-1 trace is that value held constant.
# ─────────────────────────────────────────────────────────────────────────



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
        return _partner_block(json.loads(p.read_text()))
    except json.JSONDecodeError:
        return None


def sample_trace(imp, key, fallback, y, cells):
    """Map the partner's interface TRACE onto THIS participant's points.

    Returns (len(y), N_STEPS): one column per time step, carried COLUMN BY
    COLUMN by apply_trace (the partner's values evaluated as its own field, its
    fluxes L2-projected onto this side's trace space). The driver does no
    transfer — non-matching interface meshes are handled here — and for a trace
    that has to be done per time level: a transfer of the flattened
    (m, N_STEPS) array interleaves the time levels.

    `fallback` is a scalar or a (len(y),) array, held constant in time.
    `cells` this side's interface cells (positions in `y`), the partner's its
    exports.json "cells" and "degree".
    """
    fb = np.asarray(fallback, float).ravel()
    if fb.size != len(y):
        fb = np.full(len(y), float(fb.ravel()[0]))
    if not imp or not imp.get("coordinates"):
        return np.tile(fb[:, None], (1, N_STEPS))
    ys = np.array([c[1] for c in imp["coordinates"]], float)
    vs = np.asarray(imp.get(key) or [], float)
    if vs.ndim == 1:                       # a partner that exported one column
        vs = vs.reshape(-1, 1)
    if vs.shape[0] != ys.size:
        return np.tile(fb[:, None], (1, N_STEPS))
    if vs.shape[1] != N_STEPS:
        sys.exit(f"partner '{PARTNER}' exported a trace with {vs.shape[1]} time "
                 f"levels, this participant's window has N_STEPS={N_STEPS}. The "
                 f"exchange carries no time axis, so a trace of the WRONG "
                 f"LENGTH is the only symptom a mismatched window shows. Give "
                 f"both participants the same t0/t_end/N_STEPS/THETA, and "
                 f"the same n_steps in config.json when a level sets it.")
    from openpaso_interface import apply_trace     # served: imposed data evaluated, functional data projected
    return np.asarray(apply_trace(y, ys, vs, DEGREE, imp["degree"], key == "values", cells, imp["cells"]),
                      float).reshape(len(y), -1)


def _vtk_cells(V):
    """V's cells in VTK order (vtk_permutation of its basix element's reference points), as rows of
    V.tabulate_dof_coordinates()."""
    from openpaso_interface import vtk_permutation
    p = vtk_permutation(V.element.basix_element.points.tolist())
    return [[int(c[i]) for i in p] for c in np.asarray(V.dofmap.list)]


def _facet_cells(V, facets, rows):
    """The facets `facets` of V's mesh as VTK line cells [end0, end1(, mid)]: each one's dofs (the facet's
    closure dofs in V's basix element) in the order of their reference points along the facet, from one of its
    two vertex dofs to the other (vtk_permutation), each dof as rows[dof] (its position in this side's
    interface list)."""
    from openpaso_interface import vtk_permutation
    msh, be = V.mesh, V.element.basix_element
    td = msh.topology.dim
    msh.topology.create_connectivity(td - 1, td)
    msh.topology.create_connectivity(td, td - 1)
    f2c, c2f = msh.topology.connectivity(td - 1, td), msh.topology.connectivity(td, td - 1)
    X, ends = be.points, {i for e in be.entity_dofs[0] for i in e}      # the reference points; the vertex dofs
    out = []
    for f in facets:
        c = int(f2c.links(f)[0])
        lf = int(np.flatnonzero(c2f.links(c) == f)[0])            # the facet's number in its cell
        loc = be.entity_closure_dofs[td - 1][lf]
        a, b = (X[i] for i in loc if i in ends)                     # the facet's two vertices
        t = [[float(np.dot(X[i] - a, b - a) / np.dot(b - a, b - a))] for i in loc]
        dofs = V.dofmap.cell_dofs(c)
        out.append([rows[int(dofs[loc[j]])] for j in vtk_permutation(t)])
    return out


# ── THE PER-LEVEL RULE (served). A ./config.json {"level": k, "nx": .., "ny": ..,
#    "n_steps": ..} next to this script overrides the mesh knobs and the number of
#    time steps, and names the level. A study that refines dt with h sets n_steps
#    per level, on BOTH sides. The dumps at the foot of this file carry that level
#    in their NAME, so a mesh study leaves one file per level instead of the fine
#    mesh overwriting the coarse.
LEVEL = 1
_cfg = {}
for _src, _txt in (("config.json", Path("config.json").read_text() if Path("config.json").is_file() else ""),
                   ("OPENPASO_CONFIG_JSON", os.environ.get("OPENPASO_CONFIG_JSON", ""))):
    try:
        _cfg.update(**json.loads(_txt or "{}"))
        LEVEL = int(_cfg.get("level", LEVEL))
        NX = int(_cfg.get("nx", NX))
        NY = int(_cfg.get("ny", NY))
        N_STEPS = int(_cfg.get("n_steps", N_STEPS))
    except (ValueError, TypeError) as _e:
        raise SystemExit(f"{_src} could not be read ({_e}); nothing was solved")
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(_cfg):
    raise SystemExit(retired_stop(_cfg))
# ── THE PROBLEM'S DATA COME FROM config.json ALONE (served) ─ keep this block. openpaso_interface.problem_data is
#    the one reader: each datum under the problem file's key, in its form; a datum this contract needs that
#    config.json does not state stops it here, naming the key. It sets the names your solve uses: X0, X1, Y0, Y1 (the
#    box x0 .. y1), K (k, one number; a coupled side's interface file takes it), RHO_C (rhoc, the VOLUMETRIC heat
#    capacity rho*c), T_START, T_END (t0, 0 where config.json states none, and t_end), T_INITIAL (initial {"u": ..}),
#    F_SRC (source_expr, a function of x, y, t) and T_OUTER (outer, read by THE OUTER DATA below). T_INITIAL and F_SRC
#    take NumPy arrays x, y and return one array of their shape (dolfinx interpolates them). "regions" (boxes, k, rhoc,
#    the source per region) are read too: X0 .. Y1 the box around them, K, RHO_C, F_SRC each region's own at a point
#    (Regional, the first box holding it; coefficient_at): take them per cell, as a point on a shared face is the
#    first region's; the interface file takes each cell's k by its centroid.
#    A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
#    EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their
#    shape; on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that
#    code's functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region
#    by the point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(_cfg, transient=True, need=("box", "k", "rhoc", "t_end", "initial", "source_expr", "outer"),
                      regions=True)
except ValueError as _e:
    raise SystemExit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
K, RHO_C, T_START, T_END = _D["k"], _D["rhoc"], _D["t0"], _D["t_end"]
T_INITIAL, F_SRC, T_OUTER = _D["initial"], _D["source"], _cfg.get("outer")
if _D.get("k_note"):
    print(_D["k_note"])
print(_D["said"])
# THE TIME SCHEME config.json declares: backward_euler theta 1, crank_nicolson 1/2; a stated theta must agree
from openpaso_interface import declared_theta
THETA, _why_th = declared_theta(_cfg, THETA)
if THETA is None:
    raise SystemExit(f"TIME SCHEME: {_why_th}. Nothing was solved")
DT = (T_END - T_START) / N_STEPS                   # after the level rule: n_steps sets it
TIMES = T_START + DT * np.arange(N_STEPS + 1)      # t^0 ... t^N
# THE ELEMENT IS THE PROBLEM'S, declared in config.json ("element" or "degree", read as openPASO's checks read it:
# declared_degree): degree 1 or 2 (P1 or P2 on triangles, Q1 or Q2 on quadrilaterals), refused otherwise
from openpaso_interface import declared_degree
DEGREE, _why_deg = declared_degree(_cfg)
if DEGREE is None:
    raise SystemExit(f"ELEMENT: {_why_deg}; the element is the problem's, and this contract takes it from config.json. "
                     f"Nothing was solved")
if DEGREE not in (1, 2):
    raise SystemExit(f"ELEMENT: config.json declares degree {DEGREE}; this contract serves degrees 1 and 2. Nothing "
                     f"was solved")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(_cfg)

# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This contract couples on one whole edge x = X0 or X1 of its box.
#    NO DECLARATION IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json
#    and writes no exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE
#    in its place; it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check
#    runs as on a coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(_cfg)
except ValueError as _e:
    raise SystemExit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
IFACE_AXIS, IFACE_X = "x", None                        # the interface line (axis "x": x = IFACE_X): a coupled side's
if COUPLED:
    try:
        _ax, IFACE_X = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), _cfg.get("print_digits"), axes=(0,))
    except ValueError as _e:
        raise SystemExit(f"{_e}. Nothing was solved")
    IFACE_AXIS = "xy"[_ax]
OUTER_X = S = None                         # the interface's opposite face and normal (coupled only)
if COUPLED:
    OUTER_X = X0 if IFACE_X == X1 else X1
    S = 1.0 if IFACE_X > OUTER_X else -1.0     # outward normal at interface = S*e_x

# ── THE OUTER DATA (served) ─ keep this block. "outer" (T_OUTER): a number or an expression in x, y and t for
#    every outer edge (the box's less the interface), or per edge {"left": .., "bottom": null, ..}, null natural.
#    OUTER[edge]: its data, None natural; the march holds the edges OUTER holds, at the step's new time.
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, _cfg.get("print_digits"))
try:
    OUTER = outer_data(T_OUTER, OUTER_PIECES, names=("x", "y", "t"), key="outer",
                       interface=_ON_GAMMA)
except ValueError as _e:
    raise SystemExit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items())
      + " (from config.json)")
imp = read_imports() if COUPLED else None             # the n = 1 case reads no imports

# MAKE THIS CODE SPEAK, BEFORE THE SOLVE RUNS: it is silent by default, and a run log holding no line the solver
# emitted cannot establish which code ran on this side. It sits beside the level rule, not with the imports: the import
# block gets rewritten and loses such a line, the lines beside the level rule are kept (measured).
dolfinx.log.set_log_level(dolfinx.log.LogLevel.INFO)
from openpaso_interface import coord_tol   # two points are one at the coordinate identity of the print digits
_TOL_IF = coord_tol(_cfg.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])   # config.json declares

# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE (1: triangles, 2: quadrilaterals), K, RHO_C, DT, THETA, OUTER,
#   FACE_OF, _TOL_IF, COUPLED and IFACE_X.
# Leaves:
#   `V`  a FunctionSpace, the Lagrange space of DEGREE on the box's mesh.
#   `xy`  the coordinates of V's dofs, one row (x, y, z) per dof, in dof order.
#   `outer_dofs`  an integer array of the dofs of the edges OUTER holds.
#   `v`  the test function of V: the Neumann role's lines add the partner's flux with it.
#   `uh`  a Function on V for the field at each step's new time level.
#   `g_if`  a Function on V for the current step's interface datum (held on the Dirichlet role, the flux on the
#     Neumann role).
#   `L_vol`  the linear form of the step's whole load but the interface term, in v: the served lines start the load
#     from it, and the recovery subtracts it (WHICH TERMS ARE IN b_vol, below).
#   `bcs`  a list of dirichletbc holding outer_dofs at the outer data of each step's new time: the Dirichlet role's
#     lines append the interface's, and the served lines read which dofs it holds.
#   `ds_if`  a Measure over exactly the interface facets (over no facet with no interface).
# The lines after it stop when this side's nodes do not cover the declared interface from end to end, once, when the
# partner's trace holds another number of time levels than N_STEPS, or when a node is held or free otherwise than the
# data say.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                [NX, NY], dmesh.CellType.triangle)
V = fem.functionspace(domain, ("Lagrange", 1))
if DEGREE == 2:
    domain = dmesh.create_rectangle(MPI.COMM_WORLD, [[X0, Y0], [X1, Y1]],
                                    [NX, NY], dmesh.CellType.quadrilateral)
    V = fem.functionspace(domain, ("Lagrange", 2))
fdim = domain.topology.dim - 1
domain.topology.create_connectivity(fdim, domain.topology.dim)

xy = V.tabulate_dof_coordinates()

def _on_outer(x):
    return np.any([np.abs(x[FACE_OF[_p][0]] - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) <= _TOL_IF
                   for _p, _g in OUTER.items() if _g is not None] or [np.zeros(x.shape[1], bool)], axis=0)


outer_facets = dmesh.locate_entities_boundary(domain, fdim, _on_outer)
outer_dofs = fem.locate_dofs_topological(V, fdim, outer_facets)

# ── forms: theta-scheme, ONE matrix for the whole march ──
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
kc = fem.Constant(domain, default_scalar_type(K))
rc = fem.Constant(domain, default_scalar_type(RHO_C))
dtc = fem.Constant(domain, default_scalar_type(DT))
th = fem.Constant(domain, default_scalar_type(THETA))
omth = fem.Constant(domain, default_scalar_type(1.0 - THETA))

u_n = fem.Function(V)        # solution at t^n
uh = fem.Function(V)         # solution at t^(n+1)
f_old = fem.Function(V)      # F_SRC(., t^n)
f_new = fem.Function(V)      # F_SRC(., t^(n+1))
g_out = fem.Function(V)      # outer Dirichlet datum at t^(n+1)
g_if = fem.Function(V)       # interface datum for the CURRENT step

a = (rc / dtc) * u * v * ufl.dx + th * kc * ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
# THE WHOLE THETA-SCHEME LOAD BUT THE INTERFACE TERM (old-step mass and stiffness and the source): the recovery takes
# the residual of the time-discrete equation (see WHICH TERMS ARE IN b_vol below).
L_vol = ((rc / dtc) * u_n * v * ufl.dx
         - omth * kc * ufl.dot(ufl.grad(u_n), ufl.grad(v)) * ufl.dx
         + th * f_new * v * ufl.dx + omth * f_old * v * ufl.dx)
L = L_vol

bcs = [fem.dirichletbc(g_out, outer_dofs)]

# One interface measure: the Neumann branch APPLIES the partner's flux on it, the Dirichlet branch RECOVERS its own.
facets_if = (dmesh.locate_entities_boundary(domain, fdim, lambda x: np.abs(x[0] - IFACE_X) <= _TOL_IF)
             if COUPLED else np.zeros(0, np.int32))            # n = 1: no interface, a measure over no facet
tags_if = dmesh.meshtags(domain, fdim, np.sort(facets_if),
                         np.full(len(facets_if), 7, dtype=np.int32))
ds_if = ufl.Measure("ds", domain=domain, subdomain_data=tags_if)(7)
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# ── THE INTERFACE NODES, SERVED (openpaso_interface.interface_nodes) ─ keep this
#    block. Which dofs lie on the interface is the coupling's bookkeeping, not the solve's: every served line below
#    applies the trace, reads the flux and writes the values THROUGH iface_dofs, so they are read here from the
#    space's own dofs, never built in a hole: every dof on the declared line, sorted along it, y_if their coordinate
#    along it; a mesh that does not cover the line from end to end, once, stops there. An interface end node on a face
#    the outer data hold stays outer-Dirichlet on BOTH sides, not interface-imposed (still exported): iface_bc_dofs,
#    the dofs the Dirichlet side holds at the partner's trace, are iface_dofs without the outer data's.
_xy_all = uh.function_space.tabulate_dof_coordinates()
_line = np.where(np.abs(_xy_all[:, 0] - IFACE_X) <= _TOL_IF)[0] if COUPLED else np.zeros(0, int)
if COUPLED:                                          # the n = 1 case has no interface
    from openpaso_interface import interface_nodes
    _rows, _at = interface_nodes(_xy_all, _TOL_IF, 0, IFACE_X, (Y0, Y1))
    iface_dofs, y_if = np.asarray(_rows, dtype=np.intp), np.asarray(_at, float)
    iface_bc_dofs = iface_dofs[~np.isin(iface_dofs, outer_dofs)].astype(np.int32)

    # ── THE INTERFACE CELLS (served) ─ keep this block. Each facet ds_if measures, its dofs as
    #    positions in iface_dofs in VTK line order [end0, end1(, mid)]: the cells this side's trace lives
    #    on. The partner's trace is carried onto them, the density below is taken on them, and
    #    exports.json declares them.
    _tg, _id = ds_if.subdomain_data(), np.atleast_1d(ds_if.subdomain_id())
    _pos = {int(_d): _i for _i, _d in enumerate(iface_dofs)}
    iface_cells = _facet_cells(V, _tg.indices[np.isin(_tg.values, _id)], _pos)

    if SIDE == "dirichlet":
        # The trace this side IMPOSES: partner temperature at t^1 ... t^N.
        imp_trace = sample_trace(imp, "values",
                                 T_INITIAL(xy[iface_dofs, 0], xy[iface_dofs, 1]),
                                 y_if, iface_cells)
        bcs.append(fem.dirichletbc(g_if, iface_bc_dofs))
    else:
        # The trace this side APPLIES: partner's THETA-AVERAGED flux per step,
        # UNCHANGED (see THE FLUX in the module docstring).
        imp_trace = sample_trace(imp, "normal_fluxes", Q_GUESS, y_if, iface_cells)
        L = L_vol + g_if * v * ds_if

# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, before the march, from bcs: a dof a
#   dirichletbc of bcs holds is held. Which dofs are held does not change with t; their values are each step's and are
#   not compared here: the audit's boundary check judges the field on the held pieces after the level.
from openpaso_interface import held_boundary_reason
_hd = np.zeros((V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts) * V.dofmap.index_map_bs, bool)
for _bc in bcs:
    _hd[np.asarray(_bc.dof_indices()[0], int)] = True
_why = held_boundary_reason(V.tabulate_dof_coordinates(), _hd, OUTER, ((X0, X1), (Y0, Y1)), _TOL_IF, _GAMMA,
                            SIDE == "dirichlet", cfg=_cfg)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a dirichletbc of bcs holds: bcs must hold exactly "
                     f"the dofs of the edges the outer data hold"
                     + (", and the interface's" if COUPLED and SIDE == "dirichlet" else
                        ", and not the interface's" if COUPLED else "") + ". Nothing was solved.")

# Uses: hole 1's forms and L, bcs, T_INITIAL, F_SRC and TIMES.
# Leaves:
#   `af`  the compiled bilinear form of the step, as fem.form compiles it: the served lines assemble its matrix with no
#     condition for the recovery.
# The lines after it stop when the partner's trace holds another number of time levels than N_STEPS.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
af, Lf, Lvolf = fem.form(a), fem.form(L), fem.form(L_vol)

# THE THETA-SCHEME MATRIX DOES NOT DEPEND ON t: assembled and factorized ONCE.
A = _fp.assemble_matrix(af, bcs=bcs)
A.assemble()
ksp = PETSc.KSP().create(domain.comm)
ksp.setOperators(A)
ksp.setType("preonly")
ksp.getPC().setType("lu")

u_n.interpolate(lambda X: T_INITIAL(X[0], X[1]))
f_old.interpolate(lambda X: F_SRC(X[0], X[1], TIMES[0]))
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

# THE SAME OPERATOR ASSEMBLED WITH NO BOUNDARY CONDITION, kept for the reaction
# recovery in the march, on both sides (one formula: THE CONSISTENT FLUX below).
A_free = _fp.assemble_matrix(af)          # no bcs= on purpose
A_free.assemble()
# An interface node that ALSO lies on the outer Dirichlet boundary carries the
# OUTER reaction as well, so its row is not this interface's functional: it is
# dropped, its value the degree-k polynomial through the next k + 1 nodes
# (openpaso_density). Both sides; with the y-faces stated natural no interface node is outer.
# outer_dofs AS DOF NUMBERS: np.isin reads a Python set as ONE object and matches
# nothing (measured: the corner values went out unreplaced).
from openpaso_density import trace_density
if COUPLED:
    suspect = np.isin(iface_dofs, sorted(outer_dofs) if isinstance(outer_dofs, (set, frozenset)) else outer_dofs)

# ── THE STEP'S CHECKS, SET UP ONCE (served) ─ keep this block. Both read the
#    mesh's own dofs, never the lists the solve writes through.
_msh = uh.function_space.mesh
_msh.topology.create_connectivity(_msh.topology.dim - 1, _msh.topology.dim)
_bdry = fem.locate_dofs_topological(uh.function_space, _msh.topology.dim - 1,
                                    dmesh.exterior_facet_indices(_msh.topology))
_inside = np.setdiff1d(np.arange(len(_xy_all)), _bdry)      # the dofs off every boundary
# THE STEP'S RESIDUAL, openPASO's one definition: the normwise backward error of the rows off every boundary,
# eta = ||b_vol - A_free u||_2 / (||A_free||_2 ||u||_2 + ||b_vol||_2) (Rigal & Gaches 1967; Higham 2002, Thm 7.1),
# judged against a positive solver tolerance config.json declares (solver_tol, the relative residual the step's
# iterative solve stops at) where config.json "solver_test" names the test it bounds, "relative_residual_2norm"
# (||b - A u||_2 <= solver_tol ||b||_2, unpreconditioned, on the system of the dofs no condition holds, with the
# held values moved to its right-hand side, from a zero guess there); any other test, a direct solve
# (solver_tol 0) and none declared: the largest over the steps is reported, not judged. ||A_free||_2 of
# those rows is computed once (A_free does not change between steps); ||A||_F bounds it where svds cannot.
import scipy.sparse as _sps
_ip, _ix, _av = A_free.getValuesCSR()
_A_in = _sps.csr_matrix((np.asarray(_av, float), np.asarray(_ix, int), np.asarray(_ip, int)),
                        shape=A_free.getSize())[_inside]
try:
    from scipy.sparse.linalg import svds as _svds
    _A2_in = (float(np.linalg.norm(_A_in.toarray(), 2)) if min(_A_in.shape) <= 400 else
              float(_svds(_A_in.astype(float), k=1, return_singular_vectors=False)[0]))
except Exception:                                    # noqa: BLE001 -- the Frobenius norm bounds it from above
    _A2_in = float(np.sqrt((_A_in.multiply(_A_in)).sum()))
try:
    _step_bound = float(_cfg.get("solver_tol"))
    _step_test = str(_cfg.get("solver_test") or "").strip().lower() == "relative_residual_2norm"
    _step_says = ("a direct solve declared (solver_tol 0): reported, not judged" if not _step_bound > 0 else
                  f"the solver_tol config.json declares ({_step_bound:g}, test relative_residual_2norm: on the "
                  f"system of the dofs no condition holds, with the held values moved to its right-hand side, "
                  f"from a zero guess there)" if _step_test
                  else f"solver_tol {_step_bound:g} declared without the test it bounds (config.json \"solver_test\": "
                       f"\"relative_residual_2norm\"): reported, not judged")
    _step_bound = _step_bound if _step_bound > 0 and _step_test else None
except (TypeError, ValueError):
    _step_bound, _step_says = None, "no solver_tol declared: reported, not judged"
_step_eta = []
_held = _line[(np.abs(_xy_all[_line, 1] - Y0) > _TOL_IF) & (np.abs(_xy_all[_line, 1] - Y1) > _TOL_IF)]
_held_want = (sample_trace(imp, "values", T_INITIAL(_xy_all[_held, 0], _xy_all[_held, 1]),
                           _xy_all[_held, 1], None)                 # imposed data: evaluated pointwise
              if COUPLED and SIDE == "dirichlet" else None)

_n_if = len(iface_dofs) if COUPLED else 0       # the n = 1 case: no interface rows
T_out = np.zeros((_n_if, N_STEPS))
Q_out = np.zeros((_n_if, N_STEPS))
R_if = np.zeros((_n_if, N_STEPS))     # each step's r = A_free u - b_vol on the interface rows
Z_if = np.zeros((_n_if, N_STEPS))     # and its floating-point zero, REL_FLOOR (|A_free||u| + |b_vol|)
_A_abs = abs(_sps.csr_matrix((np.asarray(_av, float), np.asarray(_ix, int), np.asarray(_ip, int)),
                             shape=A_free.getSize()))
# ── THE TIME STEPS ARE HANDED IN (served) ─ keep this block. A transient weak form is judged at the time levels:
#    field_level<k>_step<n>.csv, n = 0..N, with the rows, columns and cells of field_level<k>.csv (the dump below).
#    Step 0 is the initial data at the nodes (u^0 of the march), step n + 1 is uh after step n.
_STEPS = [np.broadcast_to(np.asarray(T_INITIAL(_xy_all[:, 0], _xy_all[:, 1]), float), (len(_xy_all),)).copy()]

# ── the march. ONE run = the WHOLE window (waveform) ──
for n in range(N_STEPS):
    # Uses: n, imp_trace (its column n the partner's datum for the step t^n to t^(n+1)), TIMES, OUTER, outer_dofs,
    #   iface_dofs and hole 2's compiled forms and solver. It is the body of this loop, at this indentation.
    # Leaves:
    #   `uh`  the field at t^(n+1), solved with the step's datum applied as SIDE says, the old step's state moved on to
    #     it for the next step.
    #   `b_vol`  the step's load without the interface term, a PETSc vector assembled with no lifting and no set_bc, so
    #     the held rows keep their reaction: the recovery reads it.
    # The lines after it stop when a value of the solved field is not finite, when at a step the backward error off the
    # boundary is above the solver_tol config.json declares with its test, when at a step on the Dirichlet role the
    # solution misses the partner's values at an interface node between its ends by more than the floating-point zero,
    # when an exported value or flux is not finite, when on the Neumann role the recovered interface load is zero in
    # floating point at every interface node no outer value holds and every step, while the import's own load there is
    # not, when on the Dirichlet role the exported flux is the partner's array negated, bit for bit, or when the
    # export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
    t_new = TIMES[n + 1]
    f_new.interpolate(lambda X: F_SRC(X[0], X[1], t_new))
    for _p, _g in OUTER.items():           # each held edge at its data at the new time
        if _g is not None:
            _d = outer_dofs[np.abs(xy[outer_dofs, FACE_OF[_p][0]]
                                   - ((X0, X1), (Y0, Y1))[FACE_OF[_p][0]][FACE_OF[_p][1]]) <= _TOL_IF]
            g_out.x.array[_d] = _g(xy[_d, 0], xy[_d, 1], t_new)
    # The imported trace enters HERE: column n is the partner's datum for the step t^n -> t^(n+1).
    if COUPLED:
        g_if.x.array[iface_dofs] = imp_trace[:, n]

    b = _fp.assemble_vector(Lf)
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    # THE SAME LOAD WITHOUT THE INTERFACE TERM, for the recovery: no lifting and no set_bc (the constrained rows
    # keep their reaction); one code path on both sides.
    b_vol = _fp.assemble_vector(Lvolf)
    b_vol.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    _fp.apply_lifting(b, [af], [bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    _fp.set_bc(b, bcs)
    ksp.solve(b, uh.x.petsc_vec)
    uh.x.scatter_forward()
    u_n.x.array[:] = uh.x.array
    f_old.x.array[:] = f_new.x.array
    b.destroy()
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end
    from openpaso_interface import refuse_non_finite
    refuse_non_finite(uh.x.array)   # served: a solved field that is not finite stops every side here, with one code too

    # Outward normal flux density q = -(K grad T).n on the interface, THETA-
    # averaged over this step.
    #
    # NOT AN L2 PROJECTION OF THE GRADIENT: a P1 gradient is O(h) on the boundary. Measured on this file against a copy
    # exporting the projected gradient (h and dt refined together): the interface flux, the interface temperature and
    # the final field fell from order 2.00 to 1.00, 1.00 and 1.02, with the coupling converging the same.
    #
    # THE CONSISTENT (REACTION) FLUX. From
    #     a(u,v) - (f,v) = int_dOmega (K grad u . n) v ds = -int_Gamma qn v ds
    # applied to the theta-scheme's own discrete equation, for every basis
    # function phi_i on the interface
    #     int_Gamma [THETA q^(n+1) + (1-THETA) q^n] phi_i ds = -r_i,
    #     r = (M/dt + THETA A) u^(n+1) - (M/dt - (1-THETA) A) u^n
    #         - THETA F^(n+1) - (1-THETA) F^n
    # with r the UNCONSTRAINED residual: assembled with no boundary condition
    # applied and with the constrained rows NOT zeroed, because on the Dirichlet
    # side those rows ARE the reaction and zeroing them destroys the very
    # quantity being recovered. The export is the density of that functional:
    # M_Gamma q = -r, M_Gamma the mass matrix of this side's interface cells
    # (openpaso_density.trace_density), a function of its own trace space that
    # the partner L2-projects onto its own.
    #
    # WHICH TERMS ARE IN b_vol, AND WHY EVERY ONE OF THEM IS THERE. Written out,
    #     A_free  = M/dt + THETA*A
    #     b_vol   = (M/dt) u^n - (1-THETA)*A u^n
    #               + THETA F^(n+1) + (1-THETA) F^n
    # so r = A_free u^(n+1) - b_vol is EXACTLY the r above. b_vol is the
    # complete theta-scheme right-hand side with ONE term removed: the interface
    # term. The old-step mass and stiffness contributions stay IN, because they
    # are part of the equation whose residual this is; drop (M/dt) u^n and the
    # reaction picks up a spurious (M/dt)(u^(n+1) - u^n), which is O(1/dt) and
    # grows as the step is refined — a recovery that looks worse the finer you
    # go.
    #
    # ONE FORMULA, BOTH SIDES. The Neumann interface dofs are free, so the
    # discrete equations hold on them and r comes out ~0 only when the residual
    # is taken against a load that ALREADY CONTAINS the interface term. Against
    # b_vol
    # those same rows carry exactly the interface functional the partner
    # applied,
    #     (A_free u^(n+1) - b_vol)_i = int_Gamma g phi_i ds,
    # and g is the partner's THETA-AVERAGE for this step, applied unchanged — so
    # the recovery returns the theta-average on this side too, with no explicit
    # blend and no flux at t^0 to carry along. On the Dirichlet side there is no
    # interface term at all, so b == b_vol and the two cases are one expression.
    #
    # MEASURED ON THIS FILE: a flux constant in time handed to the Neumann side comes back at every node and level to
    # round-off, an assembly identity and no convergence result; b_vol without its old-step terms stops the run at
    # its second step. The recovery's ORDER: THE TWO INTERFACE END NODES in the module docstring.
    r = A_free.createVecLeft()
    A_free.mult(uh.x.petsc_vec, r)
    r.axpy(-1.0, b_vol)
    if COUPLED:                                      # the n = 1 case recovers no interface flux
        q = np.asarray(trace_density(y_if, iface_cells, -r.array[iface_dofs], suspect))   # M q = -r, its cells
        from openpaso_interface import REL_FLOOR
        R_if[:, n] = np.asarray(r.array, float)[iface_dofs]
        Z_if[:, n] = REL_FLOOR * (_A_abs @ np.abs(np.asarray(uh.x.array, float)[:_A_abs.shape[1]])
                                  + np.abs(np.asarray(b_vol.array, float)[:_A_abs.shape[0]]))[iface_dofs]

    # ── THE STEP ANSWERS FOR ITS OWN SYSTEM (served) ─ keep this block. Off every
    #    boundary a solved step leaves r = A_free u^(n+1) - b_vol at round-off, on
    #    either side: the interface term and the boundary conditions act on
    #    boundary rows only.
    _den = _A2_in * float(np.linalg.norm(uh.x.array)) + float(np.linalg.norm(np.asarray(b_vol.array)[_inside]))
    _eta = float(np.linalg.norm(np.asarray(r.array)[_inside])) / _den if _inside.size and _den > 0 else None
    if _eta is not None:
        _step_eta.append(_eta)
    if n == N_STEPS - 1 and _step_eta:
        print(f"SOLVE RESIDUAL: the largest normwise backward error over the {len(_step_eta)} steps is "
              f"{max(_step_eta):.2e}" + ("" if _step_bound is not None else f" ({_step_says})"))
    if _eta is not None and _step_bound is not None and _eta > _step_bound:
        sys.exit(f"SOLVE SELF-CHECK: step {n + 1} of {N_STEPS}: off the boundary, the normwise "
                 f"backward error of A_free u = b_vol is {_eta:.2e}, above {_step_says} ({_inside.size} "
                 f"dofs); "
                 f"a solved step leaves round-off there, so the step's uh does not solve the "
                 f"system that A_free and b_vol describe. Three ways measured to get here: b "
                 f"assembled without _fp.apply_lifting before _fp.set_bc; a preconditioner "
                 f"applied once in place of a solve (ksp 'preonly' with pc 'jacobi'); and a "
                 f"Krylov solve left at PETSc's default rtol of 1e-5 (ksp.setTolerances("
                 f"rtol=1e-10), or 'preonly' with 'lu', solves it). Nothing was exported.")
    # ── THE PARTNER'S TRACE IS HELD (served, Dirichlet side) ─ keep this block.
    #    A Dirichlet side whose solve frees the interface returns its own answer
    #    there, and the coupling converges to two fields that disagree. The two
    #    end nodes are left out: the outer boundary may hold them.
    if COUPLED and SIDE == "dirichlet" and _held.size:
        _gap = float(np.abs(uh.x.array[_held] - _held_want[:, n]).max())
        from openpaso_interface import REL_FLOOR
        # HELD means equal to the applied values to the floating-point zero, REL_FLOOR of the values: held values are
        # imposed values, and a solve that imposes them keeps them exactly (a direct solve of the lifted system, a
        # condensed solve, an iterative solve whose initial guess holds them on a system that keeps them: gap 0.0,
        # measured). An iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to
        # its tolerance (measured, dolfinx CG and GMRES at rtol 1e-6 to 1e-10: 2e-13 to 5e-9 of the values), and no
        # declared solver test bounds a held value: the test is of the system of the dofs no condition holds.
        _hold = REL_FLOOR
        if _gap > _hold * float(np.abs(_held_want[:, n]).max()):
            sys.exit(f"EXPORT SELF-CHECK: step {n + 1} of {N_STEPS}: the partner's temperature "
                     f"is not in the solution at the interface nodes (largest gap {_gap:.3e}, above "
                     f"{_hold:g} of the values, the floating-point zero: held values are imposed "
                     f"values): "
                     f"on the Dirichlet side the interface must be held -- a dirichletbc on the "
                     f"interface dofs, with this step's column of the partner's trace, in the "
                     f"bcs the step's matrix, lifting and set_bc use. A solve that frees them "
                     f"returns this side's own answer and couples to nothing." +
                         " Impose the held values exactly: condense the held unknowns, or zero their columns with the lifting "
                         "and solve directly, or set them into the initial guess of an iterative solve that keeps them; an "
                         "iterative solve from a zero guess on a system that keeps the held dofs as rows holds them only to its "
                         "tolerance.")
    r.destroy()
    b_vol.destroy()
    _STEPS.append(np.asarray(uh.x.array, float).copy())     # the field at t^(n+1) (THE TIME STEPS above)

    if COUPLED:
        T_out[:, n] = uh.x.array[iface_dofs]
        Q_out[:, n] = q

# FIELD DUMP, BEFORE exports.json (see the docstring). `weights` are the nodal
# volume weights int phi_i dx: sum(weights * field) is the integral of a nodal
# field. They are no norm: a field's L2 norm is sqrt(u^T M u) with the
# consistent mass matrix M of the cells in cells_level<k>.json.
wvol = _fp.assemble_vector(fem.form(v * ufl.dx))
wvol.ghostUpdate()
np.savez("field_final.npz", coordinates=xy[:, :2], temperature=uh.x.array.copy(),
         weights=wvol.array.copy(), times=TIMES, iface_dofs=iface_dofs if COUPLED else np.zeros(0, int),
         side=SIDE if COUPLED else "", theta=THETA)

if COUPLED:
    print(f"[fenics-transient {SIDE}] iface n={len(iface_dofs)} steps={N_STEPS} "
          f"dt={DT:.6g} theta={THETA} "
          f"T(t_end)=[{T_out[:, -1].min():.6g},{T_out[:, -1].max():.6g}] "
          f"q(last step)=[{Q_out[:, -1].min():.6g},{Q_out[:, -1].max():.6g}]")

# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its OWN.
# The audit reads that exact shape, and they read it PER
# LEVEL: it is how anyone checking the result tells a refined mesh from the same mesh run
# three times. The LEADING NEWLINE is deliberate -- a program that writes
# without a trailing newline glues its text onto the front of the next
# line, and an X11 warning has done exactly that here, turning a correct
# line into 'Invalid MIT-MAGIC-COOKIE-1 keyNDOF = 113'.
# A number inside a prose sentence does not count either, and a
# wrong number is worse than none: an NDOF that is the same at every level
# cannot tell a refined mesh from an unrefined one.
try:
    print(f"\nNDOF = {int(len(uh.x.array))}")
except Exception as _ndof_exc:
    print(f"[fenics-transient] could not report NDOF: {_ndof_exc!r}. Your task's"
          f" execution log needs `NDOF = <integer>` on a line of its own,"
          f" so print your own degree-of-freedom count here.")

# PER-LEVEL PERSISTENCE: the END-OF-WINDOW field, and the interface trace and
# flux at the last step, named by LEVEL. field_final.npz and exports.json are
# both overwritten by the next level; these files are not, which is what a mesh
# study needs. Interpolate THESE onto the probe points your task names.
# A DUMP DEFECT MUST NOT COST YOU THE SOLVE. exports.json is the driver's
# proof that this participant succeeded, and it is written after these files,
# so an exception here would throw away a coupling iteration that worked.
try:
    from openpaso_interface import number_format       # the digits config.json declares (17 where none)
    _num = number_format(_cfg.get("print_digits"))
    with open(f"field_level{LEVEL}.csv", "w") as _f:
        _f.write("x,y,u\n")
        for (_px, _py), _u in zip(xy[:, :2], uh.x.array):
            _f.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\n")
    # THE TIME STEPS (above), printed alike; this level's earlier step files go first (none of another run is read)
    for _old in Path(".").glob(f"field_level{LEVEL}_step*.csv"):
        _old.unlink()
    for _n, _un in enumerate(_STEPS):
        with open(f"field_level{LEVEL}_step{_n}.csv", "w") as _f:
            _f.write("x,y,u\n")
            for (_px, _py), _u in zip(xy[:, :2], _un):
                _f.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\n")
    # THE LEVEL'S CELLS (the contract): each cell of V, its nodes as rows of the field file in VTK order.
    from openpaso_interface import OwnElements, write_cells, write_side_interface
    _cells = _vtk_cells(V)
    write_cells(f"cells_level{LEVEL}.json", _cells, DEGREE)
    # THE INTERFACE FILE (the contract): this side's own trace and its own outward conormal flux at the
    # interface points (config.json "interface_points", else every node of its interface cells), each from an
    # element of its own mesh containing the point, with its own outward normal -- not the flux it exports or
    # receives. openpaso_interface is on the import path couple and couple_levels give a participant.
    if COUPLED:                                      # the n = 1 case has no interface file
        write_side_interface(f"interface_level{LEVEL}.csv", OwnElements(xy[:, :2].tolist(), _cells, DEGREE),
                             [float(_u) for _u in uh.x.array], [((IFACE_X, Y0), (IFACE_X, Y1))], _cfg, k=K)
except Exception as _dump_exc:
    # AND KEEP BOTH FILES OR NEITHER. A dump that failed part-way can leave a
    # truncated file, a whole field file with no interface file, or a file an
    # earlier run wrote, and any of them could be read as this level's result.
    # So both of this level's files, its cells file and its step files go, whatever they hold.
    for _partial in [f"field_level{LEVEL}.csv", f"interface_level{LEVEL}.csv", f"cells_level{LEVEL}.json"] + [
            _q.name for _q in Path(".").glob(f"field_level{LEVEL}_step*.csv")]:
        try:
            Path(_partial).unlink(missing_ok=True)
        except OSError:
            pass
    print(f"[fenics_transient per-level dump] level {LEVEL} dump failed: "
          f"{_dump_exc!r}. exports.json is still written, so the coupling\n"
          f"continues, but this level has no field file to hand in. Fix the\n"
          f"names the dump reads and run this level again.")

# exports.json LAST: the driver takes its existence as proof of success.
# ── EXPORT SELF-CHECK ─ keep this block. Hole 3's sentence names its stops, a Neumann side whose recovered load is
#    zero in floating point where one was imported among them.
if not COUPLED:
    print(NO_INTERFACE)                              # the n = 1 case: nothing is exported
else:
    _chk_vals = np.asarray(T_out, float).ravel()
    _chk_flux = np.asarray(Q_out, float).ravel()
    if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
        raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or "
                         "fluxs; the solve did not produce a usable field, so "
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
    def _cell_load(pos, cells, q):
        """int g_h phi_i ds at every interface node: g_h the function of the nodal values q on this side's own interface
        cells (index lists into pos, their degree k from their node count), phi_i the Lagrange basis on each cell's node
        positions pos (along the interface), by the cell's (k + 1)-point Gauss rule (exact: the integrand has degree 2k)."""
        pos, q = np.asarray(pos, float), np.asarray(q, float)
        f = np.zeros_like(q)
        for c in cells:
            c = np.asarray(c, int)
            t, k = pos[c], len(c) - 1
            xg, wg = np.polynomial.legendre.leggauss(k + 1)
            lo_, hi_ = float(t.min()), float(t.max())
            xq = 0.5 * (lo_ + hi_) + 0.5 * (hi_ - lo_) * xg
            phi = np.array([np.prod([(xq - t[m]) / (t[j] - t[m]) for m in range(k + 1) if m != j], axis=0)
                            for j in range(k + 1)])
            gq = phi.T @ q[c]
            f[c] += phi @ (gq * (0.5 * (hi_ - lo_) * wg).reshape(-1, *([1] * (gq.ndim - 1))))
        return f


    if SIDE == "neumann" and _chk_qin.size:
        from openpaso_interface import REL_FLOOR
        _chk_on = np.where(~np.asarray(suspect, bool))[0]       # the interface nodes no outer value holds
        _chk_zr = Z_if[_chk_on]                                 # every step: its own residual's zero
        _chk_ri = np.abs(R_if[_chk_on])
        _chk_fi = np.abs(_cell_load(y_if, iface_cells, imp_trace)[_chk_on])   # every step's imported load
        if _chk_on.size and (_chk_ri <= _chk_zr).all() and (_chk_fi > _chk_zr).any():
            _chk_x, _chk_y = float(_chk_ri.max()), float(_chk_fi.max())   # magnitudes
            raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface flux is zero in floating point: r = A u - b_vol is "
                             f"within its floating-point zero, REL_FLOOR (|A||u| + |b_vol|), at the "
                             f"{_chk_on.size} interface nodes no outer value holds (|r_i| at most {_chk_x:.1e}), while the "
                             f"imported flux makes a load int g phi_i ds there of up to {_chk_y:.1e}, above that zero: at "
                             f"those nodes A u equals the volume load b_vol. Do not couple on")
    # (Dirichlet role only: a Neumann side's consistent recovery of a CONSTANT
    #  applied load can legitimately reproduce it to the last bit.)
    if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size \
            and np.array_equal(_chk_flux, -_chk_qin):
        raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's "
                         "array negated, bit for bit: a copy, not a recovery from "
                         "this side's own assembled system")

if COUPLED:                                          # exports.json LAST; the n = 1 case writes none
    from openpaso_interface import refuse_empty_interface
    Path("exports.json").write_text(json.dumps(refuse_empty_interface({
        "field_name": "temperature",
        "n_points": int(len(iface_dofs)),
        "coordinates": [[float(IFACE_X), float(y)] for y in y_if],
        "cells": iface_cells,            # the interface cells: node index lists into `coordinates`, VTK order
        "degree": int(DEGREE),           # the trace's Lagrange degree along the interface (the partner's projection)
        "cell_dim": 1,                   # line cells of a 2-D side
        "values": [[float(t) for t in row] for row in T_out],
        "normal_fluxes": [[float(q) for q in row] for row in Q_out],
    }), indent=2))
