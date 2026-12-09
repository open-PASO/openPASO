"""Kratos FSIApplication: partitioned coupling with a convergence accelerator.

FSIApplication's substance is its CONVERGENCE ACCELERATORS -- Aitken, MVQN,
IBQN-MVQN, constant relaxation -- for the fixed-point iteration of a
partitioned coupling. This template uses one for exactly that, driving a
Dirichlet-Neumann exchange between two real Kratos ConvectionDiffusion
solves.

THE SERVED SCRIPT LEAVES EACH SIDE'S SETUP AND SOLVE TO THE AGENT (2026-09-25):
openPASO serves no working solve, and a complete Dirichlet-Neumann pair of
Kratos solves is exactly what a coupled problem asks its Kratos side to write.
Served: the accelerator, the exchange, the flux recovery and the checks.
tests/test_the_kratos_partitioned_contract_leaves_the_solve_out.py fills the
gap with a validation fill (never served) and runs it.

VERIFIED BY EXECUTION (with that fill) on Kratos 10.3.0 against two things
independent of the run. The converged interface temperature must equal the value derived from
the two conductivities, the two lengths and the two boundary temperatures --
it does, to six figures, at conductivity ratios of 1, 10 and 100. And the
accelerator must not move that fixed point, only reach it sooner -- at a
ratio of 10 Aitken takes 3 iterations where constant relaxation takes 25,
and both land on the same value.

THE FOUR DEFECTS IT TOOK TO GET THERE are the knowledge below. Three of them
produce a confident wrong answer rather than an error, and the fourth
produces no error message at all.
"""
from string import Template

from ..._placeholders import setting, value as _v


_PARTITIONED = Template(r"""
'''$title

Partitioned Dirichlet-Neumann coupling of two Kratos ConvectionDiffusion
solves, with the fixed-point iteration driven by a KratosFSIApplication
convergence accelerator.

THIS IS A CONTRACT, NOT A PROGRAM: the accelerator loop, the exchange order,
the flux recovery and the checks are served; each side's model part,
material, boundary conditions and solve are yours, in the marked region.

It checks itself against two things independent of the run: the converged
interface temperature must equal the value derived from the two
conductivities, the two lengths and the two boundary temperatures, and the
accelerated iteration must not change that fixed point.
'''
import numpy as np, math
import KratosMultiphysics as KM
import KratosMultiphysics.ConvectionDiffusionApplication as CDA
import KratosMultiphysics.FSIApplication as FSI
import KratosMultiphysics.LinearSolversApplication  # noqa
from KratosMultiphysics import python_linear_solver_factory as plsf

import os
MUTATE = os.environ.get("SURVEY_MUTATE", "") == "1"   # planted failure, constant-relaxation branch only
NX, NY = $nx, $ny
L1, L2, H = $l1, $l2, $height
K1, K2 = $k1, $k2
COUPLING_TOL = $coupling_tol   # a setting: the coupling stops when the interface temperature changes by less
                               # than this (max over the interface nodes); the verdict's bound is derived from it
T_LEFT, T_RIGHT = $t_left, $t_right

# ── SIDE SETUP AND SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin
# Yours to write: the two sides as real Kratos ConvectionDiffusion solves. The loop below needs:
#   left, right       ModelParts on x in [0, L1] and [L1, L1 + L2], conductivity K1 and K2,
#                     NX x NY cells of height H, with TEMPERATURE and REACTION_FLUX as dof pair;
#   sl, sr            one object per side whose .Solve() solves it (the loop calls them);
#   iface_l, iface_r  the interface nodes (x == L1) of each side in the SAME order (by y), so
#                     index i is the same point on both sides;
#   and the boundary conditions: TEMPERATURE fixed to T_LEFT at x = 0 and to T_RIGHT at
#   x = L1 + L2, and fixed on the left side's interface nodes (the Dirichlet side: the loop
#   sets their values each iteration).
# Measured facts the fill has to get right -- the first gives no message at all, the other two
# a clean convergence to a wrong answer:
#   * LaplacianElement2D3N reads CONVECTION_DIFFUSION_SETTINGS (unknown, diffusion, volume and
#     surface source, density, specific heat); without it the process segfaults, exit 139.
#   * the strategy must compute reactions (CalculateReactionsFlag): otherwise REACTION_FLUX
#     stays zero, nothing crosses the interface and the coupling "converges" in one iteration.
#   * FACE_HEAT_FLUX on nodes is a density that only FACE CONDITIONS integrate: the Neumann
#     side needs ThermalFace2D2N conditions on its interface, or it sees no source at all.
raise SystemExit("fill the marked region: each side's model part, material, boundary "
                 "conditions and solver -- the comments above it say what the loop needs")
# ── SIDE SETUP AND SOLVE ─ openPASO DOES NOT SERVE THIS ─ end

def coupled(acc, label):
    for n in iface_l: n.SetSolutionStepValue(KM.TEMPERATURE, 0.0)
    acc.Initialize(); acc.InitializeSolutionStep()
    x = KM.Vector(len(iface_l))
    for i in range(len(iface_l)): x[i] = 0.0
    for it in range(1, 60):
        for i, n in enumerate(iface_l): n.SetSolutionStepValue(KM.TEMPERATURE, x[i])
        sl.Solve()
        # A NODAL REACTION IS AN INTEGRATED QUANTITY; FACE_HEAT_FLUX IS A
        # DENSITY THAT THE CONDITION INTEGRATES AGAIN. Passing the reaction
        # straight across double-integrates it, and the coupling converges
        # -- cleanly, with the accelerator working -- to the WRONG fixed
        # point. The reactions are the functional int q phi_i ds of the flux
        # density q: solve M q = R with M the interface's own P1 mass matrix
        # (the density rule; no node of this interface is held by an outer
        # Dirichlet condition, so every row is kept).
        R = np.array([n.GetSolutionStepValue(KM.REACTION_FLUX) for n in iface_l])
        o = np.argsort([n.Y for n in iface_l])
        y = np.array([iface_l[i].Y for i in o])
        M = np.zeros((len(y), len(y)))
        for e in range(len(y) - 1):
            M[e:e + 2, e:e + 2] += (y[e + 1] - y[e]) / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        q = np.empty(len(R))
        q[o] = np.linalg.solve(M, R[o])
        if MUTATE and label == "constant":
            q = R    # the planted wrong answer: the reaction passed across as if it were a density
        for i, n in enumerate(iface_r):
            n.SetSolutionStepValue(KM.FACE_HEAT_FLUX, -q[i])
        sr.Solve()
        t_new = [n.GetSolutionStepValue(KM.TEMPERATURE) for n in iface_r]
        r = KM.Vector(len(iface_l))
        for i in range(len(iface_l)): r[i] = t_new[i] - x[i]
        res = max(abs(r[i]) for i in range(len(iface_l)))
        if res < COUPLING_TOL: break
        acc.InitializeNonLinearIteration(); acc.UpdateSolution(r, x)
        acc.FinalizeNonLinearIteration()
    return it, [x[i] for i in range(len(iface_l))]

it_a, t_a = coupled(FSI.AitkenConvergenceAccelerator(0.5), "aitken")
it_c, t_c = coupled(FSI.ConstantRelaxationConvergenceAccelerator(0.5), "constant")
t_exact = (T_LEFT*K1/L1 + T_RIGHT*K2/L2) / (K1/L1 + K2/L2)
print("FSI aitken   %2d iterations, interface T = %.6f" % (it_a, sum(t_a)/len(t_a)))
print("FSI constant %2d iterations, interface T = %.6f" % (it_c, sum(t_c)/len(t_c)))
print("FSI analytic interface T = %.6f  (derived from k, L and the two BCs)" % t_exact)
# One VERDICT line per accelerator (VERDICT <code> <entry> <kind> ref=<v> got=<v> tol=<v> [tol_from=<source>] PASS|FAIL).
# The reference is the closed-form
# interface temperature of two conducting strips in series; P1 elements on
# these meshes are nodally exact for that piecewise-linear profile, so the only
# distance left is the coupling's. Its bound is the stated coupling tolerance:
# the Dirichlet-Neumann map of two strips is affine with slope -r,
# r = K1 L2 / (K2 L1) >= 0, so the stopping residual |G(x) - x| = (1 + r) |x - x*|
# and |x - x*| < COUPLING_TOL; plus the rounding bound of the two values compared
# (REL_FLOOR, openPASO's floating-point zero, Higham 2002 eq. 3.5).
REL_FLOOR = 1e-14
for _label, _t in (("aitken", sum(t_a)/len(t_a)), ("constant", sum(t_c)/len(t_c))):
    _tol = COUPLING_TOL + REL_FLOOR * (abs(_t) + abs(t_exact))
    _ok = abs(_t - t_exact) <= _tol
    print("VERDICT kratos fsi_partitioned closed_form ref=%.6e got=%.6e tol=%.6e "
          "tol_from=the_stated_coupling_tolerance;P1_nodally_exact_for_a_piecewise_linear_profile %s"
          % (t_exact, _t, _tol, "PASS" if _ok else "FAIL"))

ok = all(abs(_t - t_exact) <= COUPLING_TOL + REL_FLOOR * (abs(_t) + abs(t_exact))
         for _t in (sum(t_a)/len(t_a), sum(t_c)/len(t_c)))
print("FSI interface matches the derived value:", ok)
print("FSI accelerator saved %d iterations" % (it_c - it_a))
""")


def _fsi_partitioned_2d(params: dict) -> str:
    """Two conducting strips coupled Dirichlet-Neumann across an interface."""
    return _PARTITIONED.substitute(
        title=params.get("title", "Partitioned coupling with an FSI accelerator"),
        nx=_v(params, "nx"), ny=_v(params, "ny"),
        l1=_v(params, "length_left"), l2=_v(params, "length_right"),
        height=_v(params, "height"),
        k1=_v(params, "conductivity_left"),
        k2=_v(params, "conductivity_right"),
        t_left=_v(params, "temperature_left"),
        t_right=_v(params, "temperature_right"),
        # a setting (not a problem value): the coupling stop, which the verdict's bound is derived from
        coupling_tol=setting(params, "coupling_tol", 1e-9),
    )


GENERATORS = {
    "fsi_partitioned_2d": _fsi_partitioned_2d,
}

KNOWLEDGE = {
    "fsi_partitioned": {
        "description": (
            "Partitioned Dirichlet-Neumann coupling driven by a "
            "KratosFSIApplication convergence accelerator (Aitken, MVQN, "
            "IBQN-MVQN, constant relaxation). The served script is a "
            "contract: each side's setup and solve are yours."
        ),
        "application": "FSIApplication",
        "pitfalls": [
            "[Numerical] A NODAL REACTION IS AN INTEGRATED QUANTITY AND A "
            "FACE FLUX IS A DENSITY. Passing REACTION_FLUX straight across "
            "an interface double-integrates it: the coupling still "
            "converges, the accelerator still works, and it lands on the "
            "WRONG fixed point. Measured: an interface temperature that can be "
            "derived analytically converged cleanly to about a third of it "
            "instead. The reactions are the "
            "functional int q phi_i ds of the flux density q: solve M q = R "
            "with the interface's own mass matrix, and the same run lands on "
            "the derived value. Nothing about the failure "
            "looks like a failure. Signal: the interface TEMPERATURE "
            "converges cleanly under the Aitken loop to a value you can "
            "also derive analytically, and misses it. "
            "Derive the interface value and compare; a clean "
            "convergence to the wrong number has no other symptom.",

            "[API] REACTION_FLUX IS IDENTICALLY ZERO UNLESS THE STRATEGY WAS "
            "BUILT TO COMPUTE IT. The first flag of ResidualBasedLinearStrategy "
            "is CalculateReactionsFlag; with it False the solve is entirely "
            "correct and the reactions are all zero. A Dirichlet-Neumann "
            "exchange then transfers nothing, the residual is zero on the "
            "first pass, and the coupling reports CONVERGED IN ONE ITERATION. "
            "A coupling that converges immediately is exchanging nothing "
            "until proven otherwise. Signal: the iteration count is 1, and every "
            "transferred value reads back as exactly zero while each side 's"
            "own solve is correct.",

            "[API] A NODAL FLUX IS NOT A LOAD. Setting FACE_HEAT_FLUX on the "
            "receiving nodes contributes nothing unless FACE CONDITIONS "
            "integrate it over the boundary -- ThermalFace2D2N for a 2-D "
            "line. Without them the receiving side sees no source at all and "
            "sits at its initial value, while every variable you set reads "
            "back exactly as assigned. Signal: the receiving field is uniformly "
            "its initial value while the variable you set reads back "
            "correctly on every node -- assignment succeeded, assembly "
            "never happened.",

            "[Setup] A LaplacianElement WITHOUT CONVECTION_DIFFUSION_SETTINGS "
            "SEGFAULTS. The settings object on ProcessInfo names which "
            "variable is the unknown, which is the diffusivity and which are "
            "the sources; without it the element dereferences an unset "
            "pointer. There is no exception and no message -- the process "
            "dies with exit 139. Signal: the process terminates with SIGSEGV and no "
            "Python traceback, immediately at the first solve rather than "
            "during setup. Set the settings object before creating any "
            "element.",

            "[Numerical] THE ACCELERATOR EARNS ITS KEEP ONLY WHEN THE "
            "COUPLING IS STIFF. With matched conductivities both Aitken and "
            "constant relaxation converge in 2 iterations, so a comparison "
            "on an easy case proves nothing about the accelerator. Raise the "
            "conductivity ratio and the gap opens: measured 3 against 25 at "
            "a ratio of 10. Judge an accelerator on the case that needs one. "
            "Signal: two accelerators reporting the SAME iteration count "
            "on your test case -- that is the case being too easy, not the "
            "accelerators being equivalent.",
        ],
    },
}
