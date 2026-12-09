"""scikit-fem biharmonic / plate bending generators and knowledge."""


from ..._placeholders import as_float, expression, is_placeholder, setting, value as _v


def _biharmonic_2d(params: dict) -> str:
    """FORMAT TEMPLATE — every problem value is a SET_<name> placeholder unless params give it; determine each one for your specific problem.

    Biharmonic equation (Kirchhoff plate bending) with Morley element."""
    refine_level = _v(params, "refine_level")
    source = _v(params, "source")
    lx, ly = _v(params, "lx"), _v(params, "ly")          # the plate [0, lx] x [0, ly]
    u_boundary = _v(params, "u_boundary")                # the clamped edge: the deflection
    dudn_boundary = _v(params, "dudn_boundary")          # the clamped edge: the normal derivative
    D = _v(params, "D")                                  # the plate's flexural rigidity: D lap(lap(u)) = f
    return f'''\
"""Biharmonic equation: Morley element — scikit-fem"""
from skfem import *
import numpy as np
import json

m = MeshTri.init_symmetric().scaled(({lx}, {ly})).refined({refine_level})
e = ElementTriMorley()
ib = Basis(m, e)

@BilinearForm
def biharmonic(u, v, w):
    # the flexural rigidity times the Hessian inner product D^2 u : D^2 v
    return {D} * (u.hess[0][0]*v.hess[0][0] + u.hess[1][1]*v.hess[1][1]
                  + 2*u.hess[0][1]*v.hess[0][1])

@LinearForm
def load(v, w):
    return {source} * v

K = asm(biharmonic, ib)
f = asm(load, ib)

# BOUNDARY CONDITIONS ON A MORLEY ELEMENT: which dofs you constrain IS the
# boundary condition. Morley carries two kinds of dof — a value at each vertex
# ('u') and a normal derivative at each edge midpoint ('u_n') — so:
#
#   CLAMPED          u = 0 AND du/dn = 0  ->  d.flatten()      (both blocks)
#   SIMPLY SUPPORTED u = 0 only           ->  d.nodal['u']     (values only)
#
# Choose deliberately: the two are one call apart and neither errors. Under a
# uniform load on a square plate, simple support gives a peak deflection about
# 3.4x the clamped one, so picking the wrong one is a wrong answer, not a wrong
# decimal.
#
# TRAP: .facet_ix is NOT the global normal-derivative dofs — it numbers them
# within the facet block, so it starts near zero while the real ones sit past
# the whole value block. Constraining it silently pins unrelated dofs, with no
# error. Address the blocks by name, d.nodal['u'] and d.facet['u_n'], which are
# global and say what they are. (Check on any mesh with
# sorted(d.facet_ix) == sorted(d.facet['u_n']) — it is False.)
d = ib.get_dofs()
D = d.flatten()                      # CLAMPED: both blocks
x = ib.zeros()
x[d.nodal['u']] = {u_boundary}                 # the deflection at the boundary vertices
x[d.facet['u_n']] = {dudn_boundary}            # the OUTWARD normal derivative at the boundary edge midpoints
                                               # (skfem points a boundary facet's Morley normal outward)
u = solve(*condense(K, f, x=x, D=D))

print(f"Biharmonic: {{K.shape[0]}} DOFs, max(u)={{u.max():.6e}}")

summary = {{"n_dofs": K.shape[0], "max_value": float(u.max())}}
with open("results_summary.json", "w") as _f:
    json.dump(summary, _f, indent=2)
print("Biharmonic solve complete.")
'''


KNOWLEDGE = {
    "biharmonic": {
        "description": "Biharmonic / plate bending (examples 05, 34, 41)",
        "solver": "Direct (4th order system needs fine mesh)",
        "elements": "ElementTriMorley (nonconforming), ElementTriArgyris (C1), ElementQuadBFS (C1 quad)",
        "pitfalls": [
            "[API] ElementTriMorley is the nonconforming plate "
            "element — 6 DOFs per triangle (3 vertex values + "
            "3 edge-midpoint normal-derivative values). The "
            "normal-derivative DOF is on the EDGE, not a "
            "vertex, so adjacency-based queries that assume "
            "vertex-only DOFs miss it. Signal: skfem.Basis("
            "mesh, ElementTriMorley()).Nbfun == 6 regardless of "
            "mesh refinement (per-element count). (Verified "
            "empirically.)",
            "[API] ElementTriArgyris is C^1 continuous with 21 "
            "DOFs per triangle (5th-degree polynomial). The DOFs "
            "include function values, first derivatives, and "
            "second derivatives at each vertex (6 per vertex × "
            "3 vertices = 18) plus 3 edge-midpoint normal "
            "derivatives → 21. Signal: skfem.Basis(mesh, "
            "ElementTriArgyris()).Nbfun == 21. (Verified "
            "empirically.)",
            "[API] ElementQuadBFS (Bogner-Fox-Schmit) is C^1 on "
            "quads with 16 DOFs per element (function, du/dx, "
            "du/dy, and d^2u/dxdy at each of 4 vertices). "
            "Signal: skfem.Basis(mesh, ElementQuadBFS()).Nbfun "
            "== 16. (Verified empirically.)",
            "[API] Euler-Bernoulli beam (skfem example 34): use "
            "ElementLineHermite on a MeshLine. 4 DOFs per "
            "element (deflection + slope at each endpoint), "
            "C^1 continuous. Signal: skfem.Basis(MeshLine(), "
            "ElementLineHermite()).Nbfun == 4, unchanged under "
            "refinement because it is a per-element count. "
            "(Verified empirically on skfem 12.0.1.)",
        ],
    },
}

GENERATORS = {
    "biharmonic_2d": _biharmonic_2d,
}
