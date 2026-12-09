"""A Dirichlet condition on a block of a Taylor-Hood space in dolfinx: the form that is silent, measured on this install.

The physics FEniCSx serves with a Taylor-Hood space W = P2 vector x P1 take their records from tools.deep_knowledge
(shared); FEniCSx's backend attaches this fact to them on every return path of get_knowledge.

Measured (tests/test_the_fenics_mixed_space_dirichlet_fact_is_measured.py re-runs it and compares each number served
below): dofs located on the collapsed space alone and a condition built without a space give a condition on V0 that
LinearProblem on W takes without an error and that holds no dof of W: the matrix it assembles is the one with no
condition, and the load vector alone is overwritten at the condition's numbers. What is solved is the singular system
of the problem with no Dirichlet condition, and the field returned depends on the solver: of order 1e12 from a direct
solve, of order 1 from PETSc's default iteration, which ends at its limit; neither raises. Before this, a one-code run
met it: a field of size 1.7e8 and no error, after the form with W.sub(0) had raised TypeError.
"""

# The physics whose served discretisation is the Taylor-Hood pair the measurement used. Not navier_stokes: its
# prepare_simulation reply is at its cap, and this entry there pushed the record's "materials" out (measured).
TAYLOR_HOOD_PHYSICS = ("nearly_incompressible_elasticity", "stokes")

TAYLOR_HOOD_DIRICHLET = (
    "[API] fem.dirichletbc(g, dofs) with dofs from fem.locate_dofs_topological(V0, fdim, facets), V0 the collapsed "
    "W.sub(0) of a Taylor-Hood space W, is a condition on V0: LinearProblem on W takes it without an error and holds "
    "no dof of W. Measured on this install (dolfinx 0.10.0, P2/P1 on an 8 x 8 unit square, u = 0 on the boundary, u-p "
    "elasticity at lam/mu = 1e4 and Stokes): the matrix was the one with no condition and the load vector alone was "
    "overwritten, at the condition's 128 numbers, 25 of them the block's boundary dofs. MUMPS returned from that "
    "singular system an ||u||_L2 of order 1e12, where a condition on the block's own 128 boundary dofs gave 1.4e-05 "
    "(elasticity) and round-off (Stokes, whose field is zero); with no petsc_options GMRES ran to its iteration limit "
    "(KSP reason -3) and returned 3 to 4; both fields were nonzero on the boundary. Signal: a mixed solve that ends "
    "without an error at a field far above its data, nonzero where it was held."
)
