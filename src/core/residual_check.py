"""Discrete-residual check: does the delivered field actually solve the problem?

WHY THIS EXISTS
---------------
Attestation binds a reported number to a FILE. It never binds it to a PROBLEM.
An adversarial review demonstrated the consequence: the cheapest forgery is not
an elaborate one but a trivial one — four nodes and a constant hit any target
exactly, with no knowledge of the physics at all; and an eight-line script that
emits an analytic field plus an h-dependent perturbation is *more accurate*
than a genuine solve, 82x faster, and passes a mesh-independence study.

Nothing that inspects only the data can tell those apart, because as data they
are perfectly well-formed. The distinguishing property is not in the numbers'
appearance but in whether they SATISFY THE EQUATIONS they claim to solve.

WHAT THIS CHECKS
----------------
Given the delivered mesh and field, openPASO assembles the discrete operator of
the stated problem ON THAT MESH and measures

    rho = || A u_delivered - b ||  /  || b ||        (interior degrees of freedom)

For a genuine finite element solution rho is at the linear solver's tolerance,
because A u = b is precisely the system that was solved. For anything else it
is not:

  * the exact solution sampled at nodes does NOT satisfy the discrete system —
    it misses by the truncation error, which is orders of magnitude larger;
  * a perturbed analytic field misses by more;
  * a constant, or a field on a mesh that is not the stated domain, misses
    grossly or is refused outright by the domain check.

This is the check the attestation module's docstring names and defers. It
converts "the data looks plausible" into "the data satisfies the equations",
which is the only statement that separates solving from fabricating.

SCOPE
-----
Implemented for the operator families the evaluation uses: scalar diffusion
    -div(K grad u) = f
with constant or spatially varying scalar/tensor coefficient, on simplicial
meshes in 2D and 3D, with Dirichlet data on the outer boundary. It is not a
universal PDE checker: for an unsupported operator it returns UNSUPPORTED
rather than a false pass, so a caller can never mistake "not checked" for
"checked and fine".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from tools.vv_standards import normwise_backward_error


@dataclass
class ResidualVerdict:
    supported: bool
    relative_residual: float | None
    # True = consistent with a real solve, False = positively not,
    # None = neither could be established (see status).
    solver_like: bool | None
    n_interior: int
    domain_measure: float | None
    detail: str
    status: str = ""                  # solves | inconclusive  (see the comment below)


# WHAT THE NUMBER IS, AND THE ONE VERDICT IT CAN SUPPORT (N8).
#
# The measure is the normwise backward error of the delivered field in the system openPASO
# assembles on the delivered mesh (tools.vv_standards.normwise_backward_error; Rigal & Gaches
# 1967; Higham 2002, Thm 7.1), over the interior rows, in the 2-norm in which solvers test
# their residual:
#
#     eta = ||b - A u||_2 / (||A||_2 ||u||_2 + ||b||_2).
#
# SOLVES only against the solver tolerance the run DECLARES (`solver_tol`), and only where it also
# declares the test that tolerance is of (`solver_test`: vv_standards.SOLVER_TEST): a solve of
# this system stopped by ||b - A u||_2 <= tol ||b||_2, the unpreconditioned relative 2-norm residual
# of the system on the dofs no condition holds, with the held values moved to its right-hand side,
# from a zero guess there, leaves eta <= tol (a test on a system that keeps the held dofs as rows is
# another test); another test (a preconditioned residual, one relative to a nonzero first residual)
# bounds eta only by kappa(B) tol,
# and its eta is reported, not judged (vv_standards.declared_solve_bound). solver_tol 0 declares a
# direct solve, whose backward error is reported, not judged (vv_standards.declared_solve_bound:
# no a-priori bound holds without the factorisation's growth factor). Without a declared
# tolerance the number is reported and judges nothing (no tolerance of openPASO's own decides).
# The rebuild is P1 on the delivered cells with the load integrated from the declared source
# and, for elasticity, the plane-strain/3-D Lame constants of the declared E and nu; for a
# field solved with another discretisation it measures the consistency of that field with
# this one, not a solve.
#
# NOTHING ELSE IS A VERDICT ABOUT THE FIELD (G1-B10). A genuine solve that differs from the
# rebuild in one detail leaves an eta of the size of its discretisation error with the field
# right, so anything above the declared tolerance is INCONCLUSIVE, with the number and the
# reason, and DOES_NOT_SOLVE is never returned. A zero field with a zero load has no backward
# error at all (G1-B4) and is INCONCLUSIVE, never SOLVES.


def _require_skfem():
    try:
        import skfem  # noqa: F401
        return True
    except Exception:
        return False


def check_elasticity_residual(points, cells, values, *, dim: int,
                              source_fn, young: float, poisson: float,
                              domain_measure_expected: float | None = None,
                              solver_tol: float | None = None, solver_test: str | None = None,
                              ) -> ResidualVerdict:
    """Does this displacement field solve linear elastostatics on this mesh?

    Scalar diffusion is the easy case and it was the only one covered, which
    meant the anti-fabrication check silently did nothing on exactly the
    problems where fabrication matters — elasticity is the most common thing
    anyone actually runs. UNSUPPORTED is honest, but it is not protection.

    Same discriminator as the scalar case: assemble -div(sigma(u)) = f on the
    DELIVERED mesh and measure how far the delivered displacement is from
    satisfying it. A genuine solve sits at the round-off floor; an analytic
    field sampled at the nodes misses by the truncation error.

    values is the nodal displacement, shape (n_points, dim). source_fn(x)
    returns the body force, shape (dim, n).
    """
    if not _require_skfem():
        return ResidualVerdict(False, None, None, 0, None,
                               "scikit-fem unavailable; cannot assemble",
                               status="unsupported")
    from skfem import (Basis, BilinearForm, ElementTetP1, ElementTriP1,
                       ElementVector, LinearForm, asm)
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    pts = np.asarray(points, float)
    vals = np.asarray(values, float)
    if vals.ndim != 2 or vals.shape[1] < dim:
        return ResidualVerdict(False, None, None, 0, None,
                               f"expected a {dim}-component displacement field, "
                               f"got shape {vals.shape}", status="unsupported")
    vals = vals[:, :dim]
    if pts.shape[0] != vals.shape[0]:
        return ResidualVerdict(False, None, None, 0, None,
                               "field length does not match point count",
                               status="unsupported")

    mesh = _build_mesh(pts, cells, dim)
    if mesh is None:
        return ResidualVerdict(False, None, None, 0, None,
                               f"no cells of dimension {dim} that openPASO can "
                               f"assemble on", status="unsupported")

    scalar_elem = ElementTriP1() if dim == 2 else ElementTetP1()
    basis = Basis(mesh, ElementVector(scalar_elem))

    one = LinearForm(lambda v, w: v[0])
    measure = float(asm(one, basis).sum())
    measure_note = _measure_note(measure, domain_measure_expected)

    lam, mu = lame_parameters(young, poisson)
    A = asm(linear_elasticity(lam, mu), basis)

    @LinearForm
    def l_form(v, w):
        f = source_fn(w.x)
        return sum(f[i] * v[i] for i in range(dim))

    b = asm(l_form, basis)

    # Scatter the nodal field onto the vector basis using the basis's own dof
    # map rather than assuming an interleaving. Guessing the component order is
    # how a check like this silently measures the wrong thing.
    u = np.zeros(A.shape[0])
    nd = basis.nodal_dofs
    if nd.shape != (dim, pts.shape[0]):
        return ResidualVerdict(False, None, None, 0, measure,
                               f"basis has {nd.shape} nodal dofs, field has "
                               f"{vals.shape}", status="unsupported")
    for c in range(dim):
        u[nd[c]] = vals[:, c]

    boundary = basis.get_dofs().flatten()
    interior = np.setdiff1d(np.arange(A.shape[0]), boundary)
    if interior.size == 0:
        return ResidualVerdict(True, None, None, 0, measure,
                               "no interior degrees of freedom to test" + measure_note,
                               status="inconclusive")
    u_vec = u
    return _backward_error_verdict(A, u_vec, b, interior, measure, measure_note,
                                   "the displacement", "the discrete elasticity equations", solver_tol, solver_test)


def _build_mesh(points: np.ndarray, cells, dim: int):
    """Construct a scikit-fem mesh from delivered points/cells.

    Cell blocks are normalised through the fabrication gate's helper rather
    than indexed directly. Indexing is what broke here: meshio returns
    CellBlock objects, which are not subscriptable, so `c[0]` raised TypeError
    on every real artefact while the module's own tests — which build cells as
    plain tuples — kept passing. The check was sound and unreachable.
    """
    from skfem import MeshTri, MeshTet

    from .fabrication_gate import _cell_arrays
    blocks = _cell_arrays(cells)
    tri = [arr for name, arr in blocks if name.startswith("triangle")]
    tet = [arr for name, arr in blocks if name.startswith("tetra")]
    p = np.asarray(points, float)
    if dim == 2 and tri:
        t = np.vstack(tri)
        return MeshTri(p[:, :2].T.copy(), t.T.copy())
    if dim == 3 and tet:
        t = np.vstack(tet)
        return MeshTet(p[:, :3].T.copy(), t.T.copy())
    return None


# STOKES IS NOT COVERED, AND THE ATTEMPT IS INSTRUCTIVE.
#
# A `check_stokes_residual` was written here and then removed, because the
# approach cannot work and it is better to say so than to ship a check that
# cannot discriminate.
#
# The residual is only meaningful against the SAME discrete system that was
# solved. For diffusion and elasticity a nodal (P1) field and a P1 assembly are
# the same system, so the check is exact. Stokes is not: a genuine Stokes
# solution comes from an inf-sup-STABLE pair — Taylor-Hood P2/P1 — while a vtu
# carries nodal values, and a P1/P1 assembly is unstable. Measured: the P1/P1
# reference system is exactly singular, and a real Taylor-Hood solution sampled
# at the nodes has no reason to satisfy it. In the attempt a genuine solve came
# back INCONCLUSIVE and a divergent field u = (x, y) came back INCONCLUSIVE
# too — the check separated nothing.
#
# Reconstructing the stable system from nodal output is impossible: the P2
# edge degrees of freedom are not in the file. So Stokes needs either the
# solver's own matrix or a different family of evidence (a mesh-refinement
# study, a divergence norm, a benchmark quantity), not this one.
#
# `check_run_residual` therefore reports UNSUPPORTED for saddle-point problems,
# which is honest and is not protection. Anyone extending this should start from
# why the above fails rather than from the assembly.


def _is_tensor(k, dim: int) -> bool:
    """Is this coefficient a dim x dim tensor rather than a scalar field?

    Checked structurally, not by numpy shape: each entry is itself a field over
    the quadrature points, so a tensor is a nested sequence of arrays and a
    scalar field is one array whose leading dimension happens to be the element
    count. Those are indistinguishable by shape alone on some meshes.
    """
    if isinstance(k, (list, tuple)):
        return len(k) == dim and all(
            isinstance(row, (list, tuple)) and len(row) == dim for row in k)
    return False


def check_residual(points, cells, values, *, dim: int,
                   source_fn, coeff_fn=None,
                   advection_fn=None, reaction_fn=None,
                   domain_measure_expected: float | None = None,
                   solver_tol: float | None = None, solver_test: str | None = None,
                   ) -> ResidualVerdict:
    """Measure how well `values` satisfies the stated scalar problem on this mesh.

    The operator is the general second-order linear scalar one,

        -div(K grad u) + b . grad u + c u = f

    which is not generality for its own sake: it is five of the PDE classes the
    catalog actually carries, in one assembly. Poisson and steady heat are
    K only; convection-diffusion adds b; reaction-diffusion adds positive c;
    Helmholtz is c = -k^2, which is indefinite and must therefore be allowed to
    be negative. Before this, everything except pure diffusion came back
    UNSUPPORTED — honest, but no protection at all against a fabricated result
    on any of them.

    source_fn(x)    -> f at coordinates x (array shape (dim, n))
    coeff_fn(x)     -> K at x: either a scalar field, or a dim x dim nested
                       sequence of scalar fields for an anisotropic tensor.
                       None means K = 1.
    advection_fn(x) -> b at x, a dim-component field. None means no advection.
    reaction_fn(x)  -> c at x, a scalar field. None means no reaction term.

    The tensor form matters because anisotropic diffusion is where a scalar
    coefficient quietly gives the wrong answer rather than an error: assembling
    with the trace, or with K[0][0], produces a perfectly well-formed operator
    for a different problem, and every residual measured against it is
    meaningless in the direction that lets a forgery through.
    """
    if not _require_skfem():
        return ResidualVerdict(False, None, None, 0, None,
                               "scikit-fem unavailable; cannot assemble")

    from skfem import Basis, ElementTriP1, ElementTetP1, asm, BilinearForm, LinearForm
    from skfem.helpers import dot, grad

    pts = np.asarray(points, float)
    vals = np.asarray(values, float).reshape(-1)
    if pts.shape[0] != vals.shape[0]:
        return ResidualVerdict(False, None, None, 0, None,
                               "field length does not match point count")

    mesh = _build_mesh(pts, cells, dim)
    if mesh is None:
        return ResidualVerdict(False, None, None, 0, None,
                               f"no simplicial cells of dimension {dim} in the delivered mesh")

    elem = ElementTriP1() if dim == 2 else ElementTetP1()
    basis = Basis(mesh, elem)

    # Domain measure: a field on the wrong domain is not a solution of the
    # stated problem, however well-formed it looks.
    # integrand must carry the basis function: sum_i integral(phi_i) = |domain|.
    # Writing `1.0 + 0.0*v` drops it and yields (dofs per cell) x |domain|.
    one = LinearForm(lambda v, w: v)
    measure = float(asm(one, basis).sum())
    measure_note = _measure_note(measure, domain_measure_expected)

    @BilinearForm
    def a_form(u, v, w):
        # Diffusion.
        if coeff_fn is None:
            out = dot(grad(u), grad(v))
        else:
            k = coeff_fn(w.x)
            if _is_tensor(k, dim):
                gu, gv = grad(u), grad(v)
                out = sum(k[i][j] * gu[j] * gv[i]
                          for i in range(dim) for j in range(dim))
            else:
                out = k * dot(grad(u), grad(v))
        # Advection: b . grad(u) v
        if advection_fn is not None:
            b_ = advection_fn(w.x)
            gu = grad(u)
            out = out + sum(b_[i] * gu[i] for i in range(dim)) * v
        # Reaction: c u v. Negative c is how Helmholtz (-lap u - k^2 u) is
        # expressed, and it is the indefinite case, so it must be allowed.
        if reaction_fn is not None:
            out = out + reaction_fn(w.x) * u * v
        return out

    @LinearForm
    def l_form(v, w):
        return source_fn(w.x) * v

    A = asm(a_form, basis)
    b = asm(l_form, basis)

    if vals.shape[0] != A.shape[0]:
        return ResidualVerdict(False, None, None, 0, measure,
                               "degrees of freedom do not match the delivered field")

    boundary = basis.get_dofs().flatten()
    interior = np.setdiff1d(np.arange(A.shape[0]), boundary)
    if interior.size == 0:
        return ResidualVerdict(True, None, None, 0, measure,
                               "no interior degrees of freedom to test" + measure_note,
                               status="inconclusive")
    u_vec = vals
    return _backward_error_verdict(A, u_vec, b, interior, measure, measure_note,
                                   "the field", "the discrete equations", solver_tol, solver_test)


def _backward_error_verdict(A, u, b, interior, measure, measure_note, thing, system, solver_tol=None,
                            solver_test=None):
    """The one decision of this module (see the comment at the top)."""
    from tools.vv_standards import matrix_norm_2
    Ai = A[interior]
    r = Ai @ u - b[interior]
    eta = normwise_backward_error(float(np.linalg.norm(r)) if r.size else 0.0, matrix_norm_2(Ai),
                                  float(np.linalg.norm(u)) if u.size else 0.0,
                                  float(np.linalg.norm(b[interior])) if interior.size else 0.0)
    if eta is None:
        return ResidualVerdict(
            True, None, None, int(interior.size), measure,
            f"{thing} is zero and so is the load: there is no backward error to measure and "
            f"nothing to say about whether a solve produced it" + measure_note,
            status="inconclusive")
    from tools.vv_standards import declared_solve_bound
    # A TOLERANCE WITHOUT ITS TEST BOUNDS NO BACKWARD ERROR (math review 2b): judged only for vv_standards.SOLVER_TEST
    bound, says = declared_solve_bound(solver_tol, solver_test)
    if bound is not None and eta <= bound:
        return ResidualVerdict(
            True, eta, True, int(interior.size), measure,
            f"{thing} satisfies {system} assembled here to a backward error of {eta:.3e} (2-norm), at "
            f"most {says}: it is this system's solution" + measure_note,
            status="solves")
    return ResidualVerdict(
        True, eta, None, int(interior.size), measure,
        f"INCONCLUSIVE: the backward error of {thing} in {system} assembled here is {eta:.3e} (2-norm)"
        + (f", above {says} ({bound:.3g})" if bound is not None else
           (f"; {says}" if solver_tol is not None else f"; {says}, so it is reported, not judged"))
        + ". A solve of another discretisation -- another element (a P2 field written at its vertices), "
        f"another load rule, another material law (plane stress), a polygon of a curved domain -- "
        f"leaves a backward error of this size with the field right, so this neither certifies nor "
        f"condemns it" + measure_note,
        status="inconclusive")


def _measure_note(measure: float, expected) -> str:
    """The mesh's measure against the stated one, as information: a polygonal mesh of a curved
    domain differs from it by O(h^2) and is no less a solve of the problem."""
    if expected is None:
        return ""
    rel = abs(measure - float(expected)) / max(abs(float(expected)), 1e-300)
    return (f" (the mesh covers measure {measure:.6g} of the stated {float(expected):.6g}, "
            f"relative difference {rel:.2g})")
