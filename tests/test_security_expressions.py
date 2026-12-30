"""SECURITY RULE 2: nothing the model writes is evaluated in the server process (core.safe_expr).

Each former eval, sympify and lambdify site gets the texts below; none may run them -- the plant file a run would
create stays absent -- and each must still read every expression openPASO's catalogue uses, as before. The old
readers appear here only on openPASO's own fixed expressions, to compare against.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

ATTACKS = ("__import__('os').system('touch PLANT')",
           "().__class__.__bases__[0].__subclasses__()",
           "np.ctypeslib.os.system('touch PLANT')")       # through the numpy module the numeric sites exposed


@pytest.fixture
def plant(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield tmp_path / "PLANT"


def _quiet(fn, *a):
    """Call a site; a refusal (any exception, or the site's own 'cannot read' answer) is the expected outcome."""
    try:
        return fn(*a)
    except Exception as exc:                               # noqa: BLE001
        return exc


def _sites():
    from core import catalogue_inputs as CI
    from core import nonzero_certificate as NC
    from tools import boundary_omega as BO
    from tools import pde_consistency as PC
    from tools import fourc_deck_lint as FL
    from tools import febio_deck_lint as BL
    pts = [(0.5, 0.5), (0.25, 0.75)]
    P = np.array(pts)
    dom = ("polygon", ((((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (1.0, 1.0)), ((1.0, 1.0), (0.0, 1.0)),
                        ((0.0, 1.0), (0.0, 0.0))),))
    import sympy as sp
    xs = sp.symbols("x y")
    return {
        "catalogue_inputs._is_zero_datum": lambda t: CI._is_zero_datum(t),
        "catalogue_inputs._is_expression": lambda t: CI._is_expression(t),
        "catalogue_inputs._conversion": lambda t: CI._conversion(t),
        "catalogue_inputs._py_eval": lambda t: CI._py_eval(t, {"lam": 1.0, "mu": 1.0}),
        "catalogue_inputs.two_forms_why (a_u)": lambda t: CI.two_forms_why({"a_u": t, "alpha": 1.0}),
        "nonzero_certificate.certainly_nonzero": lambda t: NC.certainly_nonzero(t),
        "nonzero_certificate.certainly_not_proportional": lambda t: NC.certainly_not_proportional(t, "x"),
        "nonzero_certificate.is_zero": lambda t: NC.is_zero(t),
        "boundary_omega.numeric_function": lambda t: getattr(BO, "numeric_function", getattr(BO, "lambdify", None))(
            dom, xs, [t])(np.array([0.5]), np.array([0.5])),
        "pde_consistency._eval_source": lambda t: PC._eval_source(t, pts, 2),
        "pde_consistency._eval_expr": lambda t: PC._eval_expr(t, P),
        "pde_consistency._smooth_value": lambda t: PC._smooth_value(t),
        "pde_consistency._same_value": lambda t: PC._same_value(t, "x"),
        "pde_consistency._lambdify": lambda t: PC._lambdify(("box", ((0.0, 1.0), (0.0, 1.0))), xs, [t])(
            np.array([0.5]), np.array([0.5])),
        "fourc_deck_lint._conversion": lambda t: FL._conversion(t),
        "febio_deck_lint._conversion": lambda t: BL._conversion(t),
        "residual_gate._compile_expression": lambda t: __import__("core.residual_gate", fromlist=["x"])
        ._evaluator(__import__("core.residual_gate", fromlist=["x"])._compile_expression(t, "f"), 2)(
            np.array([[0.5], [0.5]])),
    }


@pytest.mark.parametrize("site", sorted(_sites()))
@pytest.mark.parametrize("attack", ATTACKS)
def test_each_former_eval_site_refuses_code(plant, site, attack):
    result = _quiet(_sites()[site], attack)
    assert not plant.exists(), f"{site} ran {attack!r}"
    # a site that returns a value must not have computed the attack (the subclasses list), also inside a tuple
    for r in (result if isinstance(result, tuple) else (result,)):
        assert not (isinstance(r, list) and any(isinstance(c, type) for c in r)), f"{site} evaluated {attack!r}"


def _conversion_texts():
    from core.catalogue_inputs import _CONVERSIONS as C1
    from tools.fourc_deck_lint import _CONVERSIONS as C2, _CONVERSIONS_PLANE_STRESS as C3
    from tools.febio_deck_lint import _CONVERSIONS as C4
    return sorted({t for tab in (C1, C2, C3, C4) for v in tab.values() for t in v})


def test_the_catalogue_expressions_read_as_before():
    """Every conversion text of the catalogue and of the two deck checks: the same sympy object as sympify gave, the
    same value as eval gave, and the same derivative magnitudes as lambdify gave, bit for bit."""
    import sympy as sp
    from core.safe_expr import evaluate, sympy_function, to_sympy
    names = ("lam", "mu", "E", "nu")
    loc = {n: sp.Symbol(n) for n in names}
    texts = _conversion_texts()
    assert len(texts) >= 12
    for t in texts:
        new = to_sympy(t, locals=loc)
        assert sp.srepr(new) == sp.srepr(sp.sympify(t, locals=loc)), t
        env = {"lam": 1.25, "mu": 0.75, "E": 2.0, "nu": 0.3}
        assert evaluate(t, {"sqrt": math.sqrt, **env}) == eval(t, {"__builtins__": {}, "sqrt": math.sqrt}, env), t
        ders = [sp.Abs(sp.diff(new, loc[n])) for n in names if loc[n] in new.free_symbols]
        old_f = sp.lambdify([loc[n] for n in names], ders, "math")
        new_f = sympy_function([loc[n] for n in names], ders, "math", cse=False)
        for at in ((1.0, 2.0, 3.0, 0.25), (100.0, 1.5, 4.0, 0.49)):
            assert new_f(*at) == old_f(*at), (t, at)


def test_the_domain_weights_compute_as_before():
    """The weight functions the equation check builds (boxes, disks, regions, polygon pieces): lambdify's values to the
    last bit."""
    import sympy as sp
    from core.safe_expr import sympy_function
    from tools import boundary_omega as BO
    from tools import pde_consistency as PC
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, (100, 2))
    for dom in (("box", ((0.0, 1.0), (0.0, 2.0))), ("disk", (0.5, 0.5), 0.4),
                ("regions", (((0.0, 0.5), (0.0, 1.0)), ((0.5, 1.0), (0.0, 1.0))))):
        xs, om, _bb = PC._omega_of(dom)
        with np.errstate(all="ignore"):
            a = np.asarray(sp.lambdify(xs, om, "numpy", cse=True)(p[:, 0], p[:, 1]), float)
            b = np.asarray(sympy_function(xs, om, "numpy", cse=True)(p[:, 0], p[:, 1]), float)
        assert np.array_equal(a, b, equal_nan=True), dom[0]
    for dim, kinds in ((2, ("segment", "arc")), (3, (("face", 3), ("face", 4)))):
        for kind in kinds:
            xs, P, psi = BO._generic_piece(kind, dim)
            ex = [psi, sp.diff(psi, xs[0]), sp.diff(psi, xs[0], 2)]
            vals = [rng.uniform(0.1, 0.9, 30) for _ in xs] + [rng.uniform(0.2, 1.3, 30) for _ in P]
            with np.errstate(all="ignore"):
                a = sp.lambdify(list(xs) + list(P), ex, "numpy", cse=True)(*vals)
                b = sympy_function(list(xs) + list(P), ex, "numpy", cse=True)(*vals)
            assert all(np.array_equal(np.asarray(u, float), np.asarray(v, float), equal_nan=True)
                       for u, v in zip(a, b)), kind


@pytest.mark.parametrize("text", ["sin(pi*x)*sin(pi*y)", "2*pi**2*sin(pi*x)*sin(pi*y)", "1 + 0.5*x^2",
                                  "exp(-x)*cos(y)", "sqrt(x**2 + y**2)", "abs(x - 0.5)", "tanh(10*(x - 0.5))",
                                  "log(1 + x)", "x*(1 - x)*y*(1 - y)", "1e-3*x", "0.1", "-3/4"])
def test_problem_data_expressions_read_as_before(text):
    """The forms a problem file states a datum in (the served contracts read x, y, z, t, pi and sin, cos, tan, exp,
    log, sqrt, tanh, sinh, cosh, abs): the same sympy object as sympify, the same numbers as eval."""
    import sympy as sp
    from core.safe_expr import evaluate, to_sympy
    t = text.replace("^", "**")
    assert sp.srepr(to_sympy(t)) == sp.srepr(sp.sympify(t))
    env = {"x": np.array([0.3, 0.7]), "y": np.array([0.2, 0.9]), "pi": math.pi, "sin": np.sin, "cos": np.cos,
           "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "tanh": np.tanh, "abs": np.abs}
    assert np.array_equal(np.asarray(evaluate(t, env), float),
                          np.asarray(eval(t, {"__builtins__": {}}, env), float))  # noqa: S307 -- fixed test text


def test_a_huge_power_is_refused_quickly():
    from core.safe_expr import ExpressionRefused, evaluate, to_sympy
    with pytest.raises(ExpressionRefused):
        to_sympy("9**9**9")
    with pytest.raises(ExpressionRefused):
        evaluate("9**9**9", {})
