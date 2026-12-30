"""EXPRESSIONS FROM OUTSIDE THE SERVER ARE READ, NEVER RUN (security rule 2).

The model passes expressions as text: a source term, a coefficient, an exact solution, a residual term, a value in a
config.json. Until 1.4.0 the server read such text with eval, sympy.sympify or sympy.lambdify, and each of them runs
Python: eval with empty builtins still reaches `().__class__.__bases__[0].__subclasses__()`, sympify is eval with
sympy's names, lambdify writes the expression into Python source and execs it.

This module is the one reader. parse() reads the text with ast.parse and admits only

    numbers                     int and float literals (no strings, no complex, no bool)
    names                       identifiers, none starting with "__"; each site states which names mean what
    arithmetic                  + - * / ** % // and unary + -
    calls of math functions     a name from the site's stated list (MATH_FUNCTIONS for sympy), or np./numpy./math.
                                followed by a name of MATH_NAMES; positional arguments only

and refuses everything else (attributes, subscripts, comprehensions, lambdas, keywords, strings, statements). It also
bounds the text (MAX_CHARS), the tree (MAX_NODES, MAX_DEPTH) and an integer power of numbers (MAX_POWER), so no
expression can hold the server for long. The values are then BUILT by walking the tree:

    to_sympy(text, locals)      the sympy object sympify gave for the same text (a number literal becomes the
                                Integer or Float sympify makes of it, a name a local or a Symbol, pi and E sympy's)
    evaluate(text, env)         the value eval gave with the same environment (Python's operators on the same
                                operands, in the same order; names and functions only from `env`)
    sympy_function(args, exprs) what lambdify gave: a function evaluating sympy expressions with numpy or math,
                                by walking each expression (common subexpressions computed once)

Nothing is evaluated as code, and no text reaches sympify, parse_expr, lambdify, eval or exec.
"""
from __future__ import annotations

import ast
import math
import operator

MAX_CHARS = 20_000
MAX_NODES = 5_000
MAX_DEPTH = 200
MAX_POWER = 10_000

# The functions a sympy-read expression may call, each with the sympy name it becomes (sympify's own names, with
# Python's abs, min and max as sympify reads them on symbols and ln as sympy's alias of log).
MATH_FUNCTIONS = {
    "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "sec": "sec", "csc": "csc",
    "asin": "asin", "acos": "acos", "atan": "atan", "acot": "acot", "atan2": "atan2",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh", "coth": "coth", "asinh": "asinh", "acosh": "acosh",
    "atanh": "atanh", "exp": "exp", "log": "log", "ln": "log", "sqrt": "sqrt", "cbrt": "cbrt",
    "Abs": "Abs", "abs": "Abs", "sign": "sign", "floor": "floor", "ceiling": "ceiling",
    "Min": "Min", "Max": "Max", "min": "Min", "max": "Max", "Heaviside": "Heaviside", "erf": "erf", "erfc": "erfc",
}
# sympify's names for constants
SYMPY_CONSTANTS = {"pi": "pi", "E": "E", "oo": "oo"}
# The names an expression may take from a module (np.sin, math.pi): math functions and constants of numpy and math.
MATH_NAMES = frozenset({
    "sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "asin", "acos", "atan", "atan2", "sinh", "cosh",
    "tanh", "arcsinh", "arccosh", "arctanh", "asinh", "acosh", "atanh", "exp", "expm1", "log", "log10", "log2",
    "log1p", "sqrt", "cbrt", "abs", "fabs", "absolute", "sign", "floor", "ceil", "minimum", "maximum", "power",
    "hypot", "erf", "erfc", "heaviside", "pi", "e"})
_MODULE_NAMES = ("np", "numpy", "math")

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


class ExpressionRefused(ValueError):
    """Text that is not an expression this reader admits; the message says what it holds instead."""


def _module_attr(node) -> bool:
    return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
            and node.value.id in _MODULE_NAMES and node.attr in MATH_NAMES)


def parse(text, *, literals: bool = False, tuples: bool = False) -> ast.Expression:
    """The validated tree of `text` (see the module text); a tree passed in is validated the same way. `literals`:
    also admit str, bool and None constants and tuples and lists, as a datum of a served contract's keyword states
    (no calls then). `tuples`: admit tuples and lists of expressions."""
    if isinstance(text, ast.Expression):
        _check(text, literals, tuples)
        return text
    if not isinstance(text, str):
        raise ExpressionRefused(f"an expression is text, not {type(text).__name__}")
    if len(text) > MAX_CHARS:
        raise ExpressionRefused(f"the expression is {len(text)} characters long; at most {MAX_CHARS} are read")
    src = text.strip()
    if not src:
        raise ExpressionRefused("the expression is empty")
    try:
        tree = ast.parse(src, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ExpressionRefused(f"not a valid expression ({type(exc).__name__}: {getattr(exc, 'msg', exc)})") from None
    _check(tree, literals, tuples)
    return tree


def _check(tree, literals: bool, tuples: bool = False) -> None:
    count = 0
    stack = [(tree, 0)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > MAX_NODES:
            raise ExpressionRefused(f"the expression has more than {MAX_NODES} parts")
        if depth > MAX_DEPTH:
            raise ExpressionRefused(f"the expression nests deeper than {MAX_DEPTH}")
        if isinstance(node, ast.Expression):
            pass
        elif isinstance(node, ast.Constant):
            v = node.value
            ok = (isinstance(v, (int, float)) and not isinstance(v, bool)) or (
                literals and (v is None or isinstance(v, (str, bool))))
            if not ok:
                raise ExpressionRefused(f"{type(v).__name__} constant {v!r} is not a number")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ExpressionRefused(f"the name {node.id!r} is not admitted")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise ExpressionRefused(f"the operator {type(node.op).__name__} is not arithmetic")
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY:
                raise ExpressionRefused(f"the operator {type(node.op).__name__} is not arithmetic")
        elif isinstance(node, ast.Call):
            if literals:
                raise ExpressionRefused("a call is not a datum")
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise ExpressionRefused("a function is called with positional arguments only")
            if not (isinstance(node.func, ast.Name) or _module_attr(node.func)):
                raise ExpressionRefused(f"{ast.unparse(node.func)[:60]!r} is not a math function")
            if isinstance(node.func, ast.Name) and node.func.id.startswith("__"):
                raise ExpressionRefused(f"the name {node.func.id!r} is not admitted")
            for a in node.args:
                stack.append((a, depth + 1))
            continue                                           # the function node is checked here, not visited
        elif isinstance(node, ast.Attribute):
            if not _module_attr(node):
                raise ExpressionRefused(f"attribute access {ast.unparse(node)[:60]!r} is not admitted")
            continue
        elif isinstance(node, (ast.Tuple, ast.List)) and (literals or tuples):
            pass
        elif isinstance(node, (ast.Load,)) or type(node) in _BINOPS or type(node) in _UNARY:
            continue
        else:
            raise ExpressionRefused(f"{type(node).__name__} is not part of an arithmetic expression")
        for child in ast.iter_child_nodes(node):
            stack.append((child, depth + 1))


def _power_guard(base, exp) -> None:
    """An integer power of numbers whose result no reader needs and no server should compute (9**9**9)."""
    try:
        import sympy as sp
        if isinstance(exp, sp.Basic):
            if exp.is_Rational and isinstance(base, sp.Basic) and base.is_Number and abs(exp.p) > MAX_POWER \
                    and base not in (0, 1, -1):
                raise ExpressionRefused(f"a power of numbers with exponent {exp} is not computed")
            return
    except ImportError:
        pass
    if isinstance(exp, int) and isinstance(base, int) and abs(exp) > MAX_POWER and base not in (0, 1, -1):
        raise ExpressionRefused(f"a power of integers with exponent {exp} is not computed")


# ── sympy objects ─────────────────────────────────────────────────────────────────────────────────────────────────
def to_sympy(text, locals: dict | None = None):
    """The sympy object of `text` (already a sympy object: returned as it is). Names: `locals` first, then sympy's pi,
    E and oo, else a Symbol of that name; calls: MATH_FUNCTIONS (or a local that is a sympy function)."""
    import sympy as sp
    if isinstance(text, sp.Basic):
        return text
    if isinstance(text, int) and not isinstance(text, bool):
        return sp.Integer(text)
    if isinstance(text, float):
        return sp.Float(text)
    src = text
    tree = parse(src)
    loc = dict(locals or {})
    raw = src if isinstance(src, str) else None

    def build(node):
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Constant):
            v = node.value
            if isinstance(v, int):
                return sp.Integer(v)
            seg = ast.get_source_segment(raw.strip(), node) if raw is not None else None
            return sp.Float(seg if seg else repr(v))
        if isinstance(node, ast.Name):
            if node.id in loc:
                return loc[node.id]
            if node.id in SYMPY_CONSTANTS:
                return getattr(sp, SYMPY_CONSTANTS[node.id])
            if node.id in MATH_FUNCTIONS:
                raise ExpressionRefused(f"{node.id} is a function and is called, not used as a value")
            return sp.Symbol(node.id)
        if isinstance(node, ast.Attribute):                    # np.pi, math.e
            if node.attr == "pi":
                return sp.pi
            if node.attr == "e":
                return sp.E
            raise ExpressionRefused(f"{ast.unparse(node)} is a function and is called, not used as a value")
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](build(node.operand))
        if isinstance(node, ast.BinOp):
            a, b = build(node.left), build(node.right)
            if isinstance(node.op, ast.Pow):
                _power_guard(a, b)
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            args = [build(a) for a in node.args]
            fn = loc.get(name) if isinstance(node.func, ast.Name) else None
            if fn is None:
                key = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "arctan2": "atan2", "fabs": "abs",
                       "absolute": "abs", "ceil": "ceiling"}.get(name, name)
                if key not in MATH_FUNCTIONS:
                    raise ExpressionRefused(f"{name!r} is not one of the math functions an expression may call")
                fn = getattr(sp, MATH_FUNCTIONS[key])
            elif not (isinstance(fn, type) and issubclass(fn, sp.Basic)) and not isinstance(fn, sp.FunctionClass):
                raise ExpressionRefused(f"{name!r} is not a function")
            return fn(*args)
        raise ExpressionRefused(f"{type(node).__name__} is not part of an arithmetic expression")
    try:
        return build(tree)
    except RecursionError:
        raise ExpressionRefused(f"the expression nests deeper than {MAX_DEPTH}") from None


# ── numbers ──────────────────────────────────────────────────────────────────────────────────────────────────────
def evaluate(text, env: dict, *, literals: bool = False, tuples: bool = False):
    """The value of `text` with the names of `env` (what eval(text, {"__builtins__": {}}, env) gave for an admitted
    expression): a name must be in `env` (NameError otherwise, as eval raised), a call's function is a callable of
    `env` or np./numpy./math. of a module in `env` with a name of MATH_NAMES."""
    tree = parse(text, literals=literals, tuples=tuples)

    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise NameError(f"name {node.id!r} is not defined")
            return env[node.id]
        if isinstance(node, ast.Attribute):
            mod = env.get(node.value.id)
            if mod is None:
                raise NameError(f"name {node.value.id!r} is not defined")
            return getattr(mod, node.attr)
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp):
            a, b = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow):
                _power_guard(a, b)
            return _BINOPS[type(node.op)](a, b)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fn = env.get(node.func.id)
                if fn is None:
                    raise NameError(f"name {node.func.id!r} is not defined")
            else:
                mod = env.get(node.func.value.id)
                if mod is None:
                    raise NameError(f"name {node.func.value.id!r} is not defined")
                fn = getattr(mod, node.func.attr)
            if not callable(fn):
                raise TypeError(f"{ast.unparse(node.func)!r} is not callable")
            return fn(*[value(a) for a in node.args])
        if isinstance(node, ast.Tuple):
            return tuple(value(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [value(e) for e in node.elts]
        raise ExpressionRefused(f"{type(node).__name__} is not part of an arithmetic expression")
    try:
        return value(tree)
    except RecursionError:
        raise ExpressionRefused(f"the expression nests deeper than {MAX_DEPTH}") from None


# ── sympy expressions as numeric functions (in place of lambdify) ────────────────────────────────────────────────
def _numeric_ops(module: str):
    import numpy as np
    if module == "math":
        def heaviside(x, h0=0.5):
            return 0.0 if x < 0 else 1.0 if x > 0 else h0
        return {"sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos,
                "atan": math.atan, "atan2": math.atan2, "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
                "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh, "exp": math.exp, "log": math.log,
                "sqrt": math.sqrt, "Abs": abs, "sign": lambda x: math.copysign(1.0, x) if x else 0.0,
                "floor": math.floor, "ceiling": math.ceil, "erf": math.erf, "erfc": math.erfc,
                "Heaviside": heaviside, "Min": min, "Max": max, "pi": math.pi, "E": math.e,
                "cot": lambda x: 1 / math.tan(x), "sec": lambda x: 1 / math.cos(x), "csc": lambda x: 1 / math.sin(x),
                "coth": lambda x: 1 / math.tanh(x), "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x)}
    import functools as _ft
    return {"sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
            "atan2": np.arctan2, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "asinh": np.arcsinh,
            "acosh": np.arccosh, "atanh": np.arctanh, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "Abs": np.abs,
            "sign": np.sign, "floor": np.floor, "ceiling": np.ceil, "Heaviside": lambda x, h0=0.5: np.heaviside(x, h0),
            "Min": lambda *a: _ft.reduce(np.minimum, a), "Max": lambda *a: _ft.reduce(np.maximum, a),
            "pi": np.pi, "E": np.e, "cot": lambda x: 1 / np.tan(x), "sec": lambda x: 1 / np.cos(x),
            "csc": lambda x: 1 / np.sin(x), "coth": lambda x: 1 / np.tanh(x), "cbrt": np.cbrt}


def sympy_function(args, exprs, module: str = "numpy", cse: bool = True):
    """f(*values) -> the value of `exprs` (one sympy expression, or a list of them) at args = values, computed with
    numpy (arrays broadcast) or math, as lambdify(args, exprs, module, cse=cse) computed it, by walking each
    expression. Each sympy node evaluates by its kind: numbers, the symbols of `args` and of the common
    subexpressions, Add, Mul, Pow, the functions of MATH_FUNCTIONS, Piecewise and its relations; any other kind is
    refused when the function is made."""
    import sympy as sp
    ops = _numeric_ops(module)
    single = not isinstance(exprs, (list, tuple))
    items = [to_sympy(e) for e in ([exprs] if single else exprs)]
    if cse:
        repl, reduced = sp.cse(items)
    else:
        repl, reduced = [], items
    args = list(args)
    np_mod = __import__("numpy") if module != "math" else None
    rel = {sp.StrictLessThan: operator.lt, sp.LessThan: operator.le, sp.StrictGreaterThan: operator.gt,
           sp.GreaterThan: operator.ge, sp.Equality: operator.eq, sp.Unequality: operator.ne}

    def check(e):
        for node in sp.preorder_traversal(e):
            if node.is_Symbol or node.is_Number or isinstance(node, (sp.Add, sp.Mul, sp.Pow, sp.Piecewise,
                                                                        sp.NumberSymbol, sp.logic.boolalg.BooleanAtom,
                                                                        sp.And, sp.Or, sp.Not, sp.core.containers.Tuple,
                                                                        sp.functions.elementary.piecewise.ExprCondPair)):
                continue
            if type(node) in rel:
                continue
            if isinstance(node, sp.Function) and type(node).__name__ in ops:
                continue
            raise ExpressionRefused(f"{type(node).__name__} cannot be evaluated numerically here")
    for _s, sub in repl:
        check(sub)
    for e in reduced:
        check(e)

    def num(e, env):
        if e in env:
            return env[e]
        if e.is_Integer:
            return int(e)
        if e.is_Rational:
            return e.p / e.q
        if e.is_Float:
            return float(e)
        if isinstance(e, sp.NumberSymbol):
            return ops["pi"] if e is sp.pi else ops["E"] if e is sp.E else float(e)
        if e is sp.oo:
            return math.inf
        if e is sp.S.NegativeInfinity:
            return -math.inf
        if e is sp.nan:
            return math.nan
        if e is sp.true:
            return True
        if e is sp.false:
            return False
        if isinstance(e, sp.Add):
            terms = [num(a, env) for a in e.args]
            out = terms[0]
            for t in terms[1:]:
                out = out + t
            return out
        if isinstance(e, sp.Mul):
            fac = [num(a, env) for a in e.args]
            out = fac[0]
            for f in fac[1:]:
                out = out * f
            return out
        if isinstance(e, sp.Pow):
            b, x = e.args
            if x == sp.S.Half:
                return ops["sqrt"](num(b, env))
            if x == -sp.S.Half:
                return 1 / ops["sqrt"](num(b, env))
            if x == -1:
                return 1 / num(b, env)
            bv = num(b, env)
            xv = int(x) if x.is_Integer else num(x, env)
            return bv ** xv
        if type(e) in rel:
            return rel[type(e)](num(e.args[0], env), num(e.args[1], env))
        if isinstance(e, sp.And):
            vals = [num(a, env) for a in e.args]
            return _ft_reduce(np_mod.logical_and if np_mod else (lambda p, q: p and q), vals)
        if isinstance(e, sp.Or):
            vals = [num(a, env) for a in e.args]
            return _ft_reduce(np_mod.logical_or if np_mod else (lambda p, q: p or q), vals)
        if isinstance(e, sp.Not):
            v = num(e.args[0], env)
            return np_mod.logical_not(v) if np_mod else (not v)
        if isinstance(e, sp.Piecewise):
            pairs = [(num(c, env), num(v, env)) for v, c in e.args]
            if np_mod is not None:
                conds = [np_mod.asarray(c, bool) for c, _v in pairs]
                return np_mod.select(conds, [v for _c, v in pairs], default=np_mod.nan)
            for c, v in pairs:
                if c:
                    return v
            return math.nan
        fn = ops[type(e).__name__]
        return fn(*[num(a, env) for a in e.args])

    # THE SAME OPERATIONS IN THE SAME ORDER AS lambdify: sympy's own code printer (the one lambdify uses for this
    # module) writes each expression as text, and that text is read by parse() and computed by evaluate() -- read,
    # never exec'd. The result is lambdify's to the last bit (Python's operators on the same operands, in the
    # printer's order); an expression whose printed text this reader does not admit (a keyword argument, a
    # comparison) is computed by walking its sympy tree instead (num above).
    if module == "math":
        from sympy.printing.pycode import PythonCodePrinter as _Printer
        base_env = {"math": math, "abs": abs, "min": min, "max": max}
    else:
        from sympy.printing.numpy import NumPyPrinter as _Printer
        base_env = {"numpy": np_mod}
    printer = _Printer({"fully_qualified_modules": True, "inline": True, "allow_unknown_functions": False})

    def printed(e):
        try:
            return parse(printer.doprint(e))
        except Exception:                                      # noqa: BLE001 -- not admitted: the tree walk computes it
            return None
    arg_names = [printer.doprint(a) for a in args]
    repl_code = [(s, printer.doprint(s), printed(sub)) for s, sub in repl]
    out_code = [printed(e) for e in reduced]

    def f(*values):
        env = dict(zip(args, values))
        names = dict(base_env)
        names.update(zip(arg_names, values))
        for (s, sname, tree), (_s, sub) in zip(repl_code, repl):
            env[s] = names[sname] = evaluate(tree, names) if tree is not None else num(sub, env)
        out = [evaluate(tree, names) if tree is not None else num(e, env) for tree, e in zip(out_code, reduced)]
        return out[0] if single else out
    return f


def _ft_reduce(fn, vals):
    import functools
    return functools.reduce(fn, vals)
