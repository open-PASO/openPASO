"""Whether an expression is identically zero, or one expression a constant multiple of another: an interval
certificate first, sympy's simplification only where the certificate cannot decide (batch 10F, item 3, 7 Nov 2026).

THE COST OF sympy.simplify IS RANDOM. simplify ends in trigsimp, whose futrig factors subexpressions (sympy.factor). A
factorisation in several variables runs Wang's EEZ algorithm (sympy.polys.factortools.dmp_zz_wang): it evaluates all
variables but one at integers drawn from sympy's module generator (sympy.core.random.rng, seeded by the operating
system when sympy is imported, not by PYTHONHASHSEED) and lifts the univariate factors by Hensel lifting. The factors
are the same for every draw (factorisation in Z[x_1, ..., x_n] is unique); the time is not. Measured on DL1's
manufactured source (its coefficient k = a0 + a1 exp(-xi1) sin(pi xi2)): the zero test of catalogue_inputs took 4 to
8 s in most processes and from 20 s to beyond 10 minutes in the rest; the builder's leak gate (blind_eval.derive.
is_proportional) finished in 90 s in 21 of 42 processes and not within 29 minutes in the other 21. Every stack the
hangs left ends in trigsimp -> futrig -> factor -> dmp_zz_wang -> dmp_zz_wang_hensel_lifting.

THE CERTIFICATE (interval arithmetic: R. E. Moore, Interval Analysis, 1966; mpmath.iv, whose operations and functions
round outward, so the interval they return contains the exact value): an expression whose enclosure at a point
excludes 0 is not identically zero; two expressions a and b whose quotients' enclosures at two points are disjoint
are not proportional (a = c b with c constant gives the quotient c at every point where b is not zero). Each is a
proof, not a sample. Where no enclosure decides (an expression that vanishes at the points or is zero, one the
interval context cannot evaluate, a quotient whose divisor's enclosure holds 0), the exact test decides as before.
So no answer changes; only the time does.
"""
from __future__ import annotations

# SETTINGS (they decide no answer, only whether sympy's simplification has to run): the two points where an
# expression is enclosed, one coordinate per free symbol in the order of the symbols' names (repeated where an
# expression has more symbols): numbers in general position, the fractional parts of the golden ratio, sqrt(2),
# sqrt(3), sqrt(5) and of e, pi, sqrt(7), sqrt(11). Not each other's mirror images: manufactured fields are often
# symmetric about the middle of a unit interval (x (1 - x), sin(pi x)), and a quotient takes the same value at a point
# and at its mirror image there.
POINTS = ((0.6180339887498949, 0.41421356237309515, 0.7320508075688772, 0.2360679774997898),
          (0.7182818284590451, 0.14159265358979312, 0.6457513110645907, 0.3166247903554))


class _NoEnclosure(Exception):
    """The interval context cannot enclose the expression (a function it lacks, a complex value)."""


def _enclose(e, at: dict):
    """An interval (mpmath.iv) that contains the exact value of the sympy expression e at the point `at`
    {symbol: float}. _NoEnclosure where it cannot be formed."""
    import mpmath
    import sympy as sp
    iv = mpmath.iv
    if e.is_Symbol:
        if e not in at:
            raise _NoEnclosure(f"no value for {e}")
        return iv.mpf(at[e])
    if e.is_Integer:
        return iv.mpf(int(e))
    if e.is_Rational:
        return iv.mpf(int(e.p)) / iv.mpf(int(e.q))
    if e.is_Float:
        r = sp.Rational(e)                                       # the binary number the Float holds, exactly
        return iv.mpf(int(r.p)) / iv.mpf(int(r.q))
    if e is sp.pi:
        return iv.pi
    if e is sp.E:
        return iv.e
    if e.is_Add or e.is_Mul:
        vals = [_enclose(a, at) for a in e.args]
        out = vals[0]
        for v in vals[1:]:
            out = out + v if e.is_Add else out * v
        return out
    if e.is_Pow:
        base, ex = e.args
        b = _enclose(base, at)
        if ex.is_Integer:
            return b ** int(ex)
        if ex == sp.Rational(1, 2):
            return iv.sqrt(b)
        if float(b.a) > 0:                                       # a real power of a positive base
            return iv.exp(_enclose(ex, at) * iv.log(b))
        raise _NoEnclosure("a non-integer power of a base that is not positive")
    if isinstance(e, sp.Abs):
        return abs(_enclose(e.args[0], at))
    funcs = {sp.exp: iv.exp, sp.log: iv.log, sp.sin: iv.sin, sp.cos: iv.cos, sp.tan: iv.tan}
    if type(e) in funcs and len(e.args) == 1:
        return funcs[type(e)](_enclose(e.args[0], at))
    if isinstance(e, (sp.sinh, sp.cosh, sp.tanh)) and len(e.args) == 1:
        p, m = iv.exp(_enclose(e.args[0], at)), iv.exp(-_enclose(e.args[0], at))
        return (p - m) / 2 if isinstance(e, sp.sinh) else (p + m) / 2 if isinstance(e, sp.cosh) else (p - m) / (p + m)
    raise _NoEnclosure(f"no interval form for {type(e).__name__}")


def _points(*exprs) -> list:
    """The stated POINTS as {symbol: coordinate} for the free symbols of the expressions."""
    syms = sorted(set().union(*[e.free_symbols for e in exprs]), key=lambda s: s.name)
    return [{s: p[i % len(p)] for i, s in enumerate(syms)} for p in POINTS]


def _excludes_zero(v) -> bool:
    """The interval v lies on one side of 0 (an endpoint that is NaN never does)."""
    lo, hi = float(v.a), float(v.b)       # rounding to the nearest double keeps an endpoint's sign or makes it 0
    return lo > 0.0 or hi < 0.0


def certainly_nonzero(e) -> bool:
    """True when the sympy expression e is shown not identically zero: its enclosure at one of the stated points
    excludes 0. False when no enclosure shows it (then it may still be non-zero; the exact test decides)."""
    import sympy as sp
    from core.safe_expr import to_sympy                      # a text is read, never run (security rule 2)
    e = to_sympy(e)
    if e.is_number and e.is_zero:
        return False
    for at in _points(e):
        try:
            if _excludes_zero(_enclose(e, at)):
                return True
        except (_NoEnclosure, ArithmeticError, ValueError, TypeError):
            continue
    return False


def certainly_not_proportional(a, b) -> bool:
    """True when a = c b holds for no constant c: the enclosures of the quotient a / b at the two stated points are
    disjoint (b's enclosure excluding 0 at both). False when they do not show it (the exact test decides)."""
    from core.safe_expr import to_sympy                      # a text is read, never run (security rule 2)
    a, b = to_sympy(a), to_sympy(b)
    qs = []
    for at in _points(a, b):
        try:
            vb = _enclose(b, at)
            if not _excludes_zero(vb):
                return False
            qs.append(_enclose(a, at) / vb)
        except (_NoEnclosure, ArithmeticError, ValueError, TypeError):
            return False
    lo = [float(q.a) for q in qs]
    hi = [float(q.b) for q in qs]
    return hi[0] < lo[1] or hi[1] < lo[0]


def is_zero(e) -> bool:
    """The sympy expression e is identically zero: sympy.simplify(e) == 0 (exact), asked only where no enclosure has
    shown e non-zero (certainly_nonzero), which gives the same answer without the simplification's random cost."""
    import sympy as sp
    from core.safe_expr import to_sympy                      # a text is read, never run (security rule 2)
    e = to_sympy(e)
    if certainly_nonzero(e):
        return False
    return sp.simplify(e) == 0
