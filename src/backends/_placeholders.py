"""Named placeholders for the problem values a served template is not given (openPASO's no-anchoring rule).

A served template shows the FORMAT; the agent determines every VALUE from its problem. A template therefore carries no
problem value: no coefficient, material constant, source or boundary datum, domain size, mesh size, element degree,
time interval or time step. It reads each one from the params it is called with; a value the params do not give is
rendered as a named placeholder that cannot run silently:

  * Python and C++ text (FEniCSx, deal.II, NGSolve, scikit-fem, Kratos, DUNE-fem): ``SET_<name>``, a name that is
    defined nowhere, so a Python script stops with ``NameError: name 'SET_<name>' is not defined`` and a C++ program
    does not compile (``'SET_<name>' was not declared``) before anything is solved;
  * YAML, XML and deck text (4C, FEBio, SPARTA): ``<name>``, a token the code's input parser rejects.

``value`` returns the given value, or records the missing name and returns its placeholder; ``collect`` lists the
names a rendering left as placeholders, so the reply that serves the template can name them; ``placeholders_in``
finds the placeholders still present in a text, so a run of a template that still holds one can be refused.

Solver and algorithm settings (linear-solver tolerances, iteration limits, output formatting, print digits) are not
problem values: a template keeps them, read with ``setting`` and stated where they are read, with what they decide.

A given value is never changed silently: a conversion that cannot take it (a count given as 2.5, a count below 1)
refuses it with a ValueError that names the value (``count``, ``positive_count``).

A placeholder is a str (it renders in f-strings, ``str.format``, ``json.dumps`` and string joins as its text), and
arithmetic on it renders the expression (``SET_L / SET_n`` stays visible in the text). A computation that has to
decide something from the value (a comparison, a branch, a loop count, a conversion to a number) raises
``PlaceholderValueError`` instead of choosing a number: the template's code handles the missing value there.
"""
from __future__ import annotations

import contextvars
import re
from contextlib import contextmanager
from typing import Any, Callable, Iterable

PYTHON = "python"   # Python and C++ text: SET_<name>
MARKUP = "markup"   # YAML, XML and deck text: <name>

_MISSING: contextvars.ContextVar = contextvars.ContextVar("openpaso_missing_values", default=None)


class PlaceholderValueError(TypeError):
    """A computation tried to decide something from a value the template was not given."""


def _token(name: str, fmt: str) -> str:
    safe = re.sub(r"\W", "_", name)
    return f"SET_{safe}" if fmt == PYTHON else f"<{safe}>"


def _text(x: Any) -> str:
    if isinstance(x, Placeholder):
        return str.__str__(x)
    if isinstance(x, bool):
        raise PlaceholderValueError(f"cannot combine a placeholder with the boolean {x!r}")
    if isinstance(x, int):
        return repr(int(x))
    if isinstance(x, float):
        return repr(float(x))
    raise PlaceholderValueError(f"cannot combine a placeholder with {type(x).__name__} {x!r}")


class Placeholder(str):
    """A problem value the template was not given, rendered as its named placeholder (see the module docstring)."""

    def __new__(cls, text: str, names: Iterable[str] = (), fmt: str = PYTHON):
        obj = super().__new__(cls, text)
        obj.names = tuple(names)
        obj.fmt = fmt
        return obj

    # rendering: the placeholder's text, whatever the format spec
    def __str__(self) -> str:
        return str.__str__(self)

    def __repr__(self) -> str:
        return str.__str__(self)

    def __format__(self, spec: str) -> str:
        return str.__str__(self)

    # arithmetic renders the expression
    def _expr(self, other: Any, op: str, reflected: bool = False) -> "Placeholder":
        a, b = (other, self) if reflected else (self, other)
        names = tuple(dict.fromkeys(getattr(a, "names", ()) + getattr(b, "names", ())))
        return Placeholder(f"({_text(a)} {op} {_text(b)})", names, self.fmt)

    def __add__(self, other):
        if isinstance(other, str) and not isinstance(other, Placeholder):
            return str.__str__(self) + other           # string building
        return self._expr(other, "+")

    def __radd__(self, other):
        if isinstance(other, str) and not isinstance(other, Placeholder):
            return other + str.__str__(self)           # string building
        return self._expr(other, "+", True)

    def __sub__(self, other):
        return self._expr(other, "-")

    def __rsub__(self, other):
        return self._expr(other, "-", True)

    def __mul__(self, other):
        return self._expr(other, "*")

    def __rmul__(self, other):
        return self._expr(other, "*", True)

    def __truediv__(self, other):
        return self._expr(other, "/")

    def __rtruediv__(self, other):
        return self._expr(other, "/", True)

    def __pow__(self, other):
        return self._expr(other, "**")

    def __rpow__(self, other):
        return self._expr(other, "**", True)

    def __neg__(self):
        return Placeholder(f"(-{str.__str__(self)})", self.names, self.fmt)

    def __pos__(self):
        return self

    # anything that must decide from the value refuses
    def _decide(self, *_a, **_k):
        raise PlaceholderValueError(
            f"{str.__str__(self)} is a placeholder for a problem value the template was not given; "
            f"the template cannot decide anything from it")

    def __rmod__(self, other):
        if isinstance(other, str) and not isinstance(other, Placeholder):
            return str.__mod__(other, self)            # "%s" % placeholder: string formatting
        self._decide()

    __lt__ = __le__ = __gt__ = __ge__ = _decide
    __floordiv__ = __rfloordiv__ = __mod__ = __abs__ = _decide
    __int__ = __float__ = __index__ = __round__ = __trunc__ = __floor__ = __ceil__ = __bool__ = _decide
    __iter__ = __len__ = __getitem__ = __contains__ = _decide

    def __eq__(self, other):
        if isinstance(other, str):
            return str.__eq__(self, other)
        self._decide()

    def __ne__(self, other):
        if isinstance(other, str):
            return str.__ne__(self, other)
        self._decide()

    __hash__ = str.__hash__


def is_placeholder(x: Any) -> bool:
    """True when x is (or is computed from) a value the template was not given."""
    return isinstance(x, Placeholder)


def _record(name: str, kind: str) -> None:
    missing = _MISSING.get()
    if missing is not None and name not in missing:
        missing.append(name)
        missing.kinds[name] = kind


def _kind(conv: Callable | None) -> str:
    if conv is int or conv is count or conv is positive_count:
        return "int"
    if conv is float:
        return "float"
    if conv is vector:
        return "vector"
    return "value"


def value(params: dict | None, name: str | tuple, conv: Callable | None = None, *, fmt: str = PYTHON):
    """The value `params` gives for `name` (converted by `conv`), else the named placeholder.

    `name` may be a tuple of accepted keys (the first one present is read; the placeholder is named after the first).
    A key given as None counts as not given. The placeholder is SET_<name> (fmt=PYTHON) or <name> (fmt=MARKUP).
    A value `conv` cannot take is refused with a ValueError that names it: a given value is never changed silently.
    """
    keys = name if isinstance(name, tuple) else (name,)
    for k in keys:
        v = params.get(k) if params else None
        if v is not None:
            if isinstance(v, Placeholder):
                return v
            if conv is None:
                return v
            try:
                return conv(v)
            except (TypeError, ValueError) as e:
                raise ValueError(f"the value {k} = {v!r} is refused: {e}") from None
    _record(keys[0], _kind(conv))
    return Placeholder(_token(keys[0], fmt), (keys[0],), fmt)


def markup_value(params: dict | None, name: str | tuple, conv: Callable | None = None):
    """`value` for YAML, XML and deck templates: the placeholder is <name>."""
    return value(params, name, conv, fmt=MARKUP)


def derived(name: str, fmt: str = PYTHON) -> Placeholder:
    """A placeholder for text a template derives from values it was not given (a mesh listing, a table).

    Nothing is recorded: the values it derives from were recorded when they were read.
    """
    return Placeholder(_token(name, fmt), (), fmt)


def expression(text: str, fmt: str = PYTHON) -> Placeholder:
    """A placeholder whose text is an expression of other placeholders (e.g. "int(SET_T_end / SET_dt)").

    Used where a template computes a number from values it was not given; nothing is recorded.
    """
    return Placeholder(text, (), fmt)


def setting(params: dict | None, name: str, default: Any) -> Any:
    """A solver or algorithm setting (not a problem value): the params' value, else the template's setting.

    Each call site states what the setting decides (a solver stop, an iteration cap, a display), never a verdict.
    """
    v = params.get(name) if params else None
    return default if v is None else v


def count(v: Any) -> int:
    """A count (cells, steps, levels): an integer as given, refusing a non-integral number."""
    f = float(v)
    if f != int(f):
        raise ValueError(f"{v!r} is not a whole number")
    return int(f)


def positive_count(v: Any) -> int:
    """A count that must be at least 1 (cells, steps): `count`, refusing a smaller one (never raised to 1)."""
    n = count(v)
    if n < 1:
        raise ValueError(f"{v!r} is below 1")
    return n


def vector(v: Any) -> tuple:
    """A vector value: a tuple of floats as given."""
    return tuple(float(c) for c in v)


def as_float(x: Any) -> Any:
    """x as a float where the template text writes the value as a float literal; a placeholder stays."""
    return x if isinstance(x, Placeholder) else float(x)


class Missing(list):
    """The names a rendering left as placeholders, in first-use order; `kinds` maps each to int/float/vector/value."""

    def __init__(self):
        super().__init__()
        self.kinds: dict[str, str] = {}


@contextmanager
def collect():
    """Collect the names of the values rendered as placeholders inside the block.

        with collect() as missing:
            text = backend.generate_input(physics, variant, params)
        # missing: the problem values the template leaves to the agent, by name
    """
    missing = Missing()
    token = _MISSING.set(missing)
    try:
        yield missing
    finally:
        _MISSING.reset(token)


_PY_TOKEN = re.compile(r"\bSET_([A-Za-z_]\w*)")
_ANGLE_TOKEN = re.compile(r"<([A-Za-z_][\w.-]*)>")
_XML_TAG = re.compile(r"<(/?)([A-Za-z_][\w.:-]*)((?:\s+[^<>]*?)?)(/?)>")


def placeholders_in(text: str, fmt: str | None = None) -> list[str]:
    """The placeholder names still present in a template text, in order of first appearance.

    fmt "python" (also C++): SET_<name> tokens; "yaml" or "deck": <name> tokens outside '#' comments; "xml": <name>
    elements that carry no attribute and are never closed (a placeholder in element text). fmt None guesses the
    format from the text (an XML declaration or febio_spec root -> xml, a SET_ token -> python, otherwise yaml).
    """
    if fmt is None:
        head = text.lstrip()[:200]
        fmt = "xml" if head.startswith("<?xml") or "<febio_spec" in head else (
            "python" if _PY_TOKEN.search(text) else "yaml")
    names: list[str] = []
    if fmt in ("python", "cpp", PYTHON):
        names = _PY_TOKEN.findall(text)
    elif fmt in ("yaml", "deck", MARKUP):
        for line in text.splitlines():
            names += _ANGLE_TOKEN.findall(line.split("#", 1)[0])
    elif fmt == "xml":
        body = re.sub(r"<!--.*?-->", "", text, flags=re.S)
        opened: dict[str, int] = {}
        order: list[str] = []
        for close, tag, attrs, selfclose in _XML_TAG.findall(body):
            if selfclose or tag.startswith(("?", "!")):
                continue
            if close:
                opened[tag] = opened.get(tag, 0) - 1
            elif not attrs.strip():
                opened[tag] = opened.get(tag, 0) + 1
                order.append(tag)
            else:
                opened[tag] = opened.get(tag, 0) + 1
        names = [t for t in order if opened.get(t, 0) > 0]
    else:
        raise ValueError(f"unknown template format {fmt!r}")
    return list(dict.fromkeys(names))
