"""Write a 4C input deck from the sections YOU composed, checked against the installed 4C's
own grammar (`4C -p`).

STRUCTURE ONLY. `build_deck(sections, binary=...)` takes your deck as a dict (or a list of
[name, content] pairs, or JSON text) in 4C's own structure -- section name -> its content,
exactly the keys and values you chose -- and returns it as 4C YAML. It adds nothing to it
except one first-line comment naming this writer and the grammar version it checked against.
It never adds a section, condition, material, function, key or value; what your deck lacks
stays lacking, and what the grammar requires and you did not give is an error that names it.

Checked, every defect in one pass (`DeckError.defects`), nothing returned when any is found:
  * section names against the binary's grammar (the closest grammar names by spelling);
  * every key and value inside a section: unknown keys, missing required keys, types as 4C's
    own reader takes them (a double: an unquoted number, an int also; an int: an unquoted
    integer; a bool: true/false, 1/0; an enum: one of its choices, case-sensitive; vectors of
    their size), and the sections the grammar marks required;
  * a section given twice;
  * condition entries: ONOFF, VAL and FUNCT with exactly NUMDOF entries, a nonzero FUNCT id
    with its FUNCT<n> section, an E id that the topology section of the condition's kind
    defines;
  * your own mesh tables when you give them: element lines (type, cell, node count, keywords,
    nodes that NODE COORDS defines, MAT ids that MATERIALS defines) and topology lines (the
    entry word of the section, nodes that NODE COORDS defines);
  * `**` inside a symbolic function (4C's expression syntax writes powers with `^`).

Usage, in any script:
    from openpaso_fourc_deck import build_deck, DeckError
    text = build_deck(sections)
    Path(<your deck file>).write_text(text)
The 4C executable is the one the participant contracts run: config.json "fourc_bin" in the folder
the script runs in (env FOURC_BIN where config.json states none), its library directory config.json
"fourc_ld" (env FOURC_LD); else `4C` on PATH; binary=<path> and ld=<directory> name others.

A BOX MESH WITH NAMED SETS, optionally. `box_mesh(bounds, counts, element)` makes a box of the
cell YOUR element names, in 4C's node order: QUAD4 (degree 1) or QUAD9 (degree 2) on a 2-D box,
HEX8 (degree 1) or HEX27 (degree 2) on a 3-D box, from YOUR bounds, cell counts and element
choice (element section, type, cell and every keyword with its value), and names the box's sets
by geometry: each set is named by the box sides it lies on, `xmin`, `xmax`, `ymin`, ... joined
with `_` for an edge or a corner (`xmin_ymax`, `xmax_ymin_zmin`), and `domain` for the whole
box; a set holds every node on it, a degree-2 cell's mid-edge, mid-face and centre nodes
included. In 2-D the sides are lines and their meeting points are points; in 3-D the sides are
surfaces, two sides meet in a line and three in a point; `domain` is a surface in 2-D and a
volume in 3-D. `point_sets=[<line>, ...]` adds one point set per node of each of those
lines, named `<line>#1`, `<line>#2`, ... in order of increasing coordinate along the line
(in 3-D also of a side: its every node, every layer included, in the grid's order, x fastest);
`mesh.point_sets_of(<name>)` lists them with their coordinates. Then
    text = build_deck(sections, mesh=mesh, binary=...)
writes the mesh's NODE COORDS, element section and topology sections after your sections,
and in a condition entry `E: "<set name>"` stands for that set: it is replaced by a design
id, and the topology section of the condition's kind gets that set's nodes. Only sets your
conditions name get ids (`assign_set_ids(sections, mesh)` returns them); a set of another
kind than the condition is refused. In a Dirichlet condition of a nodal family (plain,
thermo, transport, ALE, poro) or in a point condition, one E may name several sets of one
kind, as a list (`E: ["xmin", "ymin"]`) or joined by ',', '+' or spaces: one design entity
holds all their nodes (a Dirichlet value or a point load acts on each of them, a point
coupling couples them all together). Any other condition takes one set per entry. The mesh
adds nodes, elements and named sets only.

A PARTNER'S INTERFACE DATA ON A 2-D BOX'S LINE, as 4C conditions: `interface_entries(mesh,
line, role, data, keep)` returns {section: [entries]}, one entry per node of the line naming
its point set `<line>#k`: role "dirichlet" a point Dirichlet condition, VAL data(x, y) at the
node; role "neumann" a point Neumann condition, VAL the node's consistent load, the integral
over the line's cells of the density data(x, y) times the node's shape function. It is the
coupling's data transfer onto the mesh; the deck's problem stays the caller's.

The grammar is read once per binary and cached under $XDG_CACHE_HOME/openpaso/fourc-grammar
(default ~/.cache/...). Standard library only, apart from PyYAML to read the grammar dump the
first time (the cached copy needs none).
"""
from __future__ import annotations

import difflib
import hashlib
import itertools
import json
import math
import numbers
import os
import re
import shutil
import subprocess
from pathlib import Path

__all__ = ["BoxMesh", "DeckError", "Grammar", "PlainScalar", "WRITER", "assign_set_ids",
           "box_mesh", "build_deck", "check_deck", "interface_entries", "load_grammar", "read_deck"]

WRITER = "openPASO 4C deck serializer"


class DeckError(ValueError):
    """The deck was not written. `defects` names every defect found, one sentence each."""

    def __init__(self, defects):
        self.defects = [str(d) for d in defects]
        super().__init__("\n".join(self.defects) or "no defect named")


class PlainScalar(str):
    """An unquoted YAML scalar read from deck text (yes/no/on/off), kept unquoted on writing:
    4C's reader takes it as a bool where the grammar wants one and as text elsewhere."""


# ── the grammar ───────────────────────────────────────────────────────────────

_MEMO: dict = {}

_KIND_WORDS = {"POINT": "point", "NODE": "point", "LINE": "line", "SURF": "surface",
               "SURFACE": "surface", "VOL": "volume", "VOLUME": "volume"}
# section, the entry words 4C's topology reader takes in it (4C_io_input_file_utils.cpp)
_TOPOLOGY = {"point": ("DNODE-NODE TOPOLOGY", ("DNODE",)),
             "line": ("DLINE-NODE TOPOLOGY", ("DLINE",)),
             "surface": ("DSURF-NODE TOPOLOGY", ("DSURF", "DSURFACE")),
             "volume": ("DVOL-NODE TOPOLOGY", ("DVOL", "DVOLUME"))}
# the entry word written for each kind (the forms the regression decks use)
_ENTRY_WORD = {"point": "DNODE", "line": "DLINE", "surface": "DSURFACE", "volume": "DVOL"}
# 4C's own box-face entries for a <DISCRETIZATION> DOMAIN mesh: CORNER/EDGE/SIDE/VOLUME
_BOX_FORMS = {"point": "CORNER", "line": "EDGE", "surface": "SIDE", "volume": "VOLUME"}


def _kind_of(section: str):
    """The design-entity kind a condition section acts on, from its name."""
    toks = [t for t in re.split(r"[ /]", section) if t]
    if toks and toks[0] == "DESIGN":
        for t in toks[1:]:
            if t in _KIND_WORDS:
                return _KIND_WORDS[t]
    kinds = [_KIND_WORDS[t] for t in toks if t in _KIND_WORDS]
    return kinds[-1] if kinds else None


def _declares_condition_id(spec) -> bool:
    """True when a list item spec carries the condition id `E` (a condition section)."""
    stack = [spec]
    while stack:
        s = stack.pop()
        if isinstance(s, dict):
            if s.get("name") == "E" and "ID of the condition" in str(s.get("description", "")):
                return True
            if s.get("type") in ("all_of", "one_of"):
                stack.extend(s.get("specs") or [])
        elif isinstance(s, list):
            stack.extend(s)
    return False


class Grammar:
    """The installed binary's grammar, as `4C -p` prints it."""

    def __init__(self, data: dict):
        meta = data.get("metadata") or {}
        self.version = str(meta.get("version") or "")
        self.commit = str(meta.get("commit_hash") or "")
        self.description_section = str(meta.get("description_section_name") or "TITLE")
        specs = (data.get("sections") or {}).get("specs") or []
        self.sections = {s["name"]: s for s in specs if isinstance(s, dict) and s.get("name")}
        self.patterns = []
        for name in self.sections:
            if "<n>" in name:
                pre, post = name.split("<n>", 1)
                self.patterns.append((re.compile("^" + re.escape(pre) + r"[1-9][0-9]*"
                                                 + re.escape(post) + "$"), name))
        self.refs = {str(k): v for k, v in (data.get("$references") or {}).items()}
        self.legacy = set(data.get("legacy_string_sections") or [])
        self.elements: dict = {}
        for etype, cells in (data.get("legacy_element_specs") or {}).items():
            self.elements[etype] = {c["cell_type"]: (c.get("spec") or {})
                                    for c in cells or [] if isinstance(c, dict)}
        self.cell_nodes = {k: int((v or {}).get("number_of_nodes", 0))
                           for k, v in (data.get("cell_types") or {}).items()}
        self.condition_kind = {n: _kind_of(n) for n, s in self.sections.items()
                               if s.get("type") == "list" and _declares_condition_id(s.get("spec"))}

    def section_spec(self, name: str):
        if name in self.sections:
            return self.sections[name]
        for rx, pname in self.patterns:
            if rx.match(name):
                return self.sections[pname]
        return None

    def section_names(self) -> list:
        return sorted(set(self.sections) | self.legacy | {self.description_section})


def _cache_dir(cache_dir=None) -> Path:
    if cache_dir:
        return Path(cache_dir)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "openpaso" / "fourc-grammar"


def _config_datum(key: str):
    """config.json's `key` in the folder the script runs in, OPENPASO_CONFIG_JSON's keys over it (as the participant
    contracts read their config); None where neither states it as text."""
    cfg: dict = {}
    for read in (lambda: json.loads(Path("config.json").read_text()),
                 lambda: json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}")):
        try:
            got = read()
        except (OSError, ValueError, TypeError):
            continue
        if isinstance(got, dict):
            cfg.update(got)
    v = cfg.get(key)
    return v.strip() if isinstance(v, str) and v.strip() else None


def _named_binary(binary):
    """(the path to try, where it was named): `binary`, else config.json "fourc_bin", else env FOURC_BIN -- the one
    datum the participant contracts run 4C from -- else `4C` on PATH."""
    if binary:
        return str(binary), f"at {binary}"
    if _config_datum("fourc_bin"):
        return _config_datum("fourc_bin"), f'at config.json "fourc_bin" {_config_datum("fourc_bin")!r}'
    if os.environ.get("FOURC_BIN"):
        return os.environ["FOURC_BIN"], f"at env FOURC_BIN {os.environ['FOURC_BIN']!r}"
    return shutil.which("4C"), "on PATH"


def _resolve_binary(binary):
    cand = _named_binary(binary)[0]
    if not cand:
        return None
    p = Path(cand).expanduser()
    if not p.is_file():
        found = shutil.which(cand)
        p = Path(found) if found else p
    return p if p.is_file() else None


def _dump_grammar(exe: Path, ld) -> dict:
    env = dict(os.environ)
    if ld:
        env["LD_LIBRARY_PATH"] = str(ld) + (os.pathsep + env["LD_LIBRARY_PATH"]
                                           if env.get("LD_LIBRARY_PATH") else "")
    env.pop("DISPLAY", None)
    try:
        # IN THE SERVER, `4C -p` RUNS IN openPASO's SANDBOX (core.sandbox, security rule 1): the executable and its
        # library path can come from a config.json the model wrote. In a participant, which runs inside the sandbox
        # already (OPENPASO_IN_SANDBOX), or where openPASO's core is not importable, it runs as it is.
        sandbox = None
        if os.environ.get("OPENPASO_IN_SANDBOX") != "1":
            try:
                from core import sandbox
            except ImportError:
                sandbox = None
        if sandbox is not None:
            import tempfile
            with tempfile.TemporaryDirectory(prefix="openpaso-grammar-") as wd:
                r = sandbox.run([str(exe), "-p"], capture_output=True, text=True, env=env, timeout=600,
                                stdin=subprocess.DEVNULL, work_dir=wd, solvers=("fourc",),
                                purpose="4C -p (its input grammar)")
        else:
            r = subprocess.run([str(exe), "-p"], capture_output=True, text=True, env=env,
                               timeout=600, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        raise DeckError([f"`{exe.name} -p` could not run ({type(e).__name__}: {e}); the deck "
                         f"is checked against the grammar it prints"]) from None
    out = r.stdout or ""
    start = out.find("metadata:")
    if r.returncode != 0 or start < 0:
        tail = ((r.stderr or "") + out)[-400:].strip()
        raise DeckError([f"`{exe.name} -p` printed no grammar (exit {r.returncode}): {tail} -- "
                         f"when a shared library is missing, pass ld=<the 4C dependency "
                         f"library directory>"])
    try:
        import yaml
    except ImportError:
        raise DeckError(["this interpreter has no PyYAML to read the grammar `4C -p` prints, "
                         "and no cached copy exists yet; build one deck from an interpreter "
                         "that has PyYAML once, and the cached grammar serves every later "
                         "call"]) from None
    data = yaml.load(out[start:], Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    if not isinstance(data, dict) or "sections" not in data:
        raise DeckError([f"`{exe.name} -p` printed something that is not a grammar dump"])
    return data


def load_grammar(binary=None, ld=None, cache_dir=None) -> Grammar:
    """The grammar of the 4C executable `binary` (else config.json "fourc_bin", else env FOURC_BIN,
    else `4C` on PATH; its library directory `ld`, else config.json "fourc_ld", else env
    FOURC_LD), read once and cached per executable (path, size and modification time)."""
    exe = _resolve_binary(binary)
    if exe is None:
        raise DeckError([f"no 4C executable found {_named_binary(binary)[1]}: the 4C binary is config.json "
                         f"\"fourc_bin\" (env FOURC_BIN where config.json states none; discover(query='list') "
                         f"prints it on this install), or pass binary=<path of the 4C executable>; a deck is "
                         f"not written unchecked"])
    if ld is None:
        ld = _config_datum("fourc_ld") or os.environ.get("FOURC_LD") or None
    real = exe.resolve()
    st = real.stat()
    key = hashlib.sha256(f"{real}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:20]
    cache = _cache_dir(cache_dir) / f"{key}.json"
    if str(cache) in _MEMO:
        return _MEMO[str(cache)]
    data = None
    if cache.is_file():
        try:
            data = json.loads(cache.read_text())
        except (OSError, ValueError):
            data = None
    if data is None:
        data = _dump_grammar(real, ld)
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(cache)
        except OSError:
            pass
    g = Grammar(data)
    _MEMO[str(cache)] = g
    return g


# ── reading the caller's sections ─────────────────────────────────────────────

class _PairsDict(dict):
    pairs: list = []


def _as_pairs(sections):
    """(list of (section name, content), defects) from a dict, a list of pairs or JSON text."""
    if isinstance(sections, bytes):
        sections = sections.decode()
    if isinstance(sections, str):
        nested_dups: list = []

        def hook(pairs):
            seen = set()
            for k, _ in pairs:
                if k in seen:
                    nested_dups.append(k)
                seen.add(k)
            d = _PairsDict(pairs)
            d.pairs = list(pairs)
            return d
        try:
            obj = json.loads(sections, object_pairs_hook=hook)
        except json.JSONDecodeError as e:
            return [], [f"the sections are not valid JSON: {e}"]
        if not isinstance(obj, _PairsDict):
            return [], ["the sections must be a JSON object: section name -> its content"]
        pairs = list(obj.pairs)
        top = {k for k, _ in pairs}
        defects = [f"key '{k}' is given twice inside one mapping; JSON keeps only the last"
                   for k in dict.fromkeys(nested_dups) if k not in top]
        return pairs, defects
    if isinstance(sections, dict):
        return list(sections.items()), []
    if isinstance(sections, (list, tuple)):
        pairs, defects = [], []
        for i, p in enumerate(sections, 1):
            if isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str):
                pairs.append((p[0], p[1]))
            else:
                defects.append(f"item {i} of the section list is not a [section name, content] pair")
        return pairs, defects
    return [], [f"the sections must be a mapping of section name -> content, got "
                f"{type(sections).__name__}"]


# ── checking values against the grammar ───────────────────────────────────────

_BOOL_TOKENS = {"true", "yes", "on", "1", "false", "no", "off", "0"}


def _show(v) -> str:
    if isinstance(v, PlainScalar):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (dict, list, tuple)):
        s = json.dumps(v, ensure_ascii=False, default=str)
        return s if len(s) <= 60 else s[:57] + "..."
    return repr(v)


def _what(v) -> str:
    if isinstance(v, dict):
        return "a mapping"
    if isinstance(v, (list, tuple)):
        return "a list"
    if v is None:
        return "null"
    return _show(v)


class _Check:
    def __init__(self, g: Grammar):
        self.g = g
        self.out: list = []

    def deref(self, spec):
        for _ in range(16):
            if isinstance(spec, dict) and "$ref" in spec:
                spec = self.g.refs.get(str(spec["$ref"])) or {}
            else:
                break
        return spec if isinstance(spec, dict) else {}

    # a value against a named or unnamed spec
    def value(self, v, spec, path, out):
        spec = self.deref(spec)
        t = spec.get("type")
        if v is None:
            if not spec.get("noneable") and t not in (None, "all_of", "one_of"):
                out.append(f"{path}: null is not allowed here")
            return
        if t == "group":
            if not isinstance(v, dict):
                out.append(f"{path}: expects a mapping of keys, got {_what(v)}")
                return
            self.mapping(v, spec.get("specs") or [], path, out)
        elif t == "list":
            if not isinstance(v, (list, tuple)):
                out.append(f"{path}: expects a list, got {_what(v)}")
                return
            item = self.deref(spec.get("spec") or {})
            for i, x in enumerate(v, 1):
                if item.get("type") in ("all_of", "one_of") or (item.get("type") == "group"
                                                               and not item.get("name")):
                    if not isinstance(x, dict):
                        out.append(f"{path}[{i}]: expects a mapping of keys, got {_what(x)}")
                    else:
                        self.mapping(x, [item], f"{path}[{i}]", out)
                else:
                    self.value(x, item, f"{path}[{i}]", out)
        elif t == "selection":
            choices = {c.get("name"): self.deref(c.get("spec") or {})
                       for c in spec.get("choices") or [] if isinstance(c, dict)}
            if isinstance(v, dict) and len(v) == 1 and next(iter(v)) in choices:
                k = next(iter(v))
                inner = v[k] if v[k] is not None else {}
                cs = choices[k]
                if cs.get("type") == "group":
                    if not isinstance(inner, dict):
                        out.append(f"{path}/{k}: expects a mapping of keys, got {_what(inner)}")
                    else:
                        self.mapping(inner, cs.get("specs") or [], f"{path}/{k}", out)
            elif not (isinstance(v, str) and v in choices):
                out.append(f"{path}: expects a mapping with exactly one of "
                           f"{', '.join(map(str, choices))} as its key, got {_what(v)}")
        elif t == "vector":
            if not isinstance(v, (list, tuple)):
                out.append(f"{path}: expects a list, got {_what(v)}")
                return
            size = spec.get("size")
            if isinstance(size, int) and len(v) != size:
                out.append(f"{path}: expects {size} entries, got {len(v)}")
            vt = spec.get("value_type") or {}
            for i, x in enumerate(v, 1):
                self.value(x, vt, f"{path}[{i}]", out)
            self.validator(v, spec, path, out)
        elif t == "map":
            if not isinstance(v, dict):
                out.append(f"{path}: expects a mapping, got {_what(v)}")
                return
            vt = spec.get("value_type") or {}
            for k, x in v.items():
                self.value(x, vt, f"{path}/{k}", out)
        elif t == "tuple":
            vts = spec.get("value_types") or []
            if not isinstance(v, (list, tuple)) or len(v) != len(vts):
                out.append(f"{path}: expects a list of {len(vts)} entries, got {_what(v)}")
                return
            for i, (x, vt) in enumerate(zip(v, vts), 1):
                self.value(x, vt, f"{path}[{i}]", out)
        elif t in ("all_of", "one_of"):
            if not isinstance(v, dict):
                out.append(f"{path}: expects a mapping of keys, got {_what(v)}")
                return
            self.mapping(v, [spec], path, out)
        else:
            self.scalar(v, spec, path, out)

    def scalar(self, v, spec, path, out):
        t = spec.get("type")
        if t == "int":
            # rapidyaml reads a quoted integer only when its text starts with 0 (probed: "01")
            if isinstance(v, str) and not isinstance(v, PlainScalar) and re.fullmatch(r"0[0-9]*", v):
                pass
            elif isinstance(v, bool) or not isinstance(v, int) or isinstance(v, PlainScalar):
                why = (" (4C reads an integer from digits only; a quoted number is text)"
                       if isinstance(v, str) else
                       " (4C reads an integer from digits only; this is a double)"
                       if isinstance(v, float) else "")
                out.append(f"{path}: expects an integer, got {_what(v)}{why}")
                return
        elif t == "double":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                why = " (4C refuses a quoted number for a double)" if isinstance(v, str) else ""
                out.append(f"{path}: expects a number, got {_what(v)}{why}")
                return
        elif t == "bool":
            ok = (isinstance(v, bool) or (isinstance(v, int) and v in (0, 1))
                  or (isinstance(v, PlainScalar) and v.lower() in _BOOL_TOKENS))
            if not ok:
                why = (" (4C refuses a quoted bool; give true or false unquoted)"
                       if isinstance(v, str) else "")
                out.append(f"{path}: expects true or false, got {_what(v)}{why}")
                return
        elif t in ("string", "path"):
            if isinstance(v, (dict, list, tuple)):
                out.append(f"{path}: expects a text value, got {_what(v)}")
                return
        elif t == "enum":
            choices = [str(c.get("name")) for c in spec.get("choices") or [] if isinstance(c, dict)]
            text = (str(v) if isinstance(v, str) or (isinstance(v, int) and not isinstance(v, bool))
                    else None)
            if text not in choices:
                case = [c for c in choices if text is not None and c.lower() == text.lower()]
                shown = ", ".join(choices[:40]) + (" ..." if len(choices) > 40 else "")
                out.append(f"{path}: {_what(v)} is not one of its choices"
                           + (f" (it differs from {case[0]} only in case; choices are "
                              f"case-sensitive)" if case else "") + f": {shown}")
                return
        else:
            return
        self.validator(v, spec, path, out)

    def validator(self, v, spec, path, out):
        val = spec.get("validator") or {}
        if "range" in val:
            self.range(v, val["range"], path, out)
        if "pattern" in val and isinstance(v, str):
            pat = (val["pattern"] or {}).get("pattern") if isinstance(val["pattern"], dict) else val["pattern"]
            if pat and not re.search(str(pat), v):
                out.append(f"{path}: {_show(v)} does not match the pattern {pat}")
        if "all_elements" in val and isinstance(v, (list, tuple)):
            ae = val["all_elements"] or {}
            for i, x in enumerate(v, 1):
                if "range" in ae:
                    self.range(x, ae["range"], f"{path}[{i}]", out)

    @staticmethod
    def range(v, r, path, out):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not isinstance(r, dict):
            return
        lo, hi = r.get("minimum"), r.get("maximum")
        lo_x, hi_x = r.get("minimum_exclusive"), r.get("maximum_exclusive")
        bad = ((lo is not None and (v < lo or (lo_x and v == lo)))
               or (hi is not None and (v > hi or (hi_x and v == hi))))
        if bad:
            out.append(f"{path}: {v!r} is outside its range "
                       f"{'(' if lo_x else '['}{lo}, {hi}{')' if hi_x else ']'}")

    # a mapping against the specs that apply to it
    def mapping(self, d: dict, specs: list, path: str, out: list):
        consumed, known, spare = set(), set(), set()
        for s in specs:
            consumed |= self.apply(d, s, path, out, known, spare)
        for k in d:
            if k in consumed:
                continue
            if k in spare:
                out.append(f"{path}: key '{k}' cannot stand beside the keys given with it "
                           f"(it belongs to another alternative of this entry)")
                continue
            close = difflib.get_close_matches(str(k), sorted(known), n=3, cutoff=0.6)
            out.append(f"{path}: unknown key '{k}'"
                       + (f"; closest known: {', '.join(close)}" if close else
                          f"; known keys: {', '.join(sorted(known)[:40])}" if known else ""))

    def apply(self, d, s, path, out, known, spare) -> set:
        s = self.deref(s)
        t, name = s.get("type"), s.get("name")
        if name:
            known.add(name)
            if name in d:
                self.value(d[name], s, f"{path}/{name}", out)
                return {name}
            if s.get("required"):
                out.append(f"{path}: missing required key '{name}'")
            return set()
        if t == "all_of":
            got = set()
            for sub in s.get("specs") or []:
                got |= self.apply(d, sub, path, out, known, spare)
            return got
        if t == "one_of":
            best, scores, keysets = None, [], []
            for alt in s.get("specs") or []:
                tmp_out, tmp_known, tmp_spare = [], set(), set()
                got = self.apply(d, alt, path, tmp_out, tmp_known, tmp_spare)
                hits = sum(1 for k in d if k in tmp_known)
                score = (-hits, len(tmp_out))
                scores.append(score)
                keysets.append(tmp_known)
                if best is None or score < best[0]:
                    best = (score, tmp_out, got, tmp_spare)
                spare |= tmp_known
            if best is None:
                return set()
            # THE ENTRY'S KEYS SINGLE OUT NO FORM (measured): where more than one form fits its
            # keys best, none was chosen, and the first of them is no answer: 'MATERIALS[1]: missing required key
            # 'MAT_LinElast1DGrowth'' (an elasticity material) was said of five scalar-transport entries. The refusal
            # names the entry's keys and the forms' shape, and no form.
            if len(scores) > 1 and scores.count(best[0]) > 1 and isinstance(d, dict):
                common = set.intersection(*keysets) if keysets else set()
                own = [len(ks - common) == 1 for ks in keysets]
                shape = ("{" + ", ".join(f'"{k}": <...>' for k in sorted(common))
                         + (", " if common else "") + '"<the name of one form>": {<that form\'s keys>}}'
                         if common and all(own) else "the keys of one of them")
                out.append(f"{path}: its keys ({', '.join(map(str, d))}) single out none of the {len(scores)} forms "
                           f"this entry takes: each is {shape}; the grammar (`4C -p`) names each form with its keys")
                return set(d)
            out.extend(best[1])
            spare |= best[3]
            return best[2]
        return set()


# ── cross references: conditions, topology, mesh tables ───────────────────────

def _is_int(tok: str) -> bool:
    return bool(re.fullmatch(r"[-+]?[0-9]+", tok))


def _is_num(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def _ids(ids) -> str:
    ids = sorted(ids)
    return ", ".join(map(str, ids[:12])) + (f" ... ({len(ids)} ids)" if len(ids) > 12 else "")


def _element_params(spec, chk: _Check):
    """The named keyword specs of an element line, or None when the line's grammar is not a
    flat list of keywords (then the keywords are not judged)."""
    spec = chk.deref(spec)
    if spec.get("name"):
        return [spec]
    if spec.get("type") != "all_of":
        return None
    out = []
    for sub in spec.get("specs") or []:
        got = _element_params(sub, chk)
        if got is None:
            return None
        out.extend(got)
    return out


def _token_ok(tok: str, spec: dict) -> bool:
    t = spec.get("type")
    if t == "int":
        return _is_int(tok)
    if t == "double":
        return _is_num(tok)
    if t == "bool":
        return tok.lower() in _BOOL_TOKENS
    if t == "enum":
        return tok in [str(c.get("name")) for c in spec.get("choices") or [] if isinstance(c, dict)]
    return True


def _check_element_line(line, sec, i, g, chk, node_ids, mat_ids, out):
    toks = str(line).split()
    if len(toks) < 3 or not _is_int(toks[0]):
        out.append(f"{sec} line {i}: {_show(line)} is not '<id> <TYPE> <CELL> <node ids> <keywords>'")
        return
    where = f"{sec}, element {toks[0]}"
    etype, cell = toks[1], toks[2]
    cells = g.elements.get(etype)
    if cells is None:
        close = difflib.get_close_matches(etype, sorted(g.elements), n=3, cutoff=0.6)
        out.append(f"{where}: element type {etype} is not in the binary's grammar"
                   + (f"; closest known: {', '.join(close)}" if close else ""))
        return
    if cell not in cells:
        out.append(f"{where}: {etype} does not take cell type {cell}; it takes {', '.join(cells)}")
        return
    n = g.cell_nodes.get(cell, 0)
    rest = toks[3:]
    lead = 0
    while lead < len(rest) and _is_int(rest[lead]):
        lead += 1
    if n and lead < n:
        out.append(f"{where}: {cell} takes {n} nodes; the line gives {lead} node ids")
        return
    nodes = [int(x) for x in rest[:n]]
    if node_ids is not None:
        missing = [x for x in nodes if x not in node_ids]
        if missing:
            out.append(f"{where}: node {missing[0]} is not in NODE COORDS"
                       + (f" ({len(missing)} of its nodes are not)" if len(missing) > 1 else ""))
    params = _element_params(cells[cell], chk)
    if params is None:
        return
    by_name = {p["name"]: chk.deref(p) for p in params}
    seen, j, words = set(), 0, rest[n:]
    while j < len(words):
        key = words[j]
        p = by_name.get(key)
        if p is None:
            out.append(f"{where}: keyword '{key}' is not one {etype} {cell} takes; its keywords "
                       f"are {', '.join(by_name)}")
            return
        j += 1
        t = p.get("type")
        if t == "vector":
            cnt = p.get("size") if isinstance(p.get("size"), int) else None
            if cnt is None:
                return                      # a vector of open length: the rest is not judged
            vt = p.get("value_type") or {}
        else:
            cnt, vt = 1, p
        vals = words[j:j + cnt]
        if len(vals) < cnt or not all(_token_ok(v, vt) for v in vals):
            out.append(f"{where}: {key} takes {cnt} {vt.get('type', 'value')} value(s); "
                       f"the line gives {' '.join(vals) or 'none'}")
            return
        j += cnt
        seen.add(key)
        if key == "MAT" and mat_ids is not None and _is_int(vals[0]) and int(vals[0]) not in mat_ids:
            out.append(f"{where}: MAT {vals[0]} is not a MATERIALS entry"
                       + (f" (the deck defines MAT {_ids(mat_ids)})" if mat_ids else ""))
    for name, p in by_name.items():
        if p.get("required") and name not in seen:
            out.append(f"{where}: missing required keyword {name}")


def _function_strings(v, path):
    if isinstance(v, dict):
        for k, x in v.items():
            if k in ("SYMBOLIC_FUNCTION_OF_SPACE_TIME", "SYMBOLIC_FUNCTION_OF_TIME",
                     "DESCRIPTION") and isinstance(x, str):
                yield f"{path}/{k}", x
            else:
                yield from _function_strings(x, f"{path}/{k}")
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v, 1):
            yield from _function_strings(x, f"{path}[{i}]")


def _cross_checks(first: dict, g: Grammar, chk: _Check, out: list, notes=None):
    node_ids = None
    if isinstance(first.get("NODE COORDS"), (list, tuple)):
        node_ids = set()
        for i, line in enumerate(first["NODE COORDS"], 1):
            toks = str(line).split()
            if len(toks) < 2 or toks[0] not in ("NODE", "FNODE", "CP") or not _is_int(toks[1]):
                out.append(f"NODE COORDS line {i}: {_show(line)} is not "
                           f"'NODE <id> COORD <x> <y> <z>'")
                continue
            if len(toks) < 6 or toks[2] != "COORD" or not all(_is_num(x) for x in toks[3:6]):
                out.append(f"NODE COORDS line {i}: {_show(line)} needs COORD and three numbers")
            node_ids.add(int(toks[1]))
    mat_ids = None
    if isinstance(first.get("MATERIALS"), (list, tuple)):
        mat_ids = {e.get("MAT") for e in first["MATERIALS"] if isinstance(e, dict)}
    for sec, value in first.items():
        if sec in g.legacy and sec.endswith(" ELEMENTS") and isinstance(value, (list, tuple)):
            for i, line in enumerate(value, 1):
                _check_element_line(line, sec, i, g, chk, node_ids, mat_ids, out)
    defined = {k: set() for k in _TOPOLOGY}
    for kind, (sec, words) in _TOPOLOGY.items():
        if not isinstance(first.get(sec), (list, tuple)):
            continue
        for i, line in enumerate(first[sec], 1):
            toks = str(line).split()
            if toks and toks[0] == "NODE":
                if len(toks) != 4 or not _is_int(toks[1]) or not _is_int(toks[3]):
                    out.append(f"{sec} line {i}: {_show(line)} is not "
                               f"'NODE <node id> {words[-1]} <id>'")
                    continue
                if toks[2] not in words:
                    out.append(f"{sec} line {i}: {_show(line)}: the entry word is {toks[2]}, "
                               f"and {sec} takes {' or '.join(words)}")
                if node_ids is not None and int(toks[1]) not in node_ids and notes is not None:
                    notes.append(f"{sec} line {i}: node {toks[1]} is not in NODE COORDS; 4C skips "
                                 f"such an entry without a word, so its set reaches fewer nodes "
                                 f"than the lines list")
                defined[kind].add(int(toks[3]))
            elif toks and toks[0] == _BOX_FORMS[kind] and _is_int(toks[-1]):
                defined[kind].add(int(toks[-1]))
            else:
                out.append(f"{sec} line {i}: {_show(line)} is not a topology entry "
                           f"('NODE <node id> {words[-1]} <id>')")
    external = any(str(n).endswith(" GEOMETRY") for n in first)
    for sec, value in first.items():
        if sec not in g.condition_kind or not isinstance(value, (list, tuple)):
            continue
        kind = g.condition_kind[sec]
        for i, e in enumerate(value, 1):
            if not isinstance(e, dict):
                continue
            where = f"{sec}[{i}]"
            nd = e.get("NUMDOF")
            if isinstance(nd, int) and not isinstance(nd, bool):
                for key in ("ONOFF", "VAL", "FUNCT"):
                    vec = e.get(key)
                    if isinstance(vec, (list, tuple)) and len(vec) != nd:
                        out.append(f"{where}: {key} has {len(vec)} entries and NUMDOF is {nd}; "
                                   f"4C refuses a vector whose length is not NUMDOF")
            fv, on = e.get("FUNCT"), e.get("ONOFF")
            if isinstance(fv, (list, tuple)):
                for k, f in enumerate(fv):
                    active = not isinstance(on, (list, tuple)) or (k < len(on) and on[k] == 1)
                    if (active and isinstance(f, int) and not isinstance(f, bool) and f > 0
                            and f"FUNCT{f}" not in first):
                        out.append(f"{where}: FUNCT {f} is used on an active dof and the deck has "
                                   f"no FUNCT{f} section (4C stops: function not available)")
            if e.get("NODE_SET_NAME") is not None or e.get("ENTITY_TYPE") not in (None, "legacy_id"):
                continue
            E = e.get("E")
            if kind is None or external or not isinstance(E, int) or isinstance(E, bool):
                continue
            if E not in defined[kind]:
                tsec = _TOPOLOGY[kind][0]
                out.append(f"{where}: E {E} names a design {kind} that {tsec} does not define"
                           + (f" (it defines {_ids(defined[kind])})" if defined[kind]
                              else f" (the deck has no {tsec} lines)"))
    for sec, value in first.items():
        if sec.startswith("FUNCT"):
            for path, text in _function_strings(value, sec):
                if "**" in text:
                    out.append(f"{path}: '**' is not a power in 4C's function syntax; "
                               f"write powers with '^'")


def check_deck(sections, grammar: Grammar, notes: list | None = None) -> list:
    """Every defect of the caller's sections against `grammar`, one sentence each; [] when none.
    Observations that do not stop 4C (and so do not stop the build) go to `notes` when given."""
    pairs, out = _as_pairs(sections)
    counts: dict = {}
    for name, _ in pairs:
        counts[name] = counts.get(name, 0) + 1
    for name, n in counts.items():
        if n > 1:
            out.append(f"section '{name}' is given {'twice' if n == 2 else f'{n} times'}; 4C "
                       f"refuses a section defined more than once")
    first: dict = {}
    for name, value in pairs:
        first.setdefault(name, value)
    chk = _Check(grammar)
    for name, value in first.items():
        if not isinstance(name, str) or not name:
            out.append(f"a section name must be text, got {_show(name)}")
            continue
        if name == grammar.description_section:
            continue                     # free text; 4C does not read its content
        if name in grammar.legacy:
            if not (isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value)):
                out.append(f"{name}: expects a list of text lines")
            continue
        spec = grammar.section_spec(name)
        if spec is None:
            close = difflib.get_close_matches(name, grammar.section_names(), n=5, cutoff=0.6)
            out.append(f"unknown section '{name}': the installed 4C's grammar has no such section"
                       + (f"; closest by spelling: {', '.join(close)}" if close else ""))
            continue
        chk.value(value, spec, name, out)
    for name, spec in grammar.sections.items():
        if spec.get("required") and name not in first:
            out.append(f"the grammar requires section '{name}', and the deck does not give it")
    _cross_checks(first, grammar, chk, out, notes)
    return out


# ── writing ───────────────────────────────────────────────────────────────────

_PLAIN_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_ ./<>()+\-]*")


def _key(k) -> str:
    k = str(k)
    return k if _PLAIN_KEY.fullmatch(k) and not k.endswith(" ") else json.dumps(k, ensure_ascii=False)


def _float(x: float) -> str:
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    r = repr(x)
    if "e" in r:
        mant, exp = r.split("e")
        if "." not in mant:
            r = f"{mant}.0e{exp}"
    return r


def _scalar(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, PlainScalar):
        return str(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return _float(v)
    return json.dumps(str(v), ensure_ascii=False)


def _flat(v) -> bool:
    return not isinstance(v, (dict, list, tuple)) or (
        isinstance(v, (list, tuple)) and all(_flat(x) and not isinstance(x, dict) for x in v))


def _flow(v) -> str:
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_flow(x) for x in v) + "]"
    return _scalar(v)


def _emit_mapping(d: dict, indent: int) -> list:
    lines = []
    for k, v in d.items():
        lines.extend(_emit_entry(_key(k), v, indent, top=False))
    return lines


def _emit_sequence(seq, indent: int) -> list:
    pad, lines = " " * indent, []
    for item in seq:
        if isinstance(item, dict):
            if not item:
                lines.append(f"{pad}- {{}}")
                continue
            sub = _emit_mapping(item, indent + 2)
            sub[0] = pad + "- " + sub[0][indent + 2:]
            lines.extend(sub)
        elif isinstance(item, (list, tuple)):
            if _flat(item):
                lines.append(f"{pad}- {_flow(item)}")
            else:
                lines.append(f"{pad}-")
                lines.extend(_emit_sequence(item, indent + 2))
        else:
            lines.append(f"{pad}- {_scalar(item)}")
    return lines


def _emit_entry(key: str, v, indent: int, top: bool) -> list:
    pad = " " * indent
    if isinstance(v, dict):
        return [f"{pad}{key}: {{}}"] if not v else [f"{pad}{key}:"] + _emit_mapping(v, indent + 2)
    if isinstance(v, (list, tuple)):
        if not v:
            return [f"{pad}{key}: []"]
        if not top and _flat(v):
            return [f"{pad}{key}: {_flow(v)}"]
        return [f"{pad}{key}:"] + _emit_sequence(v, indent + 2)
    return [f"{pad}{key}: {_scalar(v)}"]


def _emit(pairs, g: Grammar, origin: str = "the caller's sections") -> str:
    lines = [f"# written by the {WRITER} from {origin}; checked against the "
             f"grammar of 4C {g.version or '?'} ({g.commit[:12] or '?'})"]
    for name, value in pairs:
        lines.extend(_emit_entry(_key(name), value, 0, top=True))
    return "\n".join(lines) + "\n"


def build_deck(sections, binary=None, ld=None, grammar: Grammar | None = None,
               notes: list | None = None, mesh: "BoxMesh | None" = None) -> str:
    """Your sections as 4C YAML, checked against the installed 4C's grammar. Raises DeckError
    naming every defect; returns the text (it writes no file). Pass a list as `notes` to
    receive observations that do not stop 4C. With `mesh` (from box_mesh), the mesh's tables
    follow your sections and `E: "<set name>"` in a condition names one of its sets."""
    if mesh is not None:
        if not isinstance(mesh, BoxMesh):
            raise DeckError([f"mesh must be the BoxMesh that box_mesh(...) returns, passed whole; got "
                             f"{type(mesh).__name__}. build_deck writes its NODE COORDS, element lines and "
                             f"topology itself"])
        if not mesh.element:
            raise DeckError([_no_element_line(mesh)])
    g = grammar or load_grammar(binary, ld)
    pairs, defects = _as_pairs(sections)
    origin = "the caller's sections"
    if mesh is not None:
        pairs, mesh_defects = _with_mesh(pairs, mesh, g)
        defects = defects + mesh_defects
        origin = ("the caller's sections and an openPASO box mesh (nodes, elements and the "
                  "named sets the conditions reference)")
    else:
        defects = defects + _names_without_mesh(pairs, g)
    if not defects:
        defects = check_deck(pairs, g, notes)
        if mesh is not None:
            # THE ELEMENT LINES OF A BOX MESH ARE WRITTEN FROM ITS ELEMENT (measured: a side told to leave the element
            # section out of its sections then read "missing required keyword MAT" on the lines box_mesh wrote
            # from "params": {}): a defect of those lines names where their keywords go
            _sec = mesh.element["section"]
            defects = [x + (f" (the element lines of a box mesh are written from box_mesh's element: its keywords go in "
                            f"element={{..., \"params\": {{\"<KEYWORD>\": <value>, ...}}}})"
                            if x.startswith(f"{_sec}, element ") or x.startswith(f"{_sec} line ") else "")
                       for x in defects]
    if defects:
        raise DeckError(_by_kind(defects))
    return _emit(pairs, g, origin)


# ONE SENTENCE PER KIND OF DEFECT. A defect is "<place>: <what>"; one wrong form repeated over every entry gave one
# line per entry (measured: 1,140 lines of two kinds in a 207 KB console, 46 identical lines in another, sections given
# as YAML text and numbered E with a box mesh). A kind is the sentence with its place, its quoted values and its
# numbers set aside; a kind given more than once is named once, its first instance whole, with the count and the
# places of the others.
_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')
_NUMBER = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _by_kind(defects: list) -> list:
    groups: dict = {}
    for d in defects:
        place, sep, what = str(d).partition(": ")
        if not sep or len(place) > 120:
            place, what = "", str(d)
        key = _NUMBER.sub("#", _QUOTED.sub('"..."', what))
        groups.setdefault(key, []).append((place, str(d)))
    out = []
    for items in groups.values():
        first = items[0][1]
        if len(items) == 1:
            out.append(first)
            continue
        places = [pl for pl, _ in items[1:] if pl]
        shown = ", ".join(places[:6]) + (", ..." if len(places) > 6 else "")
        out.append(f"{first} -- the same kind of defect in {len(items) - 1} more place{'s' if len(items) > 2 else ''}"
                   + (f": {shown}" if shown else ""))
    return out


# ── the box mesh ──────────────────────────────────────────────────────────────

_AXES = "xyz"
_SET_KIND = {2: {1: "line", 2: "point", 0: "surface"}, 3: {1: "surface", 2: "line", 3: "point", 0: "volume"}}
_ONLY_CELLS = ("box_mesh makes QUAD4 (degree 1) or QUAD9 (degree 2) cells in 2-D and HEX8 (degree 1) or HEX27 "
               "(degree 2) cells in 3-D only")
# Each cell's nodes in 4C's own order, as their reference coordinates (r, s[, t]) in {-1, 0, 1}: 4C's
# eleNodeNumbering_quad9_nodes_reference and eleNodeNumbering_hex27_nodes_reference (4C's source tree, core/fem,
# general utils: 4C_fem_general_utils_local_connectivity_matrices.hpp:153-154 and 291-297), the order its shape
# functions follow (4C_fem_general_utils_fem_shapefunctions.hpp:198-237 hex27, 2087-2108 quad9). QUAD4 and HEX8 are
# their corners, the first 4 and 8 nodes.
_REF = {
    "QUAD9": ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (1, 0), (0, 1), (-1, 0), (0, 0)),
    "HEX27": ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
              (0, -1, -1), (1, 0, -1), (0, 1, -1), (-1, 0, -1), (-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0),
              (0, -1, 1), (1, 0, 1), (0, 1, 1), (-1, 0, 1), (0, 0, -1), (0, -1, 0), (1, 0, 0), (0, 1, 0),
              (-1, 0, 0), (0, 0, 1), (0, 0, 0)),
}
_REF["QUAD4"], _REF["HEX8"] = _REF["QUAD9"][:4], _REF["HEX27"][:8]
# the cell's (dimension, degree): the element's cell is the one datum box_mesh reads the degree from
_CELL_DIM_DEGREE = {"QUAD4": (2, 1), "QUAD9": (2, 2), "HEX8": (3, 1), "HEX27": (3, 2)}
_HOW = ("pass it whole to build_deck(sections, mesh=<this mesh>, binary=...), which writes NODE COORDS, the "
        "element lines and the topology of the sets your conditions name (E: \"<set name>\"); read it with "
        ".nodes (coordinates, node id = index + 1), .elements (node ids per element), .ids_of(<set>), "
        ".nodes_of(<set>), .point_sets_of(<line>), .node_id(i, j[, k]), .set_names(<kind>)")


class BoxMesh:
    """A structured box mesh with sets named by geometry, made by box_mesh(). Pass it whole to
    build_deck(sections, mesh=<it>); read it with:
      .nodes            [(x, y), ...] in 2-D, [(x, y, z), ...] in 3-D; node id = index + 1
      .elements         [(node ids of element 1), ...]; element id = index + 1
      .ids_of(set)      the node ids of a set, in order of increasing coordinate along it
      .nodes_of(set)    [(node id, coordinates), ...] of a set, same order
      .point_sets_of(line)   [(point set name, coordinates), ...] made by point_sets=[line]
      .node_id(i, j[, k])    the id of grid node (i, j[, k]): 1 + i + (p*nx+1)*(j + (p*ny+1)*k),
                        p the degree (QUAD4, HEX8: 1; QUAD9, HEX27: 2, whose grid holds the
                        mid-edge, mid-face and centre nodes on the half steps)
      .set_names(kind)  names of the sets of a kind: 'point', 'line', 'surface', 'volume'
      .n_nodes, .n_elements, .dim, .bounds, .counts, .cell, .degree
    A box with one cell layer in z numbers its z = z0 nodes exactly as the 2-D box of the same
    nx, ny and degree does; the node one grid layer above id n is n + (p*nx+1)*(p*ny+1)."""

    def __init__(self, dim, bounds, counts, element, coords, cells, sets, cell):
        self.dim, self.bounds, self.counts, self.element, self.cell = dim, bounds, counts, element, cell
        self.degree = _CELL_DIM_DEGREE[cell][1]
        self._coords, self._cells, self._sets = coords, cells, sets

    @property
    def n_nodes(self) -> int:
        return len(self._coords)

    @property
    def n_elements(self) -> int:
        return len(self._cells)

    @property
    def nodes(self) -> list:
        """[(x, y), ...] in 2-D, [(x, y, z), ...] in 3-D, in node-id order (id = index + 1)."""
        return [c[:self.dim] for c in self._coords]

    @property
    def elements(self) -> list:
        """[(node ids), ...] in element-id order (id = index + 1), in 4C's node order: QUAD4
        counter-clockwise; HEX8 the lower face counter-clockwise seen from above, then the same
        four nodes one layer up; QUAD9 the QUAD4 corners, the midpoints of the edges 1-2, 2-3,
        3-4, 4-1, the centre; HEX27 the HEX8 corners, the midpoints of the lower edges (as
        QUAD9's), of the four vertical edges (from corners 1, 2, 3, 4) and of the upper edges,
        the centres of the faces lower, y-low, x-high, y-high, x-low, upper, and the centre."""
        return [tuple(c) for c in self._cells]

    def node_id(self, i, j, k=0) -> int:
        """The id of grid node (i, j[, k]), counted from the low corner (degree p: p*n + 1 grid
        nodes along an axis of n cells)."""
        n = [self.degree * c for c in self.counts] + [0] * (3 - self.dim)
        if not (0 <= i <= n[0] and 0 <= j <= n[1] and 0 <= k <= n[2]):
            raise DeckError([f"grid node ({i}, {j}, {k}) is outside this box's {'x'.join(map(str, self.counts))} cells"
                             + (f" (degree {self.degree}: grid nodes 0 .. {', 0 .. '.join(map(str, n[:self.dim]))})"
                                if self.degree > 1 else "")])
        return 1 + i + (n[0] + 1) * (j + (n[1] + 1) * k)

    def set_names(self, kind: str | None = None) -> list:
        # A KIND OUTSIDE THE BOX'S OWN SET KINDS (_TOPOLOGY's: each has its topology section) IS REFUSED, as _set
        # refuses a set name it does not hold; a kind of them of which the box holds no set lists none. Measured on a
        # coupled run: set_names('all') returned [] with no error, a helper built on it found no side sets, and neither
        # 4C deck held an outer Dirichlet entry.
        if kind is not None and kind not in _TOPOLOGY:
            raise DeckError([f"'{kind}' is not a kind of set of this box; its kinds: {', '.join(_TOPOLOGY)}; "
                             f"set_names() with no kind lists every set"])
        return [n for n, (k, _) in self._sets.items() if kind is None or k == kind]

    def kind_of(self, name: str):
        s = self._sets.get(name)
        return s[0] if s else None

    def _set(self, name):
        if name not in self._sets:
            close = difflib.get_close_matches(str(name), [n for n in self._sets if "#" not in n], n=3, cutoff=0.5)
            raise DeckError([f"'{name}' is not a set of this box"
                             + (f"; closest: {', '.join(close)}" if close else "") + _side_words([name])
                             + f"; its sets: {', '.join(n for n in self._sets if '#' not in n)}"])
        return self._sets[name][1]

    def ids_of(self, name: str) -> list:
        """The node ids of a set, in order of increasing coordinate along it."""
        return list(self._set(name))

    def nodes_of(self, name: str) -> list:
        """[(node id, coordinates), ...] of a set; coordinates have the box's dimension."""
        return [(n, self._coords[n - 1][:self.dim]) for n in self._set(name)]

    def point_sets_of(self, line: str) -> list:
        """[(point set name, coordinates), ...]: the per-node point sets made along `line`."""
        out = [(n, self._coords[ids[0] - 1][:self.dim]) for n, (k, ids) in self._sets.items()
               if k == "point" and n.startswith(line + "#")]
        if not out:
            raise DeckError([f"no per-node point sets were made along '{line}'; make the mesh with "
                             f"box_mesh(..., point_sets=['{line}'])"])
        return sorted(out, key=lambda item: int(item[0].rsplit("#", 1)[1]))

    def tables(self) -> list:
        """[(section, lines), ...]: NODE COORDS and the element section."""
        e = self.element
        if not e:
            raise DeckError([_no_element_line(self)])
        tail = " ".join(f"{k} {_element_value(v)}" for k, v in (e.get("params") or {}).items())
        nodes = [f"NODE {i} COORD {_float(x)} {_float(y)} {_float(z)}"
                 for i, (x, y, z) in enumerate(self._coords, 1)]
        elems = [f"{i} {e['type']} {e['cell']} {' '.join(map(str, c))}" + (f" {tail}" if tail else "")
                 for i, c in enumerate(self._cells, 1)]
        return [("NODE COORDS", nodes), (e["section"], elems)]

    def __getitem__(self, key):
        raise TypeError(f"a BoxMesh is not a mapping or a list (mesh[{key!r}]): {_HOW}")

    def __iter__(self):
        raise TypeError(f"a BoxMesh is not iterable: {_HOW}")

    def __bool__(self):
        return True

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AttributeError(f"BoxMesh has no attribute {name!r}: {_HOW}")

    def __repr__(self):
        return (f"BoxMesh({self.dim}-D, {'x'.join(map(str, self.counts))} {self.cell} cells, {self.n_nodes} nodes; "
                f"sets {', '.join(n for n in self._sets if '#' not in n)}"
                + (f", per-node point sets along {', '.join(sorted({n.split('#')[0] for n in self._sets if '#' in n}))}"
                   if any('#' in n for n in self._sets) else "") + ")")


_SIDE_WORDS = {"left": "xmin", "right": "xmax", "bottom": "ymin", "top": "ymax"}


def _side_words(names) -> str:
    """A hint when a name is a side word rather than a set name of the box."""
    hits = [(n, _SIDE_WORDS[w]) for n in names for w in _SIDE_WORDS if str(n).lower().split("_")[0].split("#")[0] == w]
    return ("; " + ", ".join(f"the side called '{n}' is {s} in the box's names" for n, s in hits)) if hits else ""


def _no_element_line(mesh) -> str:
    cell = mesh.cell or ("QUAD4" if mesh.dim == 2 else "HEX8")
    return (f"this mesh was made without its element line, so build_deck cannot write the element section: "
            f"make it with box_mesh(..., element={{\"section\": \"<NAME> ELEMENTS\", \"type\": \"<ELEMENT TYPE>\", "
            f"\"cell\": \"{cell}\", \"params\": {{\"<KEYWORD>\": <value>, ...}}}}) -- the section, type and keywords "
            f"of your element, as the grammar names them")


def _element_value(v) -> str:
    if isinstance(v, (list, tuple)):
        return " ".join(_element_value(x) for x in v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return _float(v)
    return str(v)


def _number(v):
    return isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))


def _call(pairs, counts_txt, elem_txt):
    axes = ", ".join(f"{a}=({_float(float(lo))}, {_float(float(hi))})" for a, (lo, hi) in zip(_AXES, pairs))
    return f"box_mesh({axes}, counts={counts_txt}, element={elem_txt})"


def _read_bounds(bounds, x, y, z, dim_hint, counts_txt, elem_txt):
    """One (low, high) pair per axis from the forms a caller writes; DeckError when the numbers
    could mean two different boxes or no box."""
    if any(v is not None for v in (x, y, z)):
        given = [v for v in (x, y, z) if v is not None]
        if bounds is not None:
            raise DeckError(["give the box once: either bounds or x=, y= (and z=), not both"])
        if x is None or y is None or (z is None and len(given) == 3):
            raise DeckError(["give x=(<x0>, <x1>) and y=(<y0>, <y1>), and z=(<z0>, <z1>) for a 3-D box"])
        pairs = [x, y] + ([z] if z is not None else [])
    elif isinstance(bounds, dict):
        keys = [k.lower() for k in bounds]
        if sorted(keys) not in (["x", "y"], ["x", "y", "z"]):
            raise DeckError([f"bounds as a mapping takes keys x, y (and z): {{\"x\": (<x0>, <x1>), \"y\": (<y0>, <y1>)}}; "
                             f"got {', '.join(map(str, bounds))}"])
        low = {k.lower(): v for k, v in bounds.items()}
        pairs = [low[a] for a in _AXES[:len(keys)]]
    elif isinstance(bounds, (list, tuple)) and bounds and all(_number(v) for v in bounds):
        flat = [float(v) for v in bounds]
        if len(flat) not in (4, 6):
            raise DeckError([f"bounds holds {len(flat)} numbers; a box takes one (low, high) pair per axis: "
                             + _call([(0, 1)] * (dim_hint or 2), counts_txt, elem_txt).replace("0.0", "<low>").replace("1.0", "<high>")])
        d = len(flat) // 2
        corners = [(flat[a], flat[a + d]) for a in range(d)]          # (x0, y0, x1, y1)
        per_axis = [(flat[2 * a], flat[2 * a + 1]) for a in range(d)]  # (x0, x1, y0, y1)
        ok = [r for r in (corners, per_axis) if all(lo < hi for lo, hi in r)]
        if len(ok) == 2 and ok[0] != ok[1]:
            raise DeckError([f"bounds {tuple(bounds)} can mean two boxes: read as corners (x0, y0, ..., x1, y1, ...) "
                             f"it is {_call(corners, counts_txt, elem_txt)}; read as pairs (x0, x1, y0, y1, ...) it is "
                             f"{_call(per_axis, counts_txt, elem_txt)}. Call box_mesh with x=, y= (and z=) to say which"])
        if not ok:
            raise DeckError([f"bounds {tuple(bounds)} is no box: read as corners or as (low, high) pairs, some axis "
                             f"has its high value not above its low value"])
        pairs = ok[0]
    elif isinstance(bounds, (list, tuple)) and bounds and all(isinstance(v, (list, tuple)) for v in bounds):
        rows = [list(v) for v in bounds]
        if not all(_number(v) for r in rows for v in r):
            raise DeckError([f"bounds must hold numbers, got {_show(bounds)}"])
        shape = (len(rows), {len(r) for r in rows})
        if shape[1] == {2} and shape[0] in (2, 3):
            pairs = [tuple(r) for r in rows]                                # [[x0, x1], [y0, y1](, ...)]
            corners = list(zip(*rows)) if shape[0] == 2 else None           # [[x0, y0], [x1, y1]]
            pair_ok = all(lo < hi for lo, hi in pairs)
            corner_ok = corners is not None and all(lo < hi for lo, hi in corners)
            if pair_ok and corner_ok and [tuple(p) for p in pairs] != [tuple(c) for c in corners]:
                raise DeckError([f"bounds {_show(bounds)} can mean two boxes: as one (low, high) pair per axis it is "
                                 f"{_call(pairs, counts_txt, elem_txt)}; as two corner points it is "
                                 f"{_call(corners, counts_txt, elem_txt)}. Call box_mesh with x=, y= to say which"])
            if not pair_ok and corner_ok:
                pairs = corners
        elif shape[0] == 2 and shape[1] == {3}:
            pairs = list(zip(*rows))                                        # [[x0, y0, z0], [x1, y1, z1]]
        else:
            raise DeckError([f"bounds {_show(bounds)} is not one (low, high) pair per axis: "
                             + _call([(0, 1)] * (dim_hint or 2), counts_txt, elem_txt).replace("0.0", "<low>").replace("1.0", "<high>")])
    else:
        raise DeckError([f"bounds must give the box, one (low, high) pair per axis: "
                         + _call([(0, 1)] * (dim_hint or 2), counts_txt, elem_txt).replace("0.0", "<low>").replace("1.0", "<high>")])
    out = []
    for a, pr in zip(_AXES, pairs):
        if not isinstance(pr, (list, tuple)) or len(pr) != 2 or not all(_number(v) for v in pr):
            raise DeckError([f"the {a} bounds must be two finite numbers (low, high), got {_show(pr)}"])
        lo, hi = float(pr[0]), float(pr[1])
        if not lo < hi:
            raise DeckError([f"the {a} bounds: low {pr[0]!r} must be below high {pr[1]!r}"])
        out.append((lo, hi))
    if len(out) not in (2, 3):
        raise DeckError([f"a box has 2 or 3 axes; got {len(out)}"])
    return out


def box_mesh(bounds=None, counts=None, element=None, point_sets=(), *more, x=None, y=None, z=None,
             **other) -> BoxMesh:
    """A box of the cell YOUR element names -- QUAD4 or QUAD9 (2-D), HEX8 or HEX27 (3-D) -- from
    YOUR bounds, counts and element:

        box_mesh(x=(<x0>, <x1>), y=(<y0>, <y1>), counts=(<nx>, <ny>), element={...})            2-D
        box_mesh(x=(<x0>, <x1>), y=(<y0>, <y1>), z=(<z0>, <z1>), counts=(<nx>, <ny>, <nz>), element={...})

    bounds may also be given positionally as one (low, high) pair per axis, [[<x0>, <x1>],
    [<y0>, <y1>]], or as a mapping {"x": (...), "y": (...)}; a flat (<x0>, <y0>, <x1>, <y1>) or
    corner points are taken when the numbers can mean one box only, and refused with both
    readings spelled out when they could mean two. counts: cells per axis (whole numbers).
    element: {"section": "<NAME> ELEMENTS", "type": "<ELEMENT TYPE>", "cell": <the cell>,
    "params": {"<KEYWORD>": <value or list>, ...}} -- the element line's section, type and every
    keyword, as the grammar of your element names them (build_deck checks them); a bare cell name
    ("QUAD4") gives the geometry only, which build_deck refuses to write. The cell is the degree,
    the one datum box_mesh reads it from: QUAD4 and HEX8 are degree 1, QUAD9 and HEX27 degree 2
    (no other keyword names it). point_sets: names of box lines along which every node gets a
    point set of its own, <line>#1, <line>#2, ... in order of increasing coordinate; in 3-D also
    names of box sides, whose every node (every layer of a slab's side) gets one, in the grid's
    order (x fastest, then y, then z).
    Node id = 1 + i + (p*nx+1)*(j + (p*ny+1)*k) for grid node (i, j, k) counted from the low
    corner (x fastest), p the degree: at degree 2 the grid holds the mid-edge, mid-face and centre
    nodes on the half steps; element id = 1 + i + nx*(j + ny*k); each cell's nodes in 4C's order
    (BoxMesh.elements): counter-clockwise, HEX8 the lower face counter-clockwise seen from above,
    then the same four nodes one layer up, a degree-2 cell's corners first."""
    if more or other:                      # an argument box_mesh does not take: what it takes, and the degree's datum
        got = ([f"{len(more)} more positional argument{'s' if len(more) > 1 else ''}"] if more else []) + [
            f"'{k}'" for k in other]
        raise DeckError([f"box_mesh takes bounds, counts, element and point_sets (bounds also as x=, y=, z=), not "
                         f"{' and '.join(got)}: the element's cell names the degree (QUAD4, HEX8: degree 1; QUAD9, "
                         f"HEX27: degree 2); call it as box_mesh(x=(<x0>, <x1>), y=(<y0>, <y1>)[, z=(<z0>, <z1>)], "
                         f"counts=(<nx>, <ny>[, <nz>]), element={{\"section\": \"<NAME> ELEMENTS\", \"type\": "
                         f"\"<ELEMENT TYPE>\", \"cell\": <the cell>, \"params\": {{...}}}})"])
    if isinstance(element, str):
        elem_txt = (f'{{"section": "<NAME> ELEMENTS", "type": "<ELEMENT TYPE>", "cell": "{element}", '
                    f'"params": {{...}}}}')
    else:
        elem_txt = "{...}"
    counts_txt = str(tuple(counts)) if isinstance(counts, (list, tuple)) else "(<nx>, <ny>)"
    dim_hint = len(counts) if isinstance(counts, (list, tuple)) and len(counts) in (2, 3) else None
    lo_hi = _read_bounds(bounds, x, y, z, dim_hint, counts_txt, elem_txt)
    dim = len(lo_hi)
    defects = []
    if not isinstance(counts, (list, tuple)) or len(counts) != dim:
        raise DeckError([f"counts must give the cells along each of the box's {dim} axes, e.g. counts=("
                         + ", ".join(f"<n{a}>" for a in _AXES[:dim]) + f"); got {_show(counts)}"])
    n = []
    for a, c in zip(_AXES, counts):
        if isinstance(c, numbers.Integral) and not isinstance(c, bool) and c >= 1:
            n.append(int(c))
        elif isinstance(c, float) and c.is_integer() and c >= 1:
            n.append(int(c))
        else:
            defects.append(f"the cell count along {a} must be a whole number of at least 1, got {_show(c)}")
    cell = None
    if isinstance(element, str):
        cell, element = element, None
    elif element is not None:
        if not isinstance(element, dict):
            defects.append("element must be a mapping with section, type, cell and params")
            element = {}
        for key in ("section", "type", "cell"):
            if not isinstance(element.get(key), str) or not element.get(key):
                defects.append(f"element is missing '{key}'")
        params = element.get("params", {})
        if not isinstance(params, dict):
            defects.append("element params must be a mapping of keyword -> value")
        else:
            for k, v in params.items():
                if " " in str(k) or any(" " in str(q) for q in (v if isinstance(v, (list, tuple)) else [v])):
                    defects.append(f"element keyword {k}: a keyword or value of an element line cannot contain a space")
        unknown = [k for k in element if k not in ("section", "type", "cell", "params")]
        if unknown:
            defects.append(f"element takes section, type, cell and params; unknown: {', '.join(map(str, unknown))}")
        cell = element.get("cell")
        # A TYPE THAT REPEATS THE CELL IS REFUSED WHERE IT IS GIVEN (measured: "type": "TRANSP QUAD9" made
        # the element rows "1 TRANSP QUAD9 QUAD9 1 3 ...", refused by build_deck as "QUAD9 takes 9 nodes; the line gives
        # 0 node ids"): each element row is <id> <type> <cell> <nodes> <params>
        _ty = element.get("type")
        if isinstance(_ty, str) and isinstance(cell, str) and cell and cell in _ty.split():
            defects.append(f"element 'type' is the element type alone and 'cell' its cell: 'type' {_ty!r} also names "
                           f"the cell {cell}, and each element row is <id> <type> <cell> <node ids> <params>, so the "
                           f"cell would stand in it twice; give 'type' without {cell}")
    if cell and (not isinstance(cell, str) or _CELL_DIM_DEGREE.get(cell, (None,))[0] != dim):
        defects.append(_ONLY_CELLS)
    if defects:
        raise DeckError(defects)
    cell = cell or {2: "QUAD4", 3: "HEX8"}[dim]
    p = _CELL_DIM_DEGREE[cell][1]          # the degree: p*n + 1 grid nodes along an axis of n cells

    def coord(axis, i):
        lo, hi = lo_hi[axis]
        return hi if i == p * n[axis] else lo + (hi - lo) * i / (p * n[axis])

    shape = [p * c + 1 for c in n] + [1] * (3 - dim)
    xs, ys, zs = ([coord(a, i) for i in range(shape[a])] if a < dim else [0.0] for a in range(3))

    def nid(i, j, k=0):
        return 1 + i + shape[0] * (j + shape[1] * k)

    coords = [(xs[i], ys[j], zs[k]) for k in range(shape[2]) for j in range(shape[1]) for i in range(shape[0])]
    cells = []
    # a node at reference coordinate r in {-1, 0, 1} of the cell whose low grid node is p*c lies at p*c + p*(r+1)//2
    for c in itertools.product(*(range(n[a]) for a in reversed(range(dim)))):
        c = c[::-1]                                        # (i, j[, k]), x fastest
        cells.append([nid(*(p * c[a] + p * (r[a] + 1) // 2 for a in range(dim))) for r in _REF[cell]])
    sets: dict = {}
    for fixed in range(1, dim + 1):
        for axes in itertools.combinations(range(dim), fixed):
            for sides in itertools.product((0, 1), repeat=fixed):
                name = "_".join(f"{_AXES[a]}{'max' if s else 'min'}" for a, s in zip(axes, sides))
                want = {a: (p * n[a] if s else 0) for a, s in zip(axes, sides)}
                ids = [nid(i, j, k) for k in range(shape[2]) for j in range(shape[1]) for i in range(shape[0])
                       if all((i, j, k)[a] == v for a, v in want.items())]
                sets[name] = (_SET_KIND[dim][fixed], ids)
    sets["domain"] = (_SET_KIND[dim][0], list(range(1, len(coords) + 1)))
    lines = [s for s, (k, _) in sets.items() if k == "line"]
    sides = [s for s, (k, _) in sets.items() if k == "surface" and s != "domain"] if dim == 3 else []
    if isinstance(point_sets, str):
        point_sets = [point_sets]
    bad = [s for s in point_sets or () if s not in lines and s not in sides]
    if bad:
        raise DeckError([f"per-node point sets are made along box lines (in 3-D also on box sides) only; not a "
                         f"{'line or side' if sides else 'line'} of this box: {', '.join(map(str, bad))} (its lines: "
                         f"{', '.join(lines)}" + (f"; its sides: {', '.join(sides)}" if sides else "") + ")"
                         + _side_words(bad)])
    for line in point_sets or ():
        for idx, node in enumerate(sets[line][1], 1):
            sets[f"{line}#{idx}"] = ("point", [node])
    return BoxMesh(dim, [list(b) for b in lo_hi], n, dict(element) if element else None, coords, cells, sets, cell)


def _condition_entries(pairs, g: Grammar):
    for si, (sec, value) in enumerate(pairs):
        if sec in g.condition_kind and isinstance(value, (list, tuple)):
            for ei, e in enumerate(value):
                if isinstance(e, dict):
                    yield si, ei, sec, g.condition_kind[sec], e


def _names_without_mesh(pairs, g: Grammar) -> list:
    return [f"{sec}[{ei + 1}]: E {_show(e['E'])} is a set name; set names resolve only with a box mesh "
            f"(build_deck(..., mesh=box_mesh(...)) in a participant script); otherwise give the "
            f"number of a design entity your own topology defines"
            for _, ei, sec, _, e in _condition_entries(pairs, g) if isinstance(e.get("E"), str)]


_NODAL_DIRICH = re.compile(r"DESIGN (POINT|LINE|SURF|VOL)( (ALE|PORO|THERMO|TRANSPORT))? DIRICH CONDITIONS")


def _nodal(sec: str, kind) -> bool:
    """Where a union of sets takes in nothing between them: a point condition (it holds the nodes
    themselves; a point coupling couples them all together), or a Dirichlet family 4C applies node
    by node. Weak, mixed/hybrid, NURBS and XFEM Dirichlet sections are integrated over element
    edges or faces."""
    return kind == "point" or bool(_NODAL_DIRICH.fullmatch(sec))


def _set_names_of(E):
    """The set names a condition's E gives: one name, a list of names, or names joined by commas,
    '+' or spaces (several sets of one kind make ONE design entity holding all their nodes -- taken
    in nodal Dirichlet families and point conditions only); None for a number."""
    if isinstance(E, str):
        names = [s for s in re.split(r"[,+\s]+", E) if s]
    elif isinstance(E, (list, tuple)) and E and all(isinstance(s, str) for s in E):
        names = [s.strip() for s in E]
    else:
        return None
    return tuple(dict.fromkeys(names)) or None


def _joined_hint(name: str, sec: str, kind, mesh: BoxMesh) -> str:
    """For a name that is several sets of the condition's kind joined by '_': how to name them."""
    parts = [p for p in name.split("_") if p]
    if len(parts) < 2 or not all(mesh.kind_of(p) == kind for p in parts):
        return ""
    if _nodal(sec, kind):
        return "; several sets in one entry are a list, E: [" + ", ".join(f'"{p}"' for p in parts) + "]"
    return f"; {sec} takes one set per entry: one entry each for " + ", ".join(parts)


def assign_set_ids(sections, mesh: BoxMesh, grammar: Grammar | None = None, binary=None, ld=None) -> dict:
    """{kind: {set name: design id}} that build_deck gives the sets your conditions name: per
    kind, 1, 2, ... in order of first reference; several names in one E are one entity, keyed
    by the names joined with '+'."""
    g = grammar or load_grammar(binary, ld)
    pairs, _ = _as_pairs(sections)
    ids: dict = {}
    for _, _, sec, kind, e in _condition_entries(pairs, g):
        names = _set_names_of(e.get("E"))
        if names and len(names) > 1 and not _nodal(sec, kind):
            continue                      # refused by build_deck: an integrated condition takes one set
        if names and all(mesh.kind_of(n) == kind for n in names):
            ids.setdefault(kind, {})
            ids[kind].setdefault("+".join(names), len(ids[kind]) + 1)
    return ids


# ── the interface role on a box line: a partner's data as 4C conditions on this mesh's nodes ───────────────────────

# n-point Gauss-Legendre rules on [-1, 1]: a line cell of degree p takes p + 1 points, exact for a density of degree
# p + 1 against the cell's degree-p shape functions
_GAUSS_LEGENDRE = {2: ((-0.5773502691896257, 1.0), (0.5773502691896257, 1.0)),
                   3: ((-0.7745966692414834, 5.0 / 9.0), (0.0, 8.0 / 9.0), (0.7745966692414834, 5.0 / 9.0))}
_INTERFACE_SECTION = {"dirichlet": "DESIGN POINT DIRICH CONDITIONS", "neumann": "DESIGN POINT NEUMANN CONDITIONS"}


def _lagrange_1d(t, m, s):
    """The m-th Lagrange basis function of the nodes t, at s."""
    v = 1.0
    for j, tj in enumerate(t):
        if j != m:
            v *= (s - tj) / (t[m] - tj)
    return v


def interface_entries(mesh: "BoxMesh", line: str, role: str, data, keep=(), section=None, tag=None) -> dict:
    """{section: [entries]}: a partner's interface data as the 4C conditions of one interface role on the nodes of a
    box mesh's interface, one entry per node, each naming that node's point set `<line>#k` (made here where
    box_mesh(..., point_sets=[line]) made none), so that build_deck(sections, mesh=mesh) writes their topology. The
    interface is a line of a 2-D box (k = 1, 2, ... in order of increasing coordinate along it), or a side xmin, xmax,
    ymin or ymax of a 3-D box, a slab's interface face, whose every node layer takes the entries (k in the grid's
    order, x fastest, then y, then z; the data are read at each node's (x, y)):
      role "dirichlet": the point Dirichlet condition family (or `section`, e.g. the thermal one), VAL data(x, y) at the
                        node: a number, or the values of the node's dofs (NUMDOF their count, each held: ONOFF 1);
      role "neumann":   a line of a 2-D box: the point Neumann condition family, VAL [the node's consistent load], the
                        integral over the line's cells of data(x, y) (a density along the line) times the node's 1-D
                        Lagrange shape function of the mesh's degree, by the (p + 1)-point Gauss rule of each cell
                        (exact for a density of degree p + 1).
    `keep`: positions along the interface (0 its first node, -1 its last; on a side, on every layer) that take no
    entry: an end another condition holds. `tag`: the entries' TAG (monitor_reaction: 4C writes their reactions).
    Nothing else is written: the deck's problem, element, material, source and outer conditions are the caller's."""
    if not isinstance(mesh, BoxMesh):
        raise DeckError([f"interface_entries takes the BoxMesh box_mesh(...) returns, got {type(mesh).__name__}"])
    if role not in _INTERFACE_SECTION:
        raise DeckError([f"role is 'dirichlet' or 'neumann', got {_show(role)}"])
    if mesh.dim == 3:
        if line not in ("xmin", "xmax", "ymin", "ymax") or mesh.kind_of(line) != "surface":
            raise DeckError([f"on a 3-D box interface_entries serves a side xmin, xmax, ymin or ymax (a slab's "
                             f"interface face, every node layer); got {_show(line)}" + _side_words([line])])
        if role != "dirichlet":
            raise DeckError(["the neumann role serves a line of a 2-D box; on a 3-D side interface_entries serves the "
                             "dirichlet role"])
    elif mesh.kind_of(line) != "line":
        raise DeckError([f"'{line}' is not a line of this box; its lines: {', '.join(mesh.set_names('line'))}"
                         + _side_words([line])])
    ids = mesh.ids_of(line)                          # 2-D: along the line; 3-D: the grid's order
    if not any(nm.startswith(line + "#") for nm in mesh.set_names("point")):
        for k, node in enumerate(ids, 1):            # the per-node point sets box_mesh's point_sets=[line] makes
            mesh._sets[f"{line}#{k}"] = ("point", [node])
    pos = {node: int(nm.rsplit("#", 1)[1]) for nm, (kind, nodes) in mesh._sets.items()
           if kind == "point" and nm.startswith(line + "#") for node in nodes}
    X = [tuple(mesh.nodes[n - 1]) for n in ids]
    if mesh.dim == 3:                                # the positions along the side's in-plane run, every layer
        al = 1 if line[0] == "x" else 0
        runs = sorted({x[al] for x in X})
        held = {runs[k % len(runs)] for k in keep}
        skip = {i for i, x in enumerate(X) if x[al] in held}
    else:
        skip = {k % len(ids) for k in keep}
    if role == "dirichlet":
        val = []
        for x in X:
            v = data(x[0], x[1])
            val.append([float(t) for t in v] if isinstance(v, (list, tuple)) or (hasattr(v, "__len__") and not
                                                                                   isinstance(v, str)) else [float(v)])
    else:
        ax = 0 if abs(X[-1][0] - X[0][0]) > abs(X[-1][1] - X[0][1]) else 1   # the coordinate along the line
        t = [x[ax] for x in X]
        p = mesh.degree
        load = [0.0] * len(ids)
        for c0 in range(0, len(ids) - 1, p):         # the line's cells: p + 1 consecutive nodes
            cell = list(range(c0, c0 + p + 1))
            tc = [t[i] for i in cell]
            a, b = tc[0], tc[-1]
            for xi, w in _GAUSS_LEGENDRE[p + 1]:
                s = 0.5 * (a + b) + 0.5 * (b - a) * xi
                q = float(data(*((s, X[0][1]) if ax == 0 else (X[0][0], s))))
                for m, i in enumerate(cell):
                    load[i] += 0.5 * (b - a) * w * q * _lagrange_1d(tc, m, s)
        val = [[v] for v in load]
    return {section or _INTERFACE_SECTION[role]: [
        {"E": f"{line}#{pos[n]}", "NUMDOF": len(val[i]), "ONOFF": [1] * len(val[i]), "VAL": val[i],
         "FUNCT": [0] * len(val[i]), **({"TAG": tag} if tag else {})} for i, n in enumerate(ids) if i not in skip]}


def _with_mesh(pairs, mesh: BoxMesh, g: Grammar):
    defects = []
    if not mesh.element:
        return list(pairs), [_no_element_line(mesh)]
    own = {"NODE COORDS", mesh.element["section"]} | {sec for sec, _ in _TOPOLOGY.values()}
    for sec, _ in pairs:
        if sec in own:
            defects.append(f"section '{sec}' is written by build_deck from the box mesh: leave NODE COORDS, the "
                           f"element section and every *-NODE TOPOLOGY section out of your sections")
    ids = assign_set_ids(pairs, mesh, grammar=g)
    out = [list(p) for p in pairs]
    lines = mesh.set_names("line")
    for si, ei, sec, kind, e in _condition_entries(pairs, g):
        E = e.get("E")
        where = f"{sec}[{ei + 1}]"
        names = _set_names_of(E)
        if names and len(names) > 1 and not _nodal(sec, kind):
            defects.append(f"{where}: E names {len(names)} sets ({', '.join(names)}); 4C integrates a "
                           f"LINE/SURF/VOL condition over every element edge or face whose nodes all lie in "
                           f"its node set, so a union of sets that do not touch takes in the edges or faces "
                           f"between them; write one entry per set")
            continue
        if names:
            bad = []
            for nm in names:
                have = mesh.kind_of(nm)
                if kind is None:
                    bad.append(f"the entity kind of {sec} cannot be told from its name, so a set name cannot be "
                               f"resolved for it")
                    break
                if have is None:
                    close = difflib.get_close_matches(nm, mesh.set_names(kind), n=3, cutoff=0.6)
                    bad.append(f"E {_show(nm)} is not a set of this box"
                               + (f"; closest: {', '.join(close)}" if close else "") + _side_words([nm])
                               + _joined_hint(nm, sec, kind, mesh)
                               + f"; its {kind} sets: {', '.join(mesh.set_names(kind)) or 'none'}"
                               + (f" (one point set per node of a line comes from box_mesh(..., point_sets="
                                  f"[<line>]) as <line>#1, <line>#2, ...; its lines: {', '.join(lines)})"
                                  if kind == "point" else ""))
                elif have != kind:
                    bad.append(f"E {_show(nm)} is a {have} set, and {sec} takes {kind} sets (this box's "
                               f"{kind} sets: {', '.join(mesh.set_names(kind)) or 'none'})"
                               + (f"; in {mesh.dim}-D the box sides are {mesh.kind_of('xmin')} sets"
                                  if have != kind and nm in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax") else "")
                               + _joined_hint(nm, sec, kind, mesh))
            if bad:
                defects.extend(f"{where}: {b}" for b in bad)
            else:
                if out[si][1] is pairs[si][1]:
                    out[si][1] = [dict(x) if isinstance(x, dict) else x for x in pairs[si][1]]
                out[si][1][ei] = dict(out[si][1][ei], E=ids[kind]["+".join(names)])
        elif isinstance(E, int) and not isinstance(E, bool) and kind is not None:
            defects.append(f"{where}: E {E} is a number; with a box mesh, E names one of its {kind} sets as "
                           f"E: \"<set name>\" ({', '.join(mesh.set_names(kind)) or 'none'}) and build_deck "
                           f"numbers them"
                           + (f"; one point set per node of a line comes from box_mesh(..., point_sets=[<line>]) "
                              f"as <line>#1, <line>#2, ... in order of increasing coordinate (its lines: "
                              f"{', '.join(lines)})" if kind == "point" else ""))
    tables = mesh.tables()
    topo = []
    for kind in ("point", "line", "surface", "volume"):
        if ids.get(kind):
            sec, word = _TOPOLOGY[kind][0], _ENTRY_WORD[kind]
            rows = []
            for key, i in ids[kind].items():
                seen = []
                for nm in key.split("+"):
                    seen.extend(n for n in mesh.ids_of(nm) if n not in seen)
                rows.extend(f"NODE {node} {word} {i}" for node in seen)
            topo.append((sec, rows))
    return [tuple(p) for p in out] + tables + topo, defects


# ── reading deck text the way 4C's reader types its scalars ───────────────────

def read_deck(text: str) -> dict:
    """A deck's text as Python values, typed as 4C's reader types them: an unquoted number is
    a number (also 1e-3), a quoted one is text, true/false are bools, an unquoted yes/no/on/off
    stays a PlainScalar (a bool where the grammar wants one, text elsewhere). Needs PyYAML."""
    import yaml
    base = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

    class _Loader(base):           # noqa: D401
        pass
    _Loader.yaml_implicit_resolvers = {}
    yaml.add_implicit_resolver("tag:yaml.org,2002:bool",
                               re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"),
                               list("tTfF"), Loader=_Loader)
    yaml.add_implicit_resolver("tag:yaml.org,2002:null", re.compile(r"^(?:~|null|Null|NULL|)$"),
                               ["~", "n", "N", ""], Loader=_Loader)
    yaml.add_implicit_resolver("tag:yaml.org,2002:int", re.compile(r"^[-+]?[0-9]+$"),
                               list("-+0123456789"), Loader=_Loader)
    yaml.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(r"^(?:[-+]?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
                   r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"),
        list("-+.0123456789"), Loader=_Loader)
    yaml.add_implicit_resolver("tag:openpaso:plain",
                               re.compile(r"^(?:[Yy][Ee][Ss]|[Nn][Oo]|[Oo][Nn]|[Oo][Ff][Ff])$"),
                               list("yYnNoO"), Loader=_Loader)
    _Loader.add_constructor("tag:openpaso:plain",
                            lambda loader, node: PlainScalar(loader.construct_scalar(node)))

    def _int(loader, node):
        return int(loader.construct_scalar(node))

    def _flt(loader, node):
        s = loader.construct_scalar(node).lower()
        return float(s.replace(".inf", "inf").replace(".nan", "nan"))
    _Loader.add_constructor("tag:yaml.org,2002:int", _int)
    _Loader.add_constructor("tag:yaml.org,2002:float", _flt)
    return yaml.load(text, Loader=_Loader)
