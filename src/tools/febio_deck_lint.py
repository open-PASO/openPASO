"""openPASO-side FEBio deck lint: names, from a .feb deck's own text, the defects FEBio accepts without
a word, and the ones it stops on with a message that does not name the cause. A verification gate,
not a generator: it writes nothing and completes nothing.

Every class below was run on this install (FEBio 4.12, febio4) as a placeholder slab deck one change
away from a running one (tests/test_a_febio_deck_defect_febio_accepts_silently_is_named.py):

  silent    a NodeData with fewer entries than its node set     the nodes with no entry take 0
  silent    a held node set that includes interior nodes        they keep the held value
  silent    u_z held on part of a one-element-thick slab        neither plane strain nor plane stress
  silent    a map read by a bc or a load on another node set    entries taken by position, not node
  silent    one dof held by two bcs with different values       prescribed beats zero; of two
                                                                prescribed, the later one
  silent    a NodeSet piece with text after its a, a:b or      what follows is dropped: "1-2610" is node
            a:b:step (ids separated by spaces, "1-2610")        1 alone (a range is a:b)
  silent    a node in no element                                removed: 'N isolated vertices removed.'
  crashes   an <elem> whose node ids are separated by spaces    SIGSEGV after 'Reading file', no message
  silent    a scalar NodeData entry carrying several numbers    the first number only
  silent    a body_load that is 0 in every component            it applies nothing
  misleads  a lid outside 1..N of its node set                  'invalid value for attribute "lid"'
  misleads  a map that no NodeData defines                      'std::exception', nothing else
  misleads  lc="k" with no load_controller k                    'Invalid load curve ID'
  misleads  <Control> with no <solver>                          'needs to have property "solver"'
  misleads  <MeshData> inside <Mesh>                            'unrecognized tag'
  misleads  a load outside <Loads>, or a top-level <BodyLoad>   'unrecognized tag'
  misleads  a <bc> whose type is a load                         'invalid value for attribute "type"'
  misleads  a load_controller of type "linear" or with none     'invalid value' / 'missing attribute'
  misleads  <elem_data> in a <logfile>                          'unrecognized tag'
  misleads  a <node> that is not three comma-separated numbers  'syntax error (line N)'
  misleads  a body_load type FEBio's solid module does not       'invalid value for attribute "type"', and
            know, or a tag its type does not take               'unrecognized tag' (said with FEBio's form)
  misleads  a section never closed                              a message about a later tag
  misleads  a domain, a condition, a load or an output that     'invalid value for attribute "name"', "mat",
            names an <Elements> block, a material, a node set,  "node_set", "surface" or "elem_set", with neither the
            a surface or an element set the deck does not       name written nor the names there are
            define
  crashes   a rigid body's <rb> that is no material's id        SIGSEGV, no message

What FEBio names itself (an unknown tag, a bad attribute) is left to FEBio, but for a body load,
whose type and tags are named with the form of a body force FEBio takes.

Where the caller gives the deck's own file, the data it states that the problem declares are also judged against the
problem's, at one zero (THE DATA A DECK STATES AGAINST THE PROBLEM'S, below): its body force against the source of the
problem the side states (body_force_findings: FEBio applies minus the density times the force written; a force that is
no constant multiple of the source is said so, with the range of their ratio), its nodal loads against the same source
(nodal_load_findings) and the constants of the materials its
domains use against the problem's (material_findings); each reading of FEBio was measured on this install as its
section's comment says.
"""
from __future__ import annotations

import bisect
import functools
import math
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from tools.interface_stats import REL_FLOOR, coord_tol   # the one coordinate identity, the one relative zero

# hex8 faces in FEBio's node order (bottom 0-3, top 4-7): four sides, then bottom and top
_HEX8_FACES = ((0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (0, 3, 2, 1), (4, 5, 6, 7))
_MEASURED = "measured on this install"


def looks_like_deck(text: str) -> bool:
    return isinstance(text, str) and "<febio_spec" in text


# A PIECE AS FEBio READS IT (the mathematical review of batch 13B, 19 Nov 2026): XMLTag::value(vector<int>&)
# (FECore/XMLReader.cpp) reads each piece between commas with sscanf(piece, "%d:%d:%d"), whose %d skips white space
# before its number and takes a sign, while each ':' must follow the number before it at once. So "1: 5" is 1 to 5,
# "1:9: 2" is 1, 3, 5, 7, 9, "+3" is 3, and "1 :5" is node 1 (measured with libc's sscanf and with febio4 here).
_ID_PIECE = re.compile(r"\s*([+-]?\d+)(?::\s*([+-]?\d+)(?::\s*([+-]?\d+))?)?")


def _piece_range(piece: str):
    """(a, b, step, the match) of one piece as FEBio reads it, or None where it reads no number."""
    m = _ID_PIECE.match(piece)
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    return a, b, int(m.group(3)) if m.group(3) else 1, m


def _id_list(text: str) -> tuple:
    """FEBio's own reading of an id list (XMLTag::value(vector<int>&)): pieces between commas, each
    read as `a`, `a:b` or `a:b:step` (_ID_PIECE); whatever follows that is dropped (F2, development round 3, 18 Nov
    2026, measured on this install holding u_z on a 30-node placeholder slab: "1-30" holds node 1 alone,
    Nr of equations 45, where "1:30" and the 30 ids listed give 16 and "1:30:2" gives 31; a round's own
    192-node deck alike, 431 against 240). FEBio counts a range i = a, a + step, ... while i <= b, so a <= b with a
    step of 0 or less is a list it cannot read (unending_pieces; no ids here), and a > b reads none. Returns (ids, the
    pieces whose text after their a, a:b or a:b:step FEBio drops: ids separated by spaces, "1-2610"; until then only
    the spaced pieces counted, so a range written with a dash was read as one node in silence)."""
    ids, lost = [], []
    for piece in (text or "").split(","):
        r = _piece_range(piece)
        if r is None:
            continue
        a, b, s, m = r
        if a <= b and s <= 0:
            continue
        if a <= b:
            ids.extend(range(a, b + 1, s))
        if piece[m.end():].strip():
            lost.append(piece.strip())
    return ids, lost


def _read_as(piece: str) -> str:
    """What FEBio reads of one piece, in words: its one id, 'a to b' (with 'step s' where it is not 1), or 'no id'."""
    r = _piece_range(piece)
    if r is None or r[0] > r[1] or r[2] <= 0:
        return "no id"
    a, b, st, _m = r
    if a == b:
        return str(a)
    last = a + (b - a) // st * st
    return f"{a} to {last}" + (f" step {st}" if st != 1 else "")


def unending_pieces(text: str) -> list:
    """The pieces of an id list FEBio cannot read: a range a:b:step with a <= b and a step of 0 or less, which
    FEBio's count (for i = a; i <= b; i += step) never carries past b (the mathematical review of batch 13B, 19 Nov
    2026, from FEBio's source; measured with febio4 here: a step of 0 never finishes reading the deck, a negative one
    stops with 'std::exception')."""
    out = []
    for piece in (text or "").split(","):
        r = _piece_range(piece)
        if r is not None and r[0] <= r[1] and r[2] <= 0:
            out.append(piece.strip())
    return out


def _num(text):
    try:
        return float(str(text).strip())
    except (TypeError, ValueError):
        return None


class _Deck:
    """The parts of a FEBio 4 deck the checks read, in FEBio's own terms."""

    def __init__(self, root):
        self.root = root
        self.nodes = {}
        self.sets = {}           # name -> (ordered ids, True when the order is FEBio's own)
        self.spaced = {}         # NodeSet name -> (ids FEBio keeps, numbers written)
        self.unending = {}       # NodeSet name -> its pieces FEBio cannot read (a <= b, step 0 or less)
        self.elems = []          # (type, [ids])
        self.spaced_elems = []   # ids of the <elem> entries whose node ids are separated by spaces
        self.surfaces = {}
        self.childed = []        # NodeSets written as child tags
        mesh = root.find("Mesh")
        if mesh is not None:
            for nb in mesh.findall("Nodes"):
                block = []
                for n in nb.findall("node"):
                    try:
                        nid = int(n.get("id"))
                        xyz = tuple(float(v) for v in re.split(r"[,\s]+", (n.text or "").strip()) if v)
                    except (TypeError, ValueError):
                        continue
                    if len(xyz) == 3:
                        self.nodes[nid] = xyz
                        block.append(nid)
                if nb.get("name"):
                    self.sets[nb.get("name")] = (block, True)
            for eb in mesh.findall("Elements"):
                for e in eb.findall("elem"):
                    ids, _lost = _id_list(e.text)
                    self.elems.append(((eb.get("type") or "").lower(), ids))
                    if re.search(r"\d\s+-?\d", (e.text or "").strip()):      # node ids separated by spaces
                        self.spaced_elems.append(e.get("id") or "?")
            for ns in mesh.findall("NodeSet"):
                if len(ns):
                    self.childed.append(ns.get("name") or "")      # FEBio refuses it; no set is made
                    continue
                ids, lost = _id_list(ns.text or "")
                if ns.get("name"):
                    self.sets[ns.get("name")] = (ids, True)
                    if lost:
                        self.spaced[ns.get("name")] = (len(ids), lost, len(re.findall(r"-?\d+", ns.text or "")))
                    if unending_pieces(ns.text or ""):
                        self.unending[ns.get("name")] = unending_pieces(ns.text or "")
            for sf in mesh.findall("Surface"):
                ids = set()
                for f in sf:
                    ids.update(_id_list(f.text or "")[0])
                if sf.get("name"):
                    self.surfaces[sf.get("name")] = sorted(ids)
        self.maps = {}
        # a <MeshData> inside <Mesh> is named once below; its maps still count as written
        for md in root.findall("MeshData") + (mesh.findall("MeshData") if mesh is not None else []):
            for nd in md.findall("NodeData"):
                lids = []
                for x in nd.findall("node"):
                    try:
                        lids.append(int(x.get("lid")))
                    except (TypeError, ValueError):
                        lids.append(None)
                self.maps[nd.get("name")] = {"set": nd.get("node_set"), "lids": lids,
                                             "generator": bool(nd.get("type")),
                                             "scalar": (nd.get("data_type") or "scalar").strip() == "scalar",
                                             "values": [(x.text or "") for x in nd.findall("node")]}
            for tag in ("ElementData", "SurfaceData"):
                for ed in md.findall(tag):
                    self.maps.setdefault(ed.get("name"), {"set": None, "lids": [], "generator": True,
                                                          "values": []})
        self.controllers = set()
        for ld in root.findall("LoadData"):
            for lc in ld.findall("load_controller"):
                self.controllers.add((lc.get("id") or "").strip())

    def node_set(self, name):
        """(ordered ids, order known) for a node_set attribute, as FEBio resolves it; None if unknown."""
        if not name:
            return None
        if name in self.sets:
            return self.sets[name]
        if name.startswith("@surface:") and name[9:] in self.surfaces:
            return (self.surfaces[name[9:]], False)
        return None


def _levels(values, tol: float) -> list:
    """The levels `values` take at the coordinate identity `tol`: the sorted values split wherever two neighbours
    differ by more than tol, each level as [lowest, highest]."""
    out: list = []
    for v in sorted(values):
        if out and v - out[-1][1] <= tol:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def _level_of(v: float, levels: list) -> int:
    """The index of the level (from _levels) that holds v."""
    return max(0, bisect.bisect_right([lo for lo, _hi in levels], v) - 1)


def _boundary_nodes(deck: _Deck):
    """(boundary node ids, one-element-thick slab?) from the hex8 faces that belong to one element;
    for a slab only its side faces count, since both z faces hold every node. None when the mesh is
    not all hex8 (the check then abstains). The deck's z values are levels at the coordinate identity
    (tools.interface_stats.coord_tol of the deck's own numbers, given exactly: full precision, the extent
    its largest coordinate range); a slab has two."""
    if not deck.elems or any(t != "hex8" or len(c) != 8 for t, c in deck.elems):
        return None
    X = list(deck.nodes.values())
    tol = coord_tol(None, max((max(c) - min(c) for c in zip(*X)), default=0.0), X)
    zl = _levels([p[2] for p in X], tol)
    count = defaultdict(int)
    for _, c in deck.elems:
        for f in _HEX8_FACES:
            count[frozenset(c[i] for i in f)] += 1
    slab = len(zl) == 2
    out = set()
    for face, k in count.items():
        if k != 1:
            continue
        if slab and len({_level_of(deck.nodes[n][2], zl) for n in face if n in deck.nodes}) == 1:
            continue
        out.update(face)
    return out, slab


def _holds(deck: _Deck):
    """Every bc that holds a displacement dof: (name, type, set name, dofs, value) where value is
    0.0, a number, ('map', name) or None (not read)."""
    out = []
    for bnd in deck.root.findall("Boundary"):
        for bc in bnd.findall("bc"):
            t = (bc.get("type") or "").strip()
            name = bc.get("name") or t
            if t == "zero displacement":
                dofs = [d for d, tag in (("x", "x_dof"), ("y", "y_dof"), ("z", "z_dof"))
                        if (bc.findtext(tag) or "").strip() == "1"]
                out.append((name, t, bc.get("node_set"), dofs, 0.0))
            elif t == "prescribed displacement":
                d = (bc.findtext("dof") or "").strip()
                v = bc.find("value")
                val = None
                if v is not None:
                    if (v.get("type") or "") == "map":
                        val = ("map", (v.text or "").strip())
                    elif not v.get("lc"):
                        val = _num(v.text)
                rel = (bc.findtext("relative") or "0").strip()
                out.append((name, t, bc.get("node_set"), [d] if d in ("x", "y", "z") else [],
                            val if rel in ("0", "") else None))
    return out


def _value_readers(deck: _Deck):
    """Every <value> that reads a map, with where it sits: (where, set name, map name)."""
    out = []
    for sec in ("Boundary", "Loads"):
        for s in deck.root.findall(sec):
            for el in s:
                v = el.find("value")
                if v is not None and (v.get("type") or "") == "map":
                    where = f"{el.tag} '{el.get('name') or el.get('type')}'"
                    out.append((where, el.get("node_set"), (v.text or "").strip()))
    return out


_TAG = re.compile(r"<!--.*?-->|<\?.*?\?>|<(/?)([A-Za-z_][\w.:-]*)[^>]*?(/?)>", re.S)


def _not_well_formed(text: str, exc) -> str:
    """The open tag a deck never closes, found as FEBio's reader meets it: FEBio stops on a later tag
    with a message about that tag (measured: an unclosed <Elements> gives 'tag "NodeSet" (line N) :
    missing attribute "id"', an unclosed <Loads> 'tag "LoadData" (line N) : unrecognized tag')."""
    stack, line, at = [], 1, 0
    for m in _TAG.finditer(text):
        line, at = line + text.count("\n", at, m.start()), m.start()
        if not m.group(2) or m.group(3):
            continue
        if not m.group(1):
            stack.append((m.group(2), line))
        elif stack and stack[-1][0] == m.group(2):
            stack.pop()
        elif stack:
            tag, opened = stack[-1]
            return (f"the deck is not well-formed XML: <{tag}> opened on line {opened} is not closed before "
                    f"</{m.group(2)}> on line {line}. FEBio stops on a later tag with a message about that "
                    f"tag, not this one ({_MEASURED}: an unclosed <Elements> gives 'tag \"NodeSet\" (line N) "
                    f": missing attribute \"id\"').")
    if stack:
        return (f"the deck is not well-formed XML: <{stack[-1][0]}> opened on line {stack[-1][1]} is never "
                f"closed.")
    return f"the deck is not well-formed XML: {exc}."


def lint_deck(text: str, path=None) -> list:
    """The defects of a FEBio deck, named from its own text. [] when the text is no deck or carries
    none of the measured classes; a deck that is not well-formed XML gets that one finding. `path`: the deck's own
    file, where the caller has it; its body force is then judged against the problem of the side whose folder holds it
    (body_force_findings)."""
    if not looks_like_deck(text):
        return []
    try:
        root = ET.fromstring(re.sub(r"^\s*<\?xml[^>]*\?>", "", text.strip().lstrip("\ufeff")))
    except (ET.ParseError, ValueError) as exc:
        return [_not_well_formed(text, exc)]
    deck = _Deck(root)
    out = []

    # A NodeSet written as child tags: FEBio 4 reads one comma-separated list and says only "invalid value:".
    for name in deck.childed:
        out.append(f"NodeSet '{name}' lists its ids as child tags: FEBio 4 reads a NodeSet as one comma-separated "
                   f"id list and stops with 'tag \"NodeSet\" (line N) : invalid value:' ({_MEASURED}).")

    # An <elem> written with spaces: FEBio 4.12 crashes while it reads the deck and prints nothing more.
    if deck.spaced_elems:
        k = len(deck.spaced_elems)
        out.append(f"{k} <elem> entr{'y' if k == 1 else 'ies'} (id {deck.spaced_elems[0]}"
                   + (f" to {deck.spaced_elems[-1]}" if k > 1 else "") + ") separate their node ids by spaces: "
                   f"FEBio 4 reads an element's nodes as one comma-separated list, and FEBio crashes while it "
                   f"reads such a deck (SIGSEGV, nothing printed after 'Reading file ...'; {_MEASURED}). Write "
                   f"them comma-separated.")

    # A NodeSet piece with text after its a, a:b or a:b:step: FEBio drops that text (F2, development round 3): ids
    # separated by spaces keep the first number of each piece, a range written "1-2610" is node 1 alone. The finding
    # names the set and what FEBio reads its pieces as (measured: a slab's "1-2610" held u_z on node 1 alone, and the
    # run read the deck's set name as the defect's absence).
    # A RANGE FEBio CANNOT READ (the mathematical review of batch 13B, 19 Nov 2026): a <= b with a step of 0 or less.
    # FEBio counts i = a, a + step, ... while i <= b, a count that never passes b; the lint read such a step as 1.
    for name, pieces in deck.unending.items():
        zero = [p for p in pieces if _piece_range(p)[2] == 0]
        neg = [p for p in pieces if _piece_range(p)[2] < 0]
        said = "; ".join(x for x in (
            (f"with a step of 0 ({', '.join(repr(p[:40]) for p in zero[:3])}) FEBio never finishes reading the deck "
             f"({_MEASURED}: nothing after 'Reading file ...' within 60 s)") if zero else "",
            (f"with a negative step ({', '.join(repr(p[:40]) for p in neg[:3])}) it stops reading with "
             f"'std::exception' ({_MEASURED})") if neg else "") if x)
        out.append(f"NodeSet '{name}' writes a range a:b:step with a <= b and a step of 0 or less, which FEBio cannot "
                   f"read: it counts i = a, a + step, ... while i <= b, and that count never passes b, so {said}. "
                   f"A range runs upward with a positive step (a:b is step 1).")

    for name, (kept, lost, written) in deck.spaced.items():
        if all(re.fullmatch(r"-?\d+(\s+-?\d+)+", p) for p in lost):
            out.append(f"NodeSet '{name}' separates its ids by spaces: FEBio reads the ids between commas "
                       f"and keeps the first number of each piece, so the set holds {kept} of the {written} "
                       f"numbers written ({_MEASURED}; a map on it then stops with "
                       f"'invalid value for attribute \"lid\"').")
            continue
        # WHAT FEBio READS OF EACH PIECE (the mathematical review of batch 13B): its first number where nothing else
        # is read ('1-2610', '1 :5'), a range where the text FEBio drops follows one ('1:9 :2' reads 1 to 9)
        shown = ", ".join(f"'{p[:40]}' as {_read_as(p)}" for p in lost[:3]) + (
            f" and {len(lost) - 3} more pieces alike" if len(lost) > 3 else "")
        first_only = all(_read_as(p) == "no id" or " to " not in _read_as(p) for p in lost)
        out.append(f"NodeSet '{name}' writes pieces that FEBio reads only "
                   f"{'up to their first number' if first_only else 'in part'}: it reads each "
                   f"piece between commas as a, a:b or a:b:step and drops whatever follows, so it reads {shown}, "
                   f"and the set holds {kept} id{'' if kept == 1 else 's'} ({_MEASURED}: '1-30' held node 1 alone; "
                   f"a range is written a:b, separate ids are separated by commas; a map on such a set stops with "
                   f"'invalid value for attribute \"lid\"').")

    out += undefined_name_findings(root)

    # A per-node table against its node set: lid is the position in that set, 1..N.
    for name, m in deck.maps.items():
        if m["generator"] or not m["lids"] or None in m["lids"]:
            continue
        ns = deck.node_set(m["set"])
        if ns is None or not ns[1]:
            continue
        n = len(ns[0])
        bad = [l for l in m["lids"] if l < 1 or l > n]
        if bad:
            out.append(f"NodeData '{name}' runs lid from {min(m['lids'])} to {max(m['lids'])}, and its node "
                       f"set '{m['set']}' holds {n} nodes: lid is the 1-based position in that set's own "
                       f"list, not a node id, so FEBio stops at the first lid outside 1..{n} with "
                       f"'invalid value for attribute \"lid\"', which names neither the set nor its size.")
            continue
        many = sum(1 for v in m["values"] if len(re.findall(r"[^,\s]+", v)) > 1)
        if m["scalar"] and many:
            out.append(f"NodeData '{name}' is a scalar table and {many} of its entries carry more than one "
                       f"number: FEBio keeps the first number of each, without a word ({_MEASURED}).")
        have = len(set(m["lids"]))
        if have < n:
            out.append(f"NodeData '{name}' gives {have} values for node set '{m['set']}' of {n} nodes: "
                       f"FEBio reads it without a word, and the {n - have} node(s) with no entry take 0 "
                       f"({_MEASURED}).")

    # A map read where it is not defined, or read on another node set.
    for where, set_name, mname in _value_readers(deck):
        m = deck.maps.get(mname)
        if m is None:
            out.append(f"{where} reads map '{mname}', and no NodeData in this deck has that name: FEBio "
                       f"stops with 'std::exception' and nothing else ({_MEASURED}).")
            continue
        if m["generator"] or m["set"] is None or m["set"] == set_name:
            continue
        a, b = deck.node_set(set_name), deck.node_set(m["set"])
        if a is None or b is None or a[0] == b[0]:
            continue                    # an unknown set is named above; the same list is no defect
        out.append(f"{where} acts on node set '{set_name}' and reads map '{mname}', which is defined on node "
                   f"set '{m['set']}': FEBio takes the map's entries by their position in '{set_name}', not "
                   f"by node, so a node gets the value written for another one, without a word ({_MEASURED}).")

    # A load controller named and not defined.
    missing = defaultdict(list)
    for sec in ("Boundary", "Loads", "Constraints", "Contact", "Rigid", "Initial"):
        for s in root.findall(sec):
            for el in s.iter():
                lc = (el.get("lc") or "").strip()
                if lc and lc not in deck.controllers:
                    parent = next((p for p in s if el in list(p.iter())), el)
                    missing[lc].append(f"{parent.tag} '{parent.get('name') or parent.get('type')}'")
    for lc, wheres in missing.items():
        shown = ", ".join(dict.fromkeys(wheres))
        out.append(f"lc=\"{lc}\" is taken by {shown}, and no <load_controller id=\"{lc}\"> sits in a <LoadData> "
                   f"section: FEBio stops with 'Invalid load curve ID', then 'Model initialization failed', "
                   f"naming neither. Also {_MEASURED}: a <value> with no lc is applied in full at every time.")

    # Held nodes inside the mesh; u_z on part of a slab; one dof held twice with two values.
    holds = _holds(deck)
    bnd = _boundary_nodes(deck)
    # NODES IN NO ELEMENT (F3, development round 3, 18 Nov 2026): FEBio removes them with its own warning, and the
    # elements do not reach them; they are neither inside the mesh nor on its boundary (measured: a deck whose element
    # loops left out the last row and column of cells, 'WARNING * 38 isolated vertices removed.', was told that 146
    # held nodes lay inside the mesh, and the run rewrote its boundary set instead of its element loops)
    in_elem = {i for _t, c in deck.elems for i in c}
    isolated = [i for i in deck.nodes if i not in in_elem] if deck.elems else []
    if isolated:
        out.append(f"{len(isolated)} of the deck's {len(deck.nodes)} nodes belong to no <elem> (node "
                   f"{isolated[0]}" + (f" and {len(isolated) - 1} more" if len(isolated) > 1 else "") + "): FEBio "
                   f"removes them with its own warning '{len(isolated)} isolated vertices removed.' and solves "
                   f"without them, so the elements do not reach these nodes and no condition held on them acts "
                   f"({_MEASURED}).")
    if bnd is not None:
        boundary, slab = bnd
        for name, t, set_name, dofs, _ in holds:
            ns = deck.node_set(set_name)
            judged = [d for d in dofs if not (slab and d == "z")]
            if ns is None or not judged:
                continue
            inner = [i for i in dict.fromkeys(ns[0]) if i in deck.nodes and i in in_elem and i not in boundary]
            if inner:
                out.append(f"bc '{name}' ({t}) holds {','.join(judged)} on node set '{set_name}', and "
                           f"{len(inner)} of its {len(set(ns[0]))} nodes lie inside the mesh, on no boundary "
                           f"face: FEBio holds them without a word, so they keep the held value instead of "
                           f"the solved one ({_MEASURED}).")
        if slab:
            zheld = set()
            zby = []                                   # (bc, set, nodes FEBio reads in it) of every hold of z
            for name, t, set_name, dofs, _ in holds:
                ns = deck.node_set(set_name)
                if ns is not None and "z" in dofs:
                    got = {i for i in ns[0] if i in deck.nodes}
                    zheld.update(got)
                    zby.append((name, set_name, len(got)))
            if 0 < len(zheld) < len(deck.nodes):
                # THE HOLDS ARE NAMED WITH THE SETS FEBio READ (F2): the count alone read as contradicted by a deck
                # whose set name says 'all nodes'
                said = "; ".join(f"bc '{n}' on node set '{s}', which FEBio reads as {c} node{'' if c == 1 else 's'}"
                                 + (f" (its piece{'s' if len(deck.spaced[s][1]) > 1 else ''} "
                                    + ", ".join(f"'{p[:40]}'" for p in deck.spaced[s][1][:3])
                                    + (" read up to the first number)" if all(
                                        " to " not in _read_as(p) for p in deck.spaced[s][1]) else " read in part)")
                                    if s in deck.spaced else "")
                                 for n, s, c in zby)
                out.append(f"u_z is held on {len(zheld)} of the {len(deck.nodes)} nodes of this "
                           f"one-element-thick slab ({said}), so the other {len(deck.nodes) - len(zheld)} move freely "
                           f"in z: the slab is then neither plane strain (u_z = 0 on every node) nor plane "
                           f"stress, and FEBio says nothing ({_MEASURED}: holding u_z on every node instead "
                           f"changed a placeholder slab's field by 3% at v = 0.3 and by 30% at v = 0.45).")
    per = defaultdict(dict)                 # (node, dof) -> {bc name: value}
    scale = 0.0
    for name, t, set_name, dofs, val in holds:
        ns = deck.node_set(set_name)
        if ns is None or val is None:
            continue
        vals = None
        if isinstance(val, tuple):
            m = deck.maps.get(val[1])
            if m is None or m["generator"] or m["set"] != set_name or None in m["lids"]:
                continue
            vals = {}
            for lid, txt in zip(m["lids"], m["values"]):
                x = _num(txt)
                if x is not None and 1 <= lid <= len(ns[0]):
                    vals[ns[0][lid - 1]] = x
        for d in dofs:
            for i in ns[0]:
                v = val if not isinstance(val, tuple) else (vals or {}).get(i)
                if v is None:
                    continue
                per[(i, d)][name] = v
                scale = max(scale, abs(v))
    clash = defaultdict(lambda: [0, None])
    # two held values are one when they differ by at most the relative zero of their scale (REL_FLOOR x the largest
    # held value, interface_stats): the deck's numbers are given exactly, so only round-off can part two copies
    tol = REL_FLOOR * scale
    for (i, d), got in per.items():
        if len(got) > 1 and max(got.values()) - min(got.values()) > tol:
            c = clash[(d, tuple(sorted(got)))]
            c[0] += 1
    for (d, names), (k, _) in clash.items():
        out.append(f"{k} node(s) are held on dof {d} by bcs {', '.join(repr(n) for n in names)} with different "
                   f"values: FEBio keeps a prescribed displacement's value over a zero displacement's whichever "
                   f"comes first, and of two prescribed displacements the later one, without a word "
                   f"({_MEASURED}).")

    # A body load whose every component is the number 0: FEBio runs it and applies nothing.
    for lo in root.findall("Loads"):
        for bl in lo.findall("body_load"):
            comps = [bl.findtext(t) for t in ("x", "y", "z")] if bl.find("x") is not None else \
                (bl.findtext("force") or "").split(",")
            vals = [_num(c) for c in comps if c is not None]
            if vals and all(v == 0.0 for v in vals):
                out.append(f"body_load '{bl.get('name') or bl.get('type')}' is 0 in every component: FEBio runs "
                           f"it to NORMAL TERMINATION and applies nothing ({_MEASURED}).")

    out += _nodes_febio_cannot_read(root) + _body_loads_febio_refuses(root) + unknown_name_findings(root, deck)

    # Section placement FEBio answers with a message that names something else.
    ctrl = root.find("Control")
    if ctrl is None:
        out.append("the deck has no <Control> section: FEBio reads it, completes 0 time steps and ends with "
                   "E R R O R   T E R M I N A T I O N and no message, and a node log then holds only the step-0 "
                   "block, all zeros (" + _MEASURED + ").")
    elif ctrl.find("solver") is None:
        out.append("<Control> holds no <solver> block: FEBio stops with 'Component \"\" needs to have property "
                   "\"solver\" defined', which names neither the section nor the tag (" + _MEASURED + ").")
    mesh = root.find("Mesh")
    if mesh is not None and mesh.find("MeshData") is not None:
        out.append("<MeshData> sits inside <Mesh>: FEBio stops with 'tag \"MeshData\" (line N) : unrecognized "
                   "tag'. It is a section of its own after <MeshDomains> (" + _MEASURED + ").")
    # A load placed where FEBio does not read one: its message names the tag, not where it belongs.
    _LOADS = ("nodal_load", "surface_load", "body_load")
    for sec in root:
        if sec.tag in ("BodyLoad", "BodyLoads", "Load", "NodalLoad", "NodalLoads"):
            out.append(f"<{sec.tag}> is no section of a FEBio 4 deck: FEBio stops with 'tag \"{sec.tag}\" (line N) : "
                       f"unrecognized tag'. Loads are <nodal_load>, <surface_load> or <body_load> inside one "
                       f"<Loads> section after <Boundary> ({_MEASURED}).")
        elif sec.tag != "Loads":
            for el in sec.iter():
                if el.tag in _LOADS:
                    out.append(f"<{el.tag}> sits inside <{sec.tag}>: FEBio reads loads only inside <Loads>, a "
                               f"section after <Boundary>, and stops elsewhere with 'tag \"{el.tag}\" (line N) : "
                               f"unrecognized tag' ({_MEASURED}).")
                    break
    for bc in root.iter("bc"):
        ty = (bc.get("type") or "").strip()
        if ty.replace(" ", "_") in ("nodal_load", "nodal_force", "body_load", "body_force", "surface_load"):
            out.append(f"<bc type=\"{ty}\">: a <bc> takes a boundary condition type (\"zero displacement\", "
                       f"\"prescribed displacement\"), and FEBio stops with 'invalid value for attribute \"type\"'. "
                       f"A load is a <nodal_load>, <surface_load> or <body_load> inside <Loads> ({_MEASURED}).")
    for lc in root.iter("load_controller"):
        ty = lc.get("type")
        if ty is None or ty.strip().lower() == "linear":
            out.append(f"<load_controller id=\"{lc.get('id')}\"> " + ("has no type" if ty is None else
                       f"has type=\"{ty}\"") + ": FEBio stops with '" + ("missing attribute" if ty is None else
                       "invalid value for attribute") + " \"type\"'. A load curve is type=\"loadcurve\" with "
                       f"<interpolate>LINEAR</interpolate> and its <points> ({_MEASURED}).")
    for lf in root.iter("logfile"):
        if lf.find("elem_data") is not None:
            out.append(f"<elem_data> in <logfile>: FEBio stops with 'tag \"elem_data\" (line N) : unrecognized "
                       f"tag'. The element log is <element_data data=\"...\" file=\"...\"/> ({_MEASURED}).")
            break
    if path is not None:
        out += (held_boundary_findings(root, deck, path) + body_force_findings(root, path)
                + nodal_load_findings(root, deck, path) + material_findings(root, path))
    return out


# A NAME THE DECK REFERS TO AND DOES NOT DEFINE. FEBio 4 looks up what a reference names by that name alone, as it is
# written, and stops at the first it does not find with 'tag "<tag>" (line N) : invalid value for attribute
# "<attribute>"', which gives neither the name nor the names there are. The references: a domain of <MeshDomains> names
# an <Elements> block by its name and a material by its mat; node_set, surface and elem_set name a set of <Mesh>,
# wherever they stand (a <Nodes> block with a name is a node set too, an <Elements> block an element set, and
# "@surface:S" or "@elem_set:E" makes a node set of one, which later references find by its name). Measured on this
# install, each one change away from a running slab deck: a name the deck does not define stops FEBio at each of them,
# and so do "part1" for "Part1" and a material's id for its name (mat="1"). A rigid body's <rb> takes a material's id,
# and one that no material has crashes FEBio (SIGSEGV, nothing printed). Measured on a recorded FEBio run: 'tag
# "SolidDomain" (line N) : invalid value for attribute "name"' 19 times in 24 minutes, its <Elements> block named
# otherwise each time, until the run gave FEBio up as broken.
_DOMAINS = ("SolidDomain", "ShellDomain", "BeamDomain")
_SETS = {"node_set": ("node set", ("NodeSet", "Nodes")), "surface": ("surface", ("Surface", "PartList")),
         "elem_set": ("element set", ("ElementSet", "Elements"))}


def undefined_name_findings(root) -> list:
    """Each name the deck refers to and does not define (above), with the names it defines; [] where part of the deck
    stands in another file (an <Include>, a section with from=...)."""
    mesh, mats = root.find("Mesh"), root.find("Material")
    if mesh is None or mats is None or root.find("Include") is not None or any(sec.get("from") for sec in root):
        return []
    els = [e for sec in root if sec is not mesh and sec is not mats for e in sec.iter()]
    materials = {(m.get("id") or "").strip(): m.get("name") or "" for m in mats.findall("material")}
    named = {a: [e.get("name") for e in mesh if e.tag in tags and e.get("name")] for a, (_what, tags) in _SETS.items()}
    named["node_set"] += [(e.get("node_set") or "").partition(":")[2] for e in els
                          if (e.get("node_set") or "").startswith("@")]
    named["name"] = [e.get("name") for e in mesh.findall("Elements") if e.get("name")]
    named["mat"] = list(materials.values())
    what = {**{a: w for a, (w, _tags) in _SETS.items()}, "name": "<Elements> block", "mat": "material"}
    out, said = [], {}                                   # (tag, attribute, kind, name) -> who refers to it
    for el in els:
        for attr in (*_SETS, *(("name", "mat") if el.tag in _DOMAINS else ())):
            kind, name = attr, el.get(attr) or ""
            if attr == "node_set" and name.startswith(("@surface:", "@elem_set:")):
                kind, _, name = name[1:].partition(":")
            if name and not name.startswith("@") and name not in named[kind]:
                who = el.tag + (f" '{el.get('name')}'" if el.get("name") and attr != "name" else "")
                said.setdefault((el.tag, attr, kind, name), {})[who] = None
        rb = (el.findtext("rb") or "").strip()
        if re.fullmatch(r"\d+", rb) and rb not in materials:
            out.append(f"{el.tag} '{el.get('name') or el.get('type')}' acts on the rigid body of material {rb} (its "
                       f"<rb>), and this deck defines no material of that id (its materials: "
                       + ", ".join(f"{i} '{n}'" for i, n in materials.items()) + "): FEBio crashes before it solves "
                       f"(SIGSEGV, nothing printed; {_MEASURED}).")
    for (tag, attr, kind, name), who in said.items():
        there = ", ".join(f"'{n}'" for n in dict.fromkeys(named[kind]))
        out.append(f"{', '.join(who)} name{'s' if len(who) == 1 else ''} the {what[kind]} '{name}', and this deck "
                   f"defines no {what[kind]} of that name ("
                   + (f"its {what[kind]}s: {there}" if there else "it defines none") + "): FEBio stops there with 'tag "
                   f"\"{tag}\" (line N) : invalid value for attribute \"{attr}\"', which gives neither the name nor "
                   f"the names there are ({_MEASURED}).")
    return out


# A NODE FEBio CANNOT READ. FEBio 4 reads a <node> of <Nodes> with sscanf(text, "%lg,%lg,%lg") and stops on fewer than
# three numbers read (FEBioXML/FileImport.cpp, FEFileSection::value), with 'syntax error (line N)' at the node's line,
# naming neither the node nor the separator. Measured on this install, a slab deck one change away from a running one:
# '0;0;0', '0 0 0' and '0,0' each stop it there; '0, 0, 0' and four numbers run (the first three read).
_C_FLOAT = r"\s*(?:[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:inf(?:inity)?|nan))"
_THREE = re.compile(rf"{_C_FLOAT},{_C_FLOAT},{_C_FLOAT}", re.I)


def _nodes_febio_cannot_read(root) -> list:
    mesh = root.find("Mesh")
    bad, total = [], 0
    for nb in (mesh.findall("Nodes") if mesh is not None else []):
        for n in nb.findall("node"):
            total += 1
            if not _THREE.match(n.text or ""):
                bad.append((n.get("id"), (n.text or "").strip()))
    if not bad:
        return []
    return [f"{len(bad)} of the deck's {total} <node> entries (first: id {bad[0][0]}, '{bad[0][1][:40]}') do not hold "
            f"three comma-separated numbers: FEBio reads a node as x,y,z and stops at the first such node with 'syntax "
            f"error (line N)', naming neither the node nor the separator ({_MEASURED}: '0;0;0', '0 0 0' and '0,0' "
            f"each stop it; '0, 0, 0' runs). Write each node as <node id=\"1\">x,y,z</node>."]


# A BODY LOAD FEBio REFUSES. FEBio 4 makes a <body_load> of the class its type names and reads each child tag as one of
# that class's parameters (FEBioLoadsSection4::ParseBodyLoad): a type it does not know stops it with 'tag "body_load"
# (line N) : invalid value for attribute "type"' (no type: 'missing attribute "type"'), a child the class has no
# parameter for with 'tag "<child>" (line N) : unrecognized tag', which name neither the types nor the tags it takes.
# The body-load types of FEBio's solid module (FEBioMech's registrations), and the parameters of the three a deck writes
# a force with: "body force" takes <force> (three numbers, or type="math" in X, Y, Z and t), "const" and "non-const" take
# <x>, <y>, <z>. Measured on this install, each one change away from a running slab deck: types "function",
# "body_force" and "gravity", and none, stop it; <fx> or <force> under "const", <x> or <solid> under "body force" and
# <x expr="..."/> under "non-const" ('invalid attribute "expr"') stop it; "body force" with <force type="math">, with
# plain numbers and with an lc, "const" with numbers and "non-const" with <x>, <y>, <z> (an lc on each) run.
_SOLID_BODY_LOADS = ("const", "non-const", "body force", "centrifugal", "point", "surface attraction", "mass damping",
                     "moving frame", "radial force", "axial force", "body force script")
_BODY_LOAD_PARAMS = {"body force": ("force",), "const": ("x", "y", "z"), "non-const": ("x", "y", "z")}
_BODY_FORCE_FORM = '<body_load type="body force"><force type="math">fx,fy,fz</force></body_load> (in X, Y, Z and t)'


def _body_loads_febio_refuses(root) -> list:
    mod = root.find("Module")
    solid = mod is not None and (mod.get("type") or "").strip() == "solid"
    out = []
    for lo in root.findall("Loads"):
        for bl in lo.findall("body_load"):
            ty = bl.get("type")
            name = f" '{bl.get('name')}'" if bl.get("name") else ""
            if ty is None:
                out.append(f"<body_load>{name} has no type: FEBio stops with 'tag \"body_load\" (line N) : missing "
                           f"attribute \"type\"' ({_MEASURED}). FEBio's form of a body force: {_BODY_FORCE_FORM}.")
                continue
            if solid and ty.strip() not in _SOLID_BODY_LOADS:
                out.append(f"<body_load type=\"{ty}\">: FEBio's solid module has no body load of that type and stops "
                           f"with 'tag \"body_load\" (line N) : invalid value for attribute \"type\"' ({_MEASURED}). Its "
                           f"types are {', '.join(repr(t) for t in _SOLID_BODY_LOADS)}; its form of a body force: "
                           f"{_BODY_FORCE_FORM}.")
                continue
            takes = _BODY_LOAD_PARAMS.get(ty.strip())
            if takes is None:
                continue
            extra = [c.tag for c in bl if c.tag not in takes]
            expr = [c.tag for c in bl if c.tag in takes and c.get("expr") is not None]
            if extra or expr:
                said = (f"FEBio stops with 'tag \"{extra[0]}\" (line N) : unrecognized tag'" if extra else
                        f"FEBio stops with 'tag \"{expr[0]}\" (line N) : invalid attribute \"expr\"'")
                out.append(f"<body_load type=\"{ty}\">{name} holds "
                           + (f"<{'>, <'.join(dict.fromkeys(extra))}>" if extra else f"<{expr[0]} expr=...>")
                           + f", and a \"{ty}\" body load takes {', '.join('<' + t + '>' for t in takes)} alone, each "
                           f"its value as the tag's text: {said} ({_MEASURED}). FEBio's form of a body force: "
                           f"{_BODY_FORCE_FORM}.")
    return out


# ── THE DATA A DECK STATES AGAINST THE PROBLEM'S ──────────────────────────────────────────────────────────────────────
# ONE RULE: a datum the deck states that the problem declares (config.json beside the deck, else the problem recorded at
# the session's start) is the problem's datum. The data of a FEBio
# deck that are read: the body force its body loads apply (body_force_findings), the nodal loads that stand for it
# (nodal_load_findings) and the elastic constants and relaxation of
# the materials its domains use (material_findings). Each is read as FEBio reads it, the problem as the catalogue reads
# it (_declared_problem), and the two are compared at one zero (THE ZERO, below); where they part, one sentence names the
# two values and where each was read, and writes no corrected deck. Where any part of a reading is uncertain, nothing is
# said: the check never names a datum it cannot read.
#
# THE ZERO, derived, of every comparison (the deck's value against the problem's): (1) and (2) for a load, (3) and
# (2) for a material's constant.
# (1) ROUNDING. Each evaluation, the deck's and the problem's, carries a running error bound (Higham 2002, sec. 3.3):
#     beside each value of its tree, a bound on its distance from the exact value of that tree, from the bounds of its
#     operands and one rounding of the result, u |v| with u = 2^-53, for +, -, *, / (a sum's bound is the sum of its
#     terms' bounds and their roundings, so where terms cancel the bound keeps their size while the value is small); for a
#     library function, its slope over the operand's interval times the operand's bound and _FN_ULP units in the last
#     place of the result; a printed number's conversion to a double, u |v| unless the double is the decimal; a
#     coordinate or a time, exact. Where the operand's interval holds a jump (sgn, H, step, fmod, atan2's cut), a pole or
#     a domain's edge, the bound is infinite and nothing is said at that point.
# (2) PRINTING. A number the deck prints with a decimal point or an exponent stands for any value printing gives it:
#     rounded, within half a unit of its last printed digit; cut, up to one unit nearer zero. So the value lies between
#     half a unit nearer zero and one unit farther from zero than the number printed (a printed zero: one unit either
#     way). The datum's change is bounded on each side by the sum of its one-sided changes, each number moved to either end
#     of its interval in turn (a first-order bound, exact where the datum is linear in each number, as a coefficient's
#     term is). An integer of a load (the integers of a rational coefficient, an exponent, a load curve's whole numbers)
#     is exact; a material constant written as an integer is printed to its units digit. The density FEBio multiplies a
#     force by is applied as written (the problem states none) and is not widened.
# The force the deck applies, widened on each side by its printing and its bound, is named where the problem's source,
# widened by its own bound, lies wholly outside it.
# (3) A MATERIAL'S CONSTANT is the double some arithmetic made of the problem's constants, and the deck does not show
#     that arithmetic: (1) cannot bound it. The catalogue's rule for two forms of one datum does, and the check calls it
#     (core.catalogue_inputs._forms_agree): |stated - computed| <= ((1 + kappa) u + gamma_2n) |computed|, the stated
#     number's own rounding, the rounding u of the numbers it was converted from, carried by the conversion's relative
#     condition numbers (kappa = sum_x |x df/dx / f|), and the conversion's n operations, evaluated by its writer and
#     here. Each of lam, mu, E and nu follows from two of the other three, so a constant of the deck has three
#     conversions (_CONVERSIONS): from lam and mu, with the condition numbers and the count the catalogue's
#     _inverse_forms_agree takes, and from the deck's other constant with mu or with lam. A number that is itself a
#     conversion's result (the other constant, from lam and mu; lam and mu, where the problem states E and nu) carries
#     that conversion's bound in place of u. kappa is the derivative of the conversion's text and n the count of its
#     operators (_conversion): no number is written by hand. A product g E has E's conversions with g's rounding
#     beside (condition number 1) and one operation more; t1, which the problem states itself, the identity (kappa 1,
#     n 0). The constant is named where no value its printed number stands for (2) agrees with the problem's under any
#     of its conversions. THE BOUND IS TAKEN IN ABSOLUTE FORM, continuous through zero (_forms_agree_carried, limit 39
#     of 26 Nov 2026): kappa |computed| is sum_x |df/dx| b_x, each number's bound b_x carried by the derivative itself,
#     which stays where the conversion's value is 0 (a nu of E / (2 mu) - 1 at lam = 0 lies one or two units of
#     roundoff from 0, and the relative room there is 0).
#
# WHAT THE ZERO MEANS FOR THE READER (stated limits): a number is judged to the digits it is printed with (0.3 stands for
# 0.36994 cut to one digit, and v 0.4 for 0.49952: near nu = 1/2 a printed v bounds lambda only to about 1/(1 - 2 nu)
# times its unit); the forces are compared at the 3-point Gauss-Legendre points of the box per coordinate and at FEBio's
# step times, so an error that vanishes there passes; a problem stated by regions is not judged. A material's constant
# is judged to the rounding of its worst-conditioned conversion: nu to about 15 (1 + nu) / nu unit roundoffs of itself
# (nu = E / (2 mu) - 1, a difference of numbers of size 1 + nu), E to about 7 / (1 - 2 nu) near nu = 1/2 (E from nu and
# lam); where the problem's constant is 0, to the rounding its conversions carry there (about 15 unit roundoffs for a
# nu of 0 from E / (2 mu) - 1), and E = 0, at which no conversion from lam and mu is defined, is not judged.
_U = 2.0 ** -53
# A LIBRARY FUNCTION rounds its result within a few units in the last place: glibc's table of known maximum errors lists
# at most a few for each function FEBio's math reads; measured here, numpy's exp, log, log10, sin, cos, tan, sinh, cosh,
# arctan, sqrt and power equal the C library's bit for bit on 200,000 points, and against 120-bit values exp and sin
# lie within 0.51, log10 within 1.6 and numpy's own tanh within 1.2 units in the last place. _FN_ULP bounds them all,
# one unit in the last place of v being at most 2 u |v|.
_FN_ULP = 8
_FN_REL = 2.0 * _FN_ULP * _U


def _np():
    import numpy as np
    return np


def _add_err(a, ea, b, eb, sign: float = 1.0):
    """(a + sign b, its bound) from a, b and their bounds: the operands' bounds and one rounding."""
    np = _np()
    v = np.add(a, b) if sign > 0 else np.subtract(a, b)
    return v, ea + eb + _U * np.abs(v)


def _mul_err(a, ea, b, eb):
    np = _np()
    v = np.multiply(a, b)
    return v, np.abs(a) * eb + np.abs(b) * ea + ea * eb + _U * np.abs(v)


def _div_err(a, ea, b, eb):
    """a / b: |a/b - a'/b'| <= (|a - a'| + |a'/b'| |b - b'|) / |b| <= (ea + |v| eb) / (|b'| - eb); infinite where b's
    interval reaches zero."""
    np = _np()
    v = np.divide(a, b)
    den = np.abs(b) - eb
    ok = den > 0
    e = np.where(ok, (ea + np.abs(v) * eb) / np.where(ok, den, 1.0), np.inf) + _U * np.abs(v)
    return v, e


def _pow_err(a, ea, b, eb):
    """a ^ b as the C library's pow (FEBio's ^ and pow): the slope over a's interval times ea, for an exact integer b;
    otherwise a must keep its sign positive over its interval, and b's slope v ln a enters with eb."""
    np = _np()
    a = np.asarray(a, float)
    ea = np.asarray(ea, float)
    v = np.power(a, b)
    lo = np.abs(a) - ea
    if np.ndim(b) == 0 and float(np.max(eb)) == 0.0 and float(b).is_integer():
        n = float(b)
        if n == 0:
            e = np.zeros_like(a)
        elif n > 0:
            e = abs(n) * np.power(np.abs(a) + ea, n - 1) * ea
        else:
            e = np.where(lo > 0, abs(n) * np.power(np.where(lo > 0, lo, 1.0), n - 1) * ea, np.inf)
    else:
        # a real power: a's interval must stay positive; over a in [a - ea, a + ea] and beta in [b - eb, b + eb], a^beta
        # is monotone in each, so its slopes are largest at the corners
        b = np.asarray(b, float)
        amin, amax = a - ea, a + ea
        pos = amin > 0
        sa, sb = np.where(pos, amin, 1.0), np.where(pos, amax, 1.0)
        corners = [(s_, b_) for s_ in (sa, sb) for b_ in (b - eb, b + eb)]
        slope_a = (np.abs(b) + eb) * np.maximum.reduce([np.power(s_, b_ - 1) for s_, b_ in corners])
        slope_b = np.maximum.reduce([np.power(s_, b_) for s_, b_ in corners]) * np.maximum(np.abs(np.log(sa)),
                                                                                         np.abs(np.log(sb)))
        e = np.where(pos, slope_a * ea + slope_b * eb, np.inf)
    return v, e + _FN_REL * np.abs(v)


def _f1_err(name: str, x, ex):
    """(value, bound) of FEBio's one-argument function `name` (FECore/MFunctions.cpp) at x with bound ex."""
    np = _np()
    x = np.asarray(x, float)
    ex = np.asarray(ex, float)
    lo, hi = x - ex, x + ex
    if name in ("csc", "sec", "cot"):                    # 1/sin, 1/cos, 1/tan: the function, then a division
        s, es = _f1_err({"csc": "sin", "sec": "cos", "cot": "tan"}[name], x, ex)
        return _div_err(1.0, 0.0, s, es)
    if name == "sgn":
        return np.where(x < 0, -1.0, 1.0), np.where((lo < 0) & (hi >= 0) & (ex > 0), 2.0, 0.0)
    if name == "H":
        return (np.where(x > 0, 1.0, np.where(x < 0, 0.0, 0.5)),
                np.where((lo <= 0) & (hi >= 0) & (ex > 0), 1.0, 0.0))
    if name == "step":
        return np.where(x < 0, 0.0, 1.0), np.where((lo < 0) & (hi >= 0) & (ex > 0), 1.0, 0.0)
    if name == "fl":
        return x, ex
    if name == "abs":
        return np.abs(x), ex
    if name == "sinc":
        v = np.where(x == 0, 1.0, np.sin(x) / np.where(x == 0, 1.0, x))
        return v, ex + (_FN_REL + _U) * np.abs(v)
    if name in ("erf", "erfc"):
        v = np.vectorize(getattr(math, name), otypes=[float])(x)
        return v, 2.0 / math.sqrt(math.pi) * ex + _FN_REL * np.abs(v)
    m = np.maximum(np.abs(lo), np.abs(hi))
    with np.errstate(all="ignore"):
        if name in ("sin", "cos"):
            v, slope = (np.sin(x) if name == "sin" else np.cos(x)), np.ones_like(x)
        elif name in ("atan", "tanh"):
            v, slope = (np.arctan(x) if name == "atan" else np.tanh(x)), np.ones_like(x)
        elif name == "tan":
            v = np.tan(x)
            same = np.floor((lo - np.pi / 2) / np.pi) == np.floor((hi - np.pi / 2) / np.pi)
            slope = np.where(same, 1.0 + np.maximum(np.tan(lo) ** 2, np.tan(hi) ** 2), np.inf)
        elif name in ("acos", "asin"):
            v = np.arccos(x) if name == "acos" else np.arcsin(x)
            slope = np.where(m < 1, 1.0 / np.sqrt(np.where(m < 1, 1.0 - m * m, 1.0)), np.inf)
        elif name in ("cosh", "sinh"):
            v, slope = (np.cosh(x) if name == "cosh" else np.sinh(x)), np.cosh(m)
        elif name == "acosh":
            v = np.arccosh(x)
            slope = np.where(lo > 1, 1.0 / np.sqrt(np.where(lo > 1, lo * lo - 1.0, 1.0)), np.inf)
        elif name in ("ln", "log"):
            v = np.log(x) if name == "ln" else np.log10(x)
            slope = np.where(lo > 0, 1.0 / np.where(lo > 0, lo, 1.0), np.inf) / (1.0 if name == "ln" else math.log(10))
        elif name == "exp":
            v, slope = np.exp(x), np.exp(hi)
        elif name == "sqrt":
            v = np.sqrt(x)
            # |sqrt(a) - sqrt(b)| <= sqrt(|a - b|), and <= |a - b| / (2 sqrt(lo)) where lo > 0
            e = np.where(lo > 0, np.minimum(ex / (2.0 * np.sqrt(np.where(lo > 0, lo, 1.0))), np.sqrt(ex)), np.sqrt(ex))
            return v, e + _U * np.abs(v)
        else:
            raise _NotRead
        e = np.where(ex > 0, slope * ex, 0.0)
    return v, e + _FN_REL * np.abs(v)


def _f2_err(name: str, a, ea, b, eb):
    """(value, bound) of FEBio's two-argument functions atan2(a, b), pow(a, b), mod(a, b) (C's atan2, pow, fmod)."""
    np = _np()
    a, b = np.asarray(a, float), np.asarray(b, float)
    ea, eb = np.asarray(ea, float), np.asarray(eb, float)
    if name == "pow":
        return _pow_err(a, ea, b, eb)
    with np.errstate(all="ignore"):
        if name == "atan2":
            v = np.arctan2(a, b)
            r, d = np.hypot(a, b), np.hypot(ea, eb)
            cut = (a - ea <= 0) & (a + ea >= 0) & (b - eb < 0) & ((ea > 0) | (eb > 0))
            ok = (r > d) & ~cut
            e = np.where(ok, ((np.abs(b) + eb) * ea + (np.abs(a) + ea) * eb) / np.where(ok, (r - d) ** 2, 1.0), np.inf)
            return v, e + _FN_REL * np.abs(v)
        # fmod: exact as computed; a jump of |b| wherever a / b crosses a nonzero integer within the operands' box
        v = np.fmod(a, b)
        corners = [(a + sa * ea) / (b + sb * eb) for sa in (-1, 1) for sb in (-1, 1)]
        qlo, qhi = np.minimum.reduce(corners), np.maximum.reduce(corners)
        holds_k = (np.floor(qhi) >= np.ceil(qlo)) & ~((np.ceil(qlo) == 0) & (np.floor(qhi) == 0))
        across = (np.abs(b) <= eb) | holds_k
        e = np.where(across & ((ea > 0) | (eb > 0)), np.inf, ea + np.abs(np.trunc(a / b)) * eb)
        return v, e


def _printed_offsets(tok: str, integer_unit: bool = False):
    """(lo, hi, conv) of a number as printed: the value it stands for lies in [v + lo, v + hi] (THE ZERO (2): half a unit
    of its last printed digit nearer zero, one unit farther; a printed zero one unit either way), conv the conversion
    of the decimal to a double (u |v|, 0 where the double is the decimal). An integer is exact, or with integer_unit
    (a material constant) printed to its units digit."""
    from decimal import Decimal, InvalidOperation
    s = tok.strip()
    v = float(s)
    try:
        conv = 0.0 if Decimal(s) == Decimal(v) else _U * abs(v)
    except InvalidOperation:
        conv = _U * abs(v)
    unit = _printed_unit(s)
    if unit is None:
        if not integer_unit:
            return 0.0, 0.0, conv
        unit = 1.0
    if v > 0:
        return -unit / 2.0, unit, conv
    if v < 0:
        return -unit, unit / 2.0, conv
    return -unit, unit, conv


# THE CONVERSIONS OF THE ELASTIC CONSTANTS (THE ZERO (3)), as Python reads them: E and nu each from lam and mu, from
# the other one with mu, and from the other one with lam; lam and mu from E and nu. A deck's E and v are the E and nu of
# this law, the three-dimensional one (FEIsotropicElastic, FENeoHookean).
# MEASURED on this install, in both deck checks alike: 16 textbook forms of the two constants, each printed by repr and
# with 17 to 12 digits, on 4500 materials (nu 0.4995 to 0.4999, nu 0.2 to 0.35, lam 300 to 800 with mu 150 to 2400): no
# constant named. On 30,000 materials of these kinds nu = E / (2 mu) - 1 lay up to 56 u nu from lam / (2 (lam + mu)),
# where the conversion from lam and mu alone has room for at most 9, and E = 3 K (1 - 2 nu) up to 4996 u E from E. On
# 264 materials with nu from 0.001 to 0.49999, the running error bound (1) of each form, with that of the check's own
# evaluation, takes at most 0.64 of the room (0.70 under plane stress). One constant 1e-3, 1e-6 or 1e-9 of itself off,
# written by repr, is named in each of 2000 decks; 1e-12 off, every nu, and every E but that of a nu above 0.4996.
_CONVERSIONS = {"E": ("mu*(3*lam + 2*mu)/(lam + mu)", "2*mu*(1 + nu)", "lam*(1 + nu)*(1 - 2*nu)/nu"),
                "nu": ("lam/(2*(lam + mu))", "E/(2*mu) - 1", "2*lam/(E + lam + sqrt(E**2 + 2*E*lam + 9*lam**2))"),
                "lam": ("E*nu/((1 + nu)*(1 - 2*nu))",), "mu": ("E/(2*(1 + nu))",)}


@functools.lru_cache(maxsize=None)
def _conversion(text: str) -> tuple:
    """(the constants a conversion's text reads, the magnitudes |df/dx| of its derivatives in them as one function of
    (lam, mu, E, nu), the count of its operators): the derivative of the text and the operators of the text."""
    import ast
    import sympy as sp
    names = ("lam", "mu", "E", "nu")
    sym = {n: sp.Symbol(n) for n in names}
    from core.safe_expr import sympy_function, to_sympy    # read and evaluated, never run (security rule 2)
    f = to_sympy(text, locals=sym)
    read = tuple(n for n in names if sym[n] in f.free_symbols)
    slope = sympy_function([sym[n] for n in names], [sp.Abs(sp.diff(f, sym[n])) for n in read], "math", cse=False)
    return read, slope, sum(isinstance(n, (ast.BinOp, ast.Call)) for n in ast.walk(ast.parse(text, mode="eval")))


def _conversions_of(law: dict, stated: dict) -> dict:
    """{"E": [(carried, n), ...], "nu": [...]}: what core.catalogue_inputs._forms_agree_carried takes for each conversion
    of a law's E and nu (THE ZERO (3)), in absolute form, continuous through zero: n, its count of operations, and
    carried, the rounding of the numbers it reads carried through it to first order in units of u, sum_x |df/dx| b_x,
    b_x the bound of the number x in units of u: |x| for a number the problem states, |x| + carried + gamma_2n / u |x|
    (_forms_agree_carried's own bound) for a converted one. Where the conversion's value is not zero, carried is its
    relative condition number times each number's relative bound times |f|, the relative form's room; where it is zero,
    that room was zero (limit 39). `stated`: the problem's lam and mu, or its E and nu, whose lam and mu are then
    conversions too. A conversion whose derivative is not finite at these constants is left out; {} where one from the
    stated numbers is."""
    from core import catalogue_inputs as CI
    names = ("lam", "mu", "E", "nu")
    at, bound = dict(stated), {x: abs(float(v)) for x, v in stated.items()}

    def of(text):
        """(carried, n) of one conversion at the constants held so far, or None"""
        read, slope, n = _conversion(text)
        try:
            a = sum(s_ * bound[x] for x, s_ in zip(read, slope(*(at.get(x, math.nan) for x in names))))
        except ArithmeticError:
            return None
        return (a, n) if math.isfinite(a) else None

    def convert(c, text):
        """of(text) for the constant c, whose value and bound are held for the conversions that read it"""
        an = of(text)
        if an is not None:
            at[c] = float(_py_eval(text, at)[0])
            bound[c] = abs(at[c]) + an[0] + CI._gamma(2 * an[1]) / CI._UNIT_ROUNDOFF * abs(at[c])
        return an
    try:
        if not all(convert(c, _CONVERSIONS[c][0]) for c in ("lam", "mu") if c not in stated):
            return {}
        out = {c: [convert(c, law[c][0])] for c in ("E", "nu")}       # from lam and mu
    except ArithmeticError:
        return {}
    if None in out["E"] + out["nu"]:
        return {}
    for c in ("E", "nu"):                                             # from the other constant with mu, and with lam
        out[c] += [kn for kn in map(of, law[c][1:]) if kn is not None]
    return out


def _departs(got, lo, hi, mu_got, want, conversions) -> bool:
    """THE ZERO (3)'s verdict on a material's constant: the deck's `got` (its printing room lo <= 0 <= hi; mu_got, the
    bound of what this check computed of it) against the problem's `want`: True where no value the deck's number stands
    for agrees with it, by core.catalogue_inputs._forms_agree_carried, under any of the constant's conversions
    [(carried, n)]."""
    from core import catalogue_inputs as CI
    if not conversions or not all(math.isfinite(x) for x in (got, lo, hi, mu_got, want)):
        return False
    near = min(max(want, got + lo - mu_got), got + hi + mu_got)       # the value it stands for nearest the problem's
    return not any(CI._forms_agree_carried(near, want, carried, n) for carried, n in conversions)


# ── THE BODY FORCE AGAINST THE PROBLEM'S SOURCE (25 Nov 2026) ───────────────────────────────────────────────────────
# A BODY FORCE IN FEBio IS NOT THE FORCE YOU WROTE (backends/febio/backend.py's body_force_trap and the grammar): FEBio
# applies minus the density times the force a body_load writes (FEElasticSolidDomain::BodyForce assembles
# -H density f J0; FEBio's own 'body force' plot variable prints minus the force, FEPlotBodyForce). MEASURED on recorded
# decks: four handed FEBio a force that was not minus the problem's source, though that fact had been served before each
# one's first FEBio run -- two with no minus at all and one with a time factor of which only the last term multiplied
# the load (a product written after a sum, 'a + b + c*-(...)'), each of the three a wrong result, and one with a minus
# on the first term of a polynomial only -- and no check compared the two. This one reads the deck's body loads as FEBio
# reads them and the source of the problem the side states as the catalogue reads it, evaluates both where FEBio applies
# the force, and names one point where they part, with the two values. Where any part of that reading is uncertain (an
# expression, a load, a load controller, the density, the step times, the problem), it says nothing: it never names a
# deck it cannot read.
#
# FEBio's MATH SYNTAX, as FECore/MObjBuilder.cpp reads it (FEBio 4.12.0, the source the febio4 of this install is built
# from): every white-space character is removed first (processStrings), and the text is copied into a buffer of 512
# characters (szcopy[512]: a longer text overruns it); then expr := term {(+|-) term}, term := power {(*|/) power},
# power := prim {^ prim}, prim := number | name | name(arguments) | -power | (expr) | |expr|. So ^ binds from the left
# (2^3^2 is (2^3)^2), and a unary minus takes the power after it (-X^2 is -(X^2), a*-b is a*(-b), 2^-X^2 is
# 2^(-(X^2))). The names a force reads are X, Y, Z (the reference coordinates) and t (the time) (FEMathExpression::Init),
# the constants pi, e and gamma, and the functions of init_function_lists as FECore/MFunctions.cpp defines them: log is
# log10 and ln the natural logarithm, fl(x) is x, sgn(0) is 1, H(0) is 0.5, step(0) is 1. MEASURED on this install
# (FEBio's 'body force' plot variable on four hex8 elements, its 6 printed digits): -X^2, 2^3^2*Y,
# -1*-71936*X^3*Y/42039, a time factor followed by *-(Y+1), log, ln, fl, sgn, H, step, max, avg, atan2, mod, pow, abs,
# |Y-1| and 2^-X^2 read as above; an lc on <force>, or on a non-const body load's <y>, scales it by its load controller
# (a loadcurve and a math controller alike); an lc on <body_load> itself is not read, the force applying in full at every
# time (FEBioLoadsSection4::ParseBodyLoad reads type, name and elem_set alone); two body loads add. Anything else -- a
# variable other than X, Y, Z, t, a matrix, a sequence, '=', ';', '!', a function this table does not hold, a text left
# over after the expression -- is not read here.
class _NotRead(Exception):
    """A part of the deck, or of an expression, that this check does not read as FEBio does: it says nothing."""


_LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")   # C's isalpha in the C locale
_DIGITS = frozenset("0123456789")
_C_SPACE = " \t\n\v\f\r"                                                      # C's isspace: what processStrings removes
_WHOLE_NUMBER = re.compile(r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")           # a number token atof reads to its end
_PLAIN_NUMBER = re.compile(r"\s*[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\s*$")
_CONSTANTS = {"pi": 3.1415926535897932385, "e": 2.7182818284590452354, "gamma": 0.57721566490153286061}
_F1_NAMES = frozenset(("cos", "sin", "tan", "csc", "sec", "cot", "acos", "asin", "atan", "cosh", "sinh", "tanh",
                       "acosh", "ln", "log", "exp", "sqrt", "abs", "sgn", "H", "step", "sinc", "fl", "erf", "erfc"))
_F2_NAMES = frozenset(("atan2", "pow", "mod"))
_FN_NAMES = frozenset(("max", "min", "avg"))


def _printed_unit(tok: str):
    """One unit in the last digit a number of the deck is printed with, 10^(its exponent - the digits after its decimal
    point), or None where it is exact as written: an integer (the integers of a rational coefficient, an exponent)."""
    mant, _e, ex = tok.strip().lstrip("+-").lower().partition("e")
    if "." not in mant and not _e:
        return None
    return 10.0 ** ((int(ex) if ex else 0) - len(mant.partition(".")[2]))


def _math_tokens(text: str) -> list:
    """The tokens FEBio's get_token reads from one expression after processStrings removed its white space: (kind,
    text) with kind 'num', 'name' or the operator character, ending in ('end', None). _NotRead for a text FEBio reads
    otherwise: a ';' substitution, 512 characters or more, a character get_token takes for another token, a number
    token atof reads to another end ('1e', '.', a hexadecimal '0x..'), a name that holds '.', '{' or '}'."""
    s = "".join(ch for ch in text or "" if ch not in _C_SPACE)
    if not s or ";" in s or len(s) >= 512:
        raise _NotRead
    out, i, n = [], 0, len(s)
    while i < n:
        ch = s[i]
        if ch in "^*/+-(),|":
            out.append((ch, None))
            i += 1
        elif ch in _DIGITS or ch == ".":
            j = i
            while j < n and s[j] in _DIGITS:
                j += 1
            if j < n and s[j] == ".":
                j += 1
                while j < n and s[j] in _DIGITS:
                    j += 1
            if j < n and s[j] in "eE":
                j += 1
                if j < n and s[j] in "+-":
                    j += 1
                while j < n and s[j] in _DIGITS:
                    j += 1
            if not _WHOLE_NUMBER.match(s[i:j]) or (j < n and s[j] in "xX"):
                raise _NotRead
            out.append(("num", s[i:j]))
            i = j
        elif ch in _LETTERS or ch == "_":
            j = i
            while j < n and (s[j] in _LETTERS or s[j] in _DIGITS or s[j] == "_"):
                j += 1
            if j < n and s[j] in ".{}":
                raise _NotRead
            out.append(("name", s[i:j]))
            i = j
        else:
            raise _NotRead                          # [ ] { } % ! ' : = $ or any other character
    return out + [("end", None)]


class _MathReader:
    """FEBio's recursive descent over one expression (MObjBuilder::create, expr, term, power, prim, func), building a
    tree whose numbers index `lits` [(value, lo, hi, conv): the double read, the interval of the value it stands for
    (_printed_offsets: an integer exact) and its conversion bound], so that the tree can be read again with a number
    changed. `names`: the variables the expression may read."""

    def __init__(self, text: str, names: tuple, lits: list):
        self.toks, self.k, self.names, self.lits = _math_tokens(text), 0, names, lits
        self.cur = ("end", None)
        self.uses_t = False

    def _get(self):
        self.cur = self.toks[min(self.k, len(self.toks) - 1)]
        self.k += 1
        return self.cur

    def tree(self):
        node = self._expr()
        if self.cur[0] != "end":
            raise _NotRead                          # a text left over after the expression
        return node

    def _expr(self):
        node = self._term()
        while self.cur[0] in ("+", "-"):
            node = (self.cur[0], node, self._term())
        return node

    def _term(self):
        node = self._power()
        while self.cur[0] in ("*", "/"):
            node = (self.cur[0], node, self._power())
        return node

    def _power(self):
        node = self._prim()
        while self.cur[0] == "^":
            node = ("^", node, self._prim())
        return node

    def _prim(self):
        kind, val = self._get()
        if kind == "num":
            self.lits.append((float(val),) + _printed_offsets(val))
            node = ("num", len(self.lits) - 1)
            self._get()
        elif kind == "name":
            self._get()
            if self.cur[0] == "(":
                node = self._func(val)
            elif val in _CONSTANTS:
                node = ("const", _CONSTANTS[val])
            elif val in self.names:
                node = ("var", val)
                self.uses_t = self.uses_t or val == "t"
            else:
                raise _NotRead
        elif kind == "-":
            node = ("neg", self._power())
        elif kind == "(":
            node = self._expr()
            if self.cur[0] != ")":
                raise _NotRead
            self._get()
        elif kind == "|":
            node = ("f1", "abs", self._expr())
            if self.cur[0] != "|":
                raise _NotRead
            self._get()
        else:
            raise _NotRead                          # FEBio: 'Token expected'
        return node

    def _func(self, name: str):
        # the current token is '(' (MObjBuilder::func: the n-, 1- and 2-argument tables in that order)
        if name in _FN_NAMES:
            args = [self._expr()]
            while self.cur[0] == ",":
                args.append(self._expr())
            node = ("fn", name, args)
        elif name in _F1_NAMES:
            node = ("f1", name, self._expr())
        elif name in _F2_NAMES:
            a = self._expr()
            if self.cur[0] != ",":
                raise _NotRead
            node = ("f2", name, a, self._expr())
        else:
            raise _NotRead                          # FEBio: 'Unknown function', or one this table does not hold
        if self.cur[0] != ")":
            raise _NotRead
        self._get()
        return node


def _math_eval(node, env: dict, lits: list, changed: dict):
    """(value, bound) of the tree at the points of `env` (numpy arrays of one shape): the value by the same double
    operations in the same order as FEBio's evaluation of its tree, the bound by THE ZERO (1); number i read as lits[i]
    or, where given, as changed[i]."""
    np = _np()
    kind = node[0]
    if kind == "num":
        i = node[1]
        if i in changed:
            return changed[i], _U * abs(changed[i])
        return lits[i][0], lits[i][3]
    if kind == "const":
        return node[1], _U * abs(node[1])
    if kind == "var":
        return env[node[1]], 0.0
    if kind == "neg":
        v, e = _math_eval(node[1], env, lits, changed)
        return np.negative(v), e
    if kind in ("+", "-", "*", "/", "^"):
        a, ea = _math_eval(node[1], env, lits, changed)
        b, eb = _math_eval(node[2], env, lits, changed)
        if kind in ("+", "-"):
            return _add_err(a, ea, b, eb, 1.0 if kind == "+" else -1.0)
        return {"*": _mul_err, "/": _div_err, "^": _pow_err}[kind](a, ea, b, eb)
    if kind == "fn":
        vals = [_math_eval(a, env, lits, changed) for a in node[2]]
        v, e = np.asarray(vals[0][0], float), np.asarray(vals[0][1], float)
        if node[1] in ("max", "min"):               # FECore/MFunctions.cpp fmax, fmin: within the largest bound
            for w, ew in vals[1:]:
                w = np.asarray(w, float)
                v = np.where(w > v, w, v) if node[1] == "max" else np.where(w < v, w, v)
                e = np.maximum(e, ew)
            return v, e
        for w, ew in vals[1:]:                      # avg: the sum, then one division
            v, e = _add_err(v, e, w, ew)
        return _div_err(v, e, float(len(vals)), 0.0)
    x, ex = _math_eval(node[2], env, lits, changed)
    if kind == "f2":
        y, ey = _math_eval(node[3], env, lits, changed)
        return _f2_err(node[1], x, ex, y, ey)
    return _f1_err(node[1], x, ex)


def _math_value(node, env: dict, lits: list, changed: dict):
    """The tree's value at the points of `env` (_math_eval, its bound left aside)."""
    return _math_eval(node, env, lits, changed)[0]


def _vec3_pieces(text: str) -> list:
    """The three components of a vec3 text as FEMathValueVec3::Init splits it, at the commas outside (), [] and {};
    _NotRead unless there are exactly three."""
    out, cur, depth = [], [], 0
    for ch in text or "":
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
            continue
        depth += (ch in "([{") - (ch in ")]}")
        cur.append(ch)
    out.append("".join(cur))
    if len(out) != 3:
        raise _NotRead
    return out


def _body_loads(root) -> list:
    """[(body_load name, [(expression text, lc or None) for x, y, z])] of every <body_load> in <Loads>, as FEBio reads
    it: a "body force" with <force type="math"> (or three plain numbers), a "non-const" with <x>, <y>, <z> (each an
    expression or a number), a "const" with three numbers. _NotRead for any other body load, one on an elem_set (a part
    of the mesh), a force read from a map, and a deck that also loads nodes (its body force is then not its whole
    load)."""
    loads = []
    for lo in root.findall("Loads"):
        if lo.find("nodal_load") is not None:
            raise _NotRead
        for bl in lo.findall("body_load"):
            ty = (bl.get("type") or "").strip()
            name = bl.get("name") or ty
            if bl.get("elem_set") is not None:
                raise _NotRead
            if ty == "body force":
                f = bl.find("force")
                if f is None:
                    raise _NotRead
                vt = (f.get("type") or "").strip()
                pieces = _vec3_pieces(f.text)
                if vt != "math" and not (vt in ("", "const") and all(_PLAIN_NUMBER.match(p) for p in pieces)):
                    raise _NotRead
                loads.append((name, [(p, f.get("lc")) for p in pieces]))
            elif ty in ("non-const", "const"):
                comps = []
                for tag in ("x", "y", "z"):
                    el = bl.find(tag)
                    if el is None:
                        raise _NotRead
                    et = (el.get("type") or "").strip()
                    if ty == "const" or et == "const":
                        if et not in ("", "const") or not _PLAIN_NUMBER.match(el.text or ""):
                            raise _NotRead
                    elif et not in ("", "math"):
                        raise _NotRead
                    comps.append((el.text or "", el.get("lc")))
                loads.append((name, comps))
            else:
                raise _NotRead
    return loads


def _curve_eval(time: float, xs: list, ys: list, interp: str, ext: str):
    """(value, bound) of FECore/PointCurve.cpp's value(time) of a LINEAR or STEP curve, extended CONSTANT or EXTRAPOLATE
    (ExtendValue; binarySearch: the first point whose time exceeds `time`); xs, ys [(value, bound)]. A STEP curve, or a
    curve's end, within its point's bound of `time` leaves the value unread (an infinite bound)."""
    n = len(xs)
    X = [v for v, _e in xs]
    if n == 1:
        return ys[0]
    N = n - 1
    if interp == "STEP" and any(e > 0 and abs(time - v) <= e for v, e in xs):
        return ys[0][0], math.inf
    if time == X[0]:
        return ys[0]
    if time == X[N]:
        return ys[N]

    def seg(a, b):
        (ya, eya), (yb, eyb), (xa, exa), (xb, exb) = ys[a], ys[b], xs[a], xs[b]
        dy = _add_err(yb, eyb, ya, eya, -1.0)
        dt = _add_err(time, 0.0, xa, exa, -1.0)
        dx = _add_err(xb, exb, xa, exa, -1.0)
        q = _div_err(*_mul_err(*dy, *dt), *dx)
        v, e = _add_err(ya, eya, *q)
        return float(v), float(e)
    if time < X[0] or time > X[N]:
        if 0.001 * (X[N] - X[0]) == 0:
            return ys[0]
        if ext == "CONSTANT" or interp == "STEP":
            return ys[0] if time < X[0] else ys[N]
        return seg(*((0, 1) if time < X[0] else (N - 1, N)))
    lo, hi = 0, N
    while lo <= hi:
        mid = lo + (hi - lo) // 2
        if X[mid] <= time:
            lo = mid + 1
        else:
            hi = mid - 1
    if interp == "STEP":
        return ys[lo]
    return seg(lo - 1, lo)


def _controller(root, lc: str, lits: list):
    """Load controller `lc` as FEBio evaluates it, a function (times, changed) -> (its values, their bounds), its numbers
    added to `lits`: a loadcurve (LINEAR or STEP, extend CONSTANT or EXTRAPOLATE; FEBio's defaults LINEAR and CONSTANT)
    of <pt> points, or a math controller in t alone (FEMathController). _NotRead for any other."""
    np = _np()
    found = [c for ld in root.findall("LoadData") for c in ld.findall("load_controller")
             if (c.get("id") or "").strip() == str(lc).strip()]
    if len(found) != 1:
        raise _NotRead
    c = found[0]
    ty = (c.get("type") or "").strip()
    if ty == "math":
        if c.find("var") is not None:
            raise _NotRead
        # the expression in a <math> tag, or the controller's own text where it holds no tag (ReadParameterList;
        # measured: the two decks give one node log, byte for byte)
        node = _MathReader((c.findtext("math") if len(c) else c.text) or "", ("t",), lits).tree()
        return lambda t, changed: _math_eval(node, {"t": t}, lits, changed)
    interp = (c.findtext("interpolate") or "LINEAR").strip()
    ext = (c.findtext("extend") or "CONSTANT").strip()
    pts = c.find("points")
    if (ty != "loadcurve" or interp not in ("LINEAR", "STEP") or ext not in ("CONSTANT", "EXTRAPOLATE")
            or pts is None or (pts.text or "").strip() or not len(pts) or any(p.tag != "pt" for p in pts)):
        raise _NotRead
    at = []
    for p in pts:
        two = (p.text or "").split(",")
        if len(two) != 2 or not all(_PLAIN_NUMBER.match(v) for v in two):
            raise _NotRead
        at.append((len(lits), len(lits) + 1))
        lits.extend((float(v),) + _printed_offsets(v) for v in two)
    xs = [lits[i][0] for i, _ in at]
    if any(b <= a for a, b in zip(xs, xs[1:])):
        raise _NotRead

    def value(t, changed):
        def read(i):
            return (changed[i], _U * abs(changed[i])) if i in changed else (lits[i][0], lits[i][3])
        x = [read(i) for i, _ in at]
        y = [read(j) for _, j in at]
        ve = [_curve_eval(float(s), x, y, interp, ext) for s in np.atleast_1d(t)]
        return np.array([v for v, _e in ve], float), np.array([e for _v, e in ve], float)
    return value


def _deck_density(root) -> float:
    """The density FEBio multiplies the force by (FESolidMaterial::Density of the domain's material): the <density>
    each <material> of the deck writes as its own (a child material's is not read; 1 where none is written,
    FESolidMaterial's default), where all of them write one number; _NotRead otherwise."""
    mats = [m for ms in root.findall("Material") for m in ms.findall("material")]
    if not mats:
        raise _NotRead
    vals = set()
    for m in mats:
        d = m.find("density")
        if d is None:
            vals.add(1.0)
        elif d.attrib or not _PLAIN_NUMBER.match(d.text or ""):
            raise _NotRead
        else:
            vals.add(float(d.text))
    if len(vals) != 1:
        raise _NotRead
    return vals.pop()


def _step_times(root):
    """The times FEBio applies the loads at: its steps t = n step_size, n = 1 .. time_steps of <Control>; _NotRead where
    the deck has <Step> sections or does not write both numbers."""
    np = _np()
    ctrl = root.find("Control")
    if root.find("Step") is not None or ctrl is None:
        raise _NotRead
    try:
        n = int((ctrl.findtext("time_steps") or "").strip())
        dt = float((ctrl.findtext("step_size") or "").strip())
    except ValueError:
        raise _NotRead from None
    if n <= 0 or not (dt > 0 and math.isfinite(dt)):
        raise _NotRead
    return np.arange(1, n + 1) * dt


def _declared_problem(path):
    """THE PROBLEM OF THE SIDE WHOSE FOLDER HOLDS THE DECK, read by the catalogue's one reader (core.catalogue_inputs
    read_config, as read_sides reads every side): the side's config.json's keys of the problem's format, provided they
    state the problem supplied at the session's start, or the side's problem files on disk, unchanged
    (declared_problem_why). WHERE THE DECK'S FOLDER HOLDS NO config.json, OR ONE THAT DOES NOT STATE THAT PROBLEM, the
    problem recorded at the session's start (core.problem_record) that is the folder's by the catalogue's rule
    (catalogue_inputs._supplied_of: the problem file beside the deck names it, else the folder's name, else the one
    supplied problem no side claims), read as recorded. Until then a deck beside no config.json was judged against no
    problem: measured on the final decks of recorded FEBio runs kept in level folders, results/ and side_A/, a force
    without its minus, a constant force and a force whose time factor multiplied one term were not named, and read
    against the recorded problem they are, while no deck whose field is right is named.
    (the catalogue Side, where its problem was read: "config.json" or "<problem file> as supplied at the session's
    start"), or (None, "") where its problem is not determined."""
    import json
    from core import catalogue_inputs as CI
    from core import problem_record as PR
    folder = Path(path).parent
    try:
        raw = json.loads((folder / "config.json").read_text() or "{}")
    except Exception:                                   # noqa: BLE001
        raw = {}
    side = CI.Side(name=folder.name, dir=folder)
    CI.read_config(side, raw if isinstance(raw, dict) else {})
    if not side.problem_why:
        return side, "config.json"
    _wd, rec = PR.session_of(folder)
    if not rec:
        return None, ""
    sup, _why = CI._supplied_of(rec, folder)
    if sup is None or not isinstance(sup.content, dict):
        return None, ""
    side = CI.Side(name=folder.name, dir=folder)
    CI.read_config(side, dict(sup.content))            # its keys as recorded; a problem file on disk changes nothing
    return side, f"{sup.name} as supplied at the session's start"


def _two_numbers(a: float, b: float) -> tuple:
    """a and b printed with the fewest significant digits, 6 or more, that tell them apart."""
    for d in range(6, 18):
        sa, sb = f"{a:.{d}g}", f"{b:.{d}g}"
        if sa != sb:
            return sa, sb
    return repr(float(a)), repr(float(b))


# THE PROBLEM'S SOURCE, WITH ITS BOUND. The catalogue evaluates a source as Python evaluates its text
# (pde_consistency._eval_expr: ^ read as **, numpy for x, y, z, a float t). _py_eval walks the same tree with the same
# operations and carries THE ZERO (1)'s bound beside each value: Python integers exact (their +, -, * and ** with a
# non-negative exponent stay integers), a float literal's conversion, pi and e as the doubles near them. Any other node
# (a name or a function the reader does not hold, a comparison, an attribute) is not read.
_PY_F1 = {"sin": "sin", "cos": "cos", "exp": "exp", "log": "ln", "sqrt": "sqrt", "tan": "tan", "tanh": "tanh",
          "sinh": "sinh", "cosh": "cosh", "abs": "abs", "Abs": "abs"}


def _py_eval(text: str, env: dict):
    import ast
    from decimal import Decimal
    src = str(text).replace("^", "**")
    tree = ast.parse(src, mode="eval")

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            if isinstance(n.value, int):
                return n.value, 0.0
            seg = ast.get_source_segment(src, n) or repr(n.value)
            try:
                exact = Decimal(seg) == Decimal(n.value)
            except Exception:                           # noqa: BLE001
                exact = False
            return n.value, 0.0 if exact else _U * abs(n.value)
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id], 0.0
            if n.id in ("pi", "e"):
                v = math.pi if n.id == "pi" else math.e
                return v, _U * abs(v)
            raise _NotRead
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v, e = ev(n.operand)
            return (-v if isinstance(n.op, ast.USub) else +v), e
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            a, ea = ev(n.left)
            b, eb = ev(n.right)
            if isinstance(n.op, ast.Pow) and isinstance(a, int) and isinstance(b, int) and abs(b) > 10_000 \
                    and a not in (0, 1, -1):
                raise _NotRead                          # a power no deck needs and no server should compute
            if isinstance(a, int) and isinstance(b, int) and not isinstance(n.op, ast.Div) and not (
                    isinstance(n.op, ast.Pow) and b < 0):
                v = {ast.Add: a + b, ast.Sub: a - b, ast.Mult: a * b}[type(n.op)] if not isinstance(n.op, ast.Pow) \
                    else a ** b
                return v, 0.0
            ea = ea + (_U * abs(a) if isinstance(a, int) and abs(a) > 2 ** 53 else 0.0)
            eb = eb + (_U * abs(b) if isinstance(b, int) and abs(b) > 2 ** 53 else 0.0)
            if isinstance(n.op, ast.Add):
                return _py_round(a + b, ea + eb)
            if isinstance(n.op, ast.Sub):
                return _py_round(a - b, ea + eb)
            if isinstance(n.op, ast.Mult):
                v = a * b
                return v, _np().abs(a) * eb + _np().abs(b) * ea + ea * eb + _U * _np().abs(v)
            if isinstance(n.op, ast.Div):
                v, e = _div_err(a, ea, b, eb)
                return a / b, e
            v = a ** b
            _pv, e = _pow_err(a, ea, b, eb)
            return v, e
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _PY_F1 and len(n.args) == 1
                and not n.keywords):
            x, ex = ev(n.args[0])
            fn = {"sin": _np().sin, "cos": _np().cos, "exp": _np().exp, "log": _np().log, "sqrt": _np().sqrt,
                  "tan": _np().tan, "tanh": _np().tanh, "sinh": _np().sinh, "cosh": _np().cosh, "abs": _np().abs,
                  "Abs": _np().abs}[n.func.id]
            _v, e = _f1_err(_PY_F1[n.func.id], x, ex)
            return fn(x), e
        raise _NotRead
    return ev(tree.body)


def _py_round(v, e):
    return v, e + _U * _np().abs(v)


def body_force_findings(root, path) -> list:
    """The body force the deck applies (FEBio's rule: minus the density times the force its body loads write) against
    the source of the problem the side states, where FEBio applies it: one finding naming a component, a point and the
    two values where they part, and where no one number times the source is the force applied (_no_multiple), the range
    of their ratio; [] where they agree, or where the deck or the problem is not read as FEBio and the catalogue read
    them (a check that cannot read says nothing, and never stops the lint)."""
    try:
        return _body_force_findings(root, path)
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


def _body_force_findings(root, path) -> list:
    np = _np()
    from core import catalogue_inputs as CI
    from tools.interface_stats import gauss_rule
    from tools.pde_consistency import datum_at, stated
    loads = _body_loads(root)
    if not loads:
        return []
    side, _src = _declared_problem(path)
    if side is None:
        return []
    dim = CI.declared_dimension(side)
    comps = [c for c in "xyz"[:dim or 0] if stated(side.cfg, f"source_u{c}")]
    dom, _why = CI._domain_of(side, dim) if comps else (None, "")
    if not dom or dom[0] != "box":
        return []
    rho = _deck_density(root)
    lits: list = []
    names = ("X", "Y", "Z", "t") if dim == 3 else ("X", "Y", "t")     # a 2-D problem's force reads no Z
    terms, uses_t, scaled = [], False, False
    for _name, pieces in loads:
        trees, ctrls = {}, {}
        for c in comps:
            text, lc = pieces["xyz".index(c)]
            rd = _MathReader(text, names, lits)
            trees[c] = rd.tree()
            ctrls[c] = _controller(root, lc, lits) if lc is not None else None
            uses_t = uses_t or rd.uses_t or lc is not None
            scaled = scaled or lc is not None
        terms.append((trees, ctrls))
    # WHERE THE TWO ARE COMPARED. SETTING (decides only where the forces are compared, never whether a departure at a
    # point is real; chosen, not derived): the 3-point Gauss-Legendre points of the problem's box in each coordinate
    # (interface_stats.gauss_rule of a linear cell: 9 points in 2-D, 27 in 3-D); in time, every step time FEBio applies
    # the load at within the problem's interval (a transient problem), else its last step, the state a steady problem's
    # result is (where the deck's force reads t or a load controller). An error that vanishes at these points passes.
    box = np.asarray(dom[1], float)
    R, _w = gauss_rule((dim, 4 if dim == 2 else 8), 1)
    P = box[:, 0] + R * (box[:, 1] - box[:, 0])
    transient = CI._transient(side)
    if transient:
        t0, t1 = float(side.cfg.get("t0") or 0.0), float(side.cfg["t_end"])
        steps = _step_times(root)
        # the interval's ends at the floating-point zero of the times' own scale (REL_FLOOR, interface_stats)
        e = REL_FLOOR * max(abs(t0), abs(t1))
        times = steps[(steps >= t0 - e) & (steps <= t1 + e)]
    else:
        times = _step_times(root)[-1:] if uses_t else np.zeros(1)
    if not len(times):
        return []
    PP = np.tile(P, (len(times), 1))
    TT = np.repeat(np.asarray(times, float), len(P))
    env = {"X": PP[:, 0], "Y": PP[:, 1], "Z": PP[:, 2] if dim == 3 else np.zeros(len(PP)), "t": TT}

    def applied(c, changed):
        """(minus the density times the sum of the body loads' component c, its bound) at the points."""
        tot = etot = None
        for trees, ctrls in terms:
            v, e = _math_eval(trees[c], env, lits, changed)
            v = np.broadcast_to(np.asarray(v, float), TT.shape)
            e = np.broadcast_to(np.asarray(e, float), TT.shape)
            if ctrls[c] is not None:
                v, e = _mul_err(v, e, *ctrls[c](TT, changed))
            tot, etot = (v, e) if tot is None else _add_err(tot, etot, v, e)
        return _mul_err(-rho, 0.0, tot, etot)

    with np.errstate(all="ignore"):
        for c in comps:
            app, mu_app = applied(c, {})
            src_parts, mu_parts = [], []
            for t in times:
                tt = float(t) if transient else None
                src_parts.append(np.broadcast_to(np.asarray(datum_at(side.cfg, f"source_u{c}", P, t=tt), float),
                                                 (len(P),)))
                benv = {n: P[:, k] for k, n in enumerate("xyz"[:dim])}
                if tt is not None:
                    benv["t"] = tt
                sv, se = _py_eval(side.cfg[f"source_u{c}"], benv)
                # the bound of the catalogue's evaluation; its value is datum_at's (the one reader), which _py_eval's
                # walk of the same tree repeats
                mu_parts.append(np.broadcast_to(np.asarray(se, float) + np.abs(np.asarray(sv, float) - src_parts[-1]),
                                                (len(P),)))
            src, mu_src = np.concatenate(src_parts), np.concatenate(mu_parts)
            if not (np.all(np.isfinite(app)) and np.all(np.isfinite(src))):
                return []
            # THE ZERO (2): each printed number moved to either end of its interval in turn (_one_sided)
            up, down = _one_sided(lits, applied, c, app, mu_app)
            dev_lo, dev_hi = app - down - mu_app, app + up + mu_app
            bad = np.isfinite(dev_lo) & np.isfinite(dev_hi) & np.isfinite(mu_src) & (
                (src + mu_src < dev_lo) | (src - mu_src > dev_hi))
            if not np.any(bad):
                continue
            gap = np.abs(app - src)
            k = int(np.argmax(np.where(bad, gap, -1.0)))
            where = (f"({', '.join('xyz'[:dim])}) = ({', '.join(f'{PP[k, j]:.6g}' for j in range(dim))})"
                     + (f", t = {TT[k]:.6g}" if (transient or uses_t) else ""))
            a_s, b_s = _two_numbers(float(app[k]), float(src[k]))
            kind = ""
            ratio = _no_multiple(app, dev_lo, dev_hi, src, mu_src)
            if ratio is not None:
                args = list("xyz"[:dim]) + (["t"] if (transient or uses_t) else [])
                kind = (f"; the ratio of the two runs from {ratio[0]:.6g} to {ratio[1]:.6g} over {len(P)} points of "
                        f"the domain{f' and {len(times)} step times' if len(times) > 1 else ''}, so the force this "
                        f"deck applies is not the source times one number, as a wrong sign or density makes it, but "
                        f"another function of {', '.join(args[:-1])} and {args[-1]}")
            return [f"At {where}, the {c} component of the body force this deck applies is {a_s}, and the problem's "
                    f"source_u{c} there is {b_s}{kind} (FEBio applies minus the density {rho:g} times the force "
                    f"written in each body_load{', scaled by its load controller' if scaled else ''}: A BODY FORCE IN "
                    f"FEBio IS NOT THE FORCE YOU WROTE)."]
    return []


def _no_multiple(app, lo, hi, src, mu_src):
    """THE FORCE IS NO CONSTANT MULTIPLE OF THE SOURCE: (the least, the greatest ratio app / src) where no one number c
    makes c times the source the force applied at every point compared, else None. Measured on this install's FEBio
    4.12: a viscoelastic slab deck whose source's time factor was written without its parentheses applies a force whose
    ratio to the source runs from -152 to 76 over the points and step times compared (its field is off the problem's
    solution by 6.75 times that solution's size); the same deck with the factor in its parentheses, and the decks of
    that problem whose force is the source's, 1 at every one. A force with no minus is -1 times the source everywhere,
    one over a density left out rho times: one number, said as before without this. At each point
    whose source's sign its bound decides (src - mu_src > 0 or src + mu_src < 0), the c that take a value within the
    source's bound [src - mu_src, src + mu_src] into the applied force's [lo, hi] (THE ZERO (1) and (2) of the
    comparison) form one interval; where the intervals of all such points share no c, no one number does. A point whose
    source's bound holds 0, or whose bounds are not finite, decides nothing and is left out."""
    np = _np()
    s_lo, s_hi = src - mu_src, src + mu_src
    pos, neg = s_lo > 0, s_hi < 0
    keep = (pos | neg) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(s_lo) & np.isfinite(s_hi)
    if not np.any(keep):
        return None
    with np.errstate(all="ignore"):
        a_lo, a_hi, b_lo, b_hi = lo / s_lo, lo / s_hi, hi / s_lo, hi / s_hi
        # c s in [lo, hi] for some s of the bound: c in [lo / s, hi / s] where s > 0, in [hi / s, lo / s] where s < 0
        c_lo = np.where(pos, np.minimum(a_lo, a_hi), np.minimum(b_lo, b_hi))[keep]
        c_hi = np.where(pos, np.maximum(b_lo, b_hi), np.maximum(a_lo, a_hi))[keep]
        if np.max(c_lo) <= np.min(c_hi):
            return None
        r = (np.asarray(app, float) / np.asarray(src, float))[keep]
    return float(np.min(r)), float(np.max(r))


def _one_sided(lits: list, applied, c, app, mu_app):
    """THE ZERO (2) of a datum evaluated by `applied(c, changed)` -> (value, bound): (up, down), the sums over the printed
    numbers of the largest one-sided change upward and downward, each number moved to either end of its interval in
    turn, a nonzero change carrying the bounds of the two evaluations it is the difference of."""
    np = _np()
    up, down = np.zeros_like(np.asarray(app, float)), np.zeros_like(np.asarray(app, float))
    for i, (v, lo, hi, _conv) in enumerate(lits):
        if lo == 0.0 and hi == 0.0:
            continue
        best_up, best_down = np.zeros_like(up), np.zeros_like(down)
        for off in (lo, hi):
            moved, mu_moved = applied(c, {i: v + off})
            ch = np.asarray(moved, float) - app
            slack = np.where(ch != 0, mu_moved + mu_app, 0.0)
            best_up = np.maximum(best_up, np.where(ch > 0, ch + slack, 0.0))
            best_down = np.maximum(best_down, np.where(ch < 0, -ch + slack, 0.0))
        up, down = up + best_up, down + best_down
    return up, down


# ── THE NAMES AN EXPRESSION READS (4 Dec 2026) ──────────────────────────────────────────────────────────────────────
# FEBio reads the expressions of its loads, boundary conditions and materials alike (FEMathExpression::Init), and a name
# it does not know stops it before it solves. MEASURED on this install, each one change away from a running deck: T,
# time, x, y, PI, E and density in a body force, T in a nodal load's value and scale, in a pressure, in a prescribed
# displacement and in a material's E and density, each stop it ('Don't understand variable name "T" in math
# expression.', then 'Load 1 (<unnamed>) failed to initialize', 'Model initialization failed'); a <Globals> constant T
# or variable T changes nothing (the variable is known as fem.T); a function it does not know (eXp, SIN, sign, arctan,
# Heaviside) stops it with no name at all ('Load 1 (<unnamed>) failed to initialize'), and so does any variable but t in
# a load controller's expression. What an expression knows: X, Y, Z and t, the constants and functions of its parser
# (FECore/MObjBuilder.cpp, init_function_lists), a scalar map of the deck's <MeshData>, and the parameters of its own
# class: the E of a material may read v and density, and the <x> of a "non-const" load that reads x, y or z reads the
# load's own components, not coordinates (measured: one that reads the empty <y> applies nothing, one that reads itself
# crashes FEBio, SIGSEGV). Measured on recorded FEBio runs: one gave up on "T" for the time, with the name in its log
# and no word of what FEBio's time is called, and eight met x or y pasted from the problem's own source.
_VARIABLES, _NAMED = ("X", "Y", "Z", "t"), ("pi", "e", "gamma", "_inf_")
_FUNCTIONS = _F1_NAMES | _F2_NAMES | _FN_NAMES | {"fac", "tgamma", "Tn", "binomial"}
_SYMBOLIC = frozenset(("transpose", "trace", "det", "inverse", "derive", "replace", "taylor", "integrate", "expand",
                       "simplify", "solve", "collect", "identity", "mdiag"))      # of matrices and formulas: known
# the classes whose expressions are read: {a parameter an expression sets: its components}, the class's other parameters
_ELASTIC = ({"E": 1, "v": 1, "density": 1}, ())
_EXPRESSIONS = {"body force": ({"force": 3}, ()), "non-const": ({"x": 1, "y": 1, "z": 1}, ()),
                "nodal_force": ({"value": 3}, ("relative", "shell_bottom")),
                "nodal_load": ({"scale": 1}, ("relative", "dof")),
                "pressure": ({"pressure": 1}, ("symmetric_stiffness", "linear", "shell_bottom")),
                "prescribed displacement": ({"value": 1}, ("relative", "dof")),
                "isotropic elastic": _ELASTIC, "neo-Hookean": _ELASTIC}


def _unknown_names(text: str, known) -> tuple:
    """(the variables, the functions) an expression reads that FEBio does not know, in their order; two empty lists
    where the text is not read as FEBio reads it."""
    try:
        toks = _math_tokens(text)
    except _NotRead:
        return [], []
    names = [(v, after == "(") for (kind, v), (after, _v) in zip(toks, toks[1:]) if kind == "name"]
    return (list(dict.fromkeys(v for v, call in names if not call and v not in known)),
            list(dict.fromkeys(v for v, call in names if call and v not in _FUNCTIONS | _SYMBOLIC)))


def unknown_name_findings(root, deck) -> list:
    """Each load, condition, material or load controller whose expression reads a name FEBio does not know (above), with
    the names it does know."""
    out, functions = [], f"Its functions are {', '.join(sorted(_FUNCTIONS, key=str.lower))}."
    stops = f"and FEBio stops before it solves ('Model initialization failed'; {_MEASURED})"
    for el in (e for t in ("Loads", "Boundary", "Material") for sec in root.iter(t) for e in sec.iter()):
        ty = el.get("type")
        if ty not in _EXPRESSIONS:
            continue
        params, others = _EXPRESSIONS[ty]
        own = params if ty == "non-const" else ()           # x, y and z there: its components, not coordinates
        known = {*_VARIABLES, *_NAMED, *deck.maps, *others, *(p_ for p_ in params if p_ not in own)}
        at: dict = {}                                       # (a function?, its own component?) -> (names, their tags)
        for tag, n in params.items():
            for v in el.findall(tag):
                text = v.text or ""
                if v.get("type") != "math" and not (v.get("type") is None and n == 1 and _num(text) is None):
                    continue                                # no expression: a number, a table or a vector
                try:
                    pieces = _vec3_pieces(text) if n == 3 else [text]
                except _NotRead:
                    continue
                for variables, called in (_unknown_names(q, known) for q in pieces):
                    for name, call in [(v_, False) for v_ in variables] + [(f, True) for f in called]:
                        names, tags = at.setdefault((call, name in own and not call), ({}, {}))
                        names[name] = tags[f"<{tag}>"] = None
        label = f"{el.tag} '{el.get('name') or ty}'"
        for (call, component), (names, tags) in at.items():
            said = ", ".join(f"{n_}(...)" if call else n_ for n_ in names)
            reads = f"{label} {'calls' if call else 'reads'} {said} in its {', '.join(tags)}"
            if component:
                out.append(f"{reads}: in a \"non-const\" load x, y and z are the load's own components, not "
                           f"coordinates, and FEBio applies what they hold, or crashes ({_MEASURED}). The coordinates "
                           f"are X, Y and Z.")
            else:
                out.append(f"{reads}, which FEBio's math does not know, {stops}. " + (functions if call else (
                    "It knows X, Y and Z (the coordinates), t (the time), pi, e and gamma.")))
    for c in root.iter("load_controller"):
        if (c.get("type") or "").strip() == "math" and c.find("var") is None:
            read, called = _unknown_names((c.findtext("math") if len(c) else c.text) or "", {"t", *_NAMED})
            if read or called:
                said = ", ".join(read + [f"{f}(...)" for f in called])
                out.append(f"load_controller '{c.get('id')}' reads {said} in its expression, which FEBio does not know "
                           f"there, {stops}. A controller's expression knows t (the time), pi, e and gamma."
                           + (f" {functions}" if called else ""))
    return out


# ── THE HELD BOUNDARY AGAINST THE PROBLEM'S BOUNDARY DATA (4 Dec 2026) ──────────────────────────────────────────────
# The boundary data a problem states (u_outer) say which nodes of the boundary are held and which are free, by one rule
# for every code and every number of codes (participant_lib.openpaso_interface.held_boundary_reason: a node is held when
# it lies on a piece the data hold, free when it lies on natural pieces alone). A served contract stops on it, and a 4C
# deck written by hand is judged by the box's held edges (fourc_deck_lint); a FEBio deck written by hand was not judged.
# MEASURED on a recorded FEBio run, its slab one element thick: the node sets of the four edges were built on one of the
# slab's two node layers, so 38 of its 76 boundary nodes carried no condition; FEBio ended every level in NORMAL
# TERMINATION, and the result was wrong.
# READ: the nodes of the deck's elements that lie on a face of the problem's box, off a declared interface (a partner's
# trace or traction acts there, which the outer data do not state), each with the displacements a "zero displacement" or
# a "prescribed displacement" <bc> holds there, as FEBio reads their node sets. Of a plane problem's slab u_x and u_y
# alone, each node layer on its own (u_z is judged above); the values held are not compared. Not read: a deck whose
# nodes do not fill the problem's box, a <bc> of another type, and <Step>, <Rigid>, <Constraints> and <Contact>
# sections, which can hold nodes too.
def held_boundary_findings(root, deck, path) -> list:
    """The boundary nodes the deck holds or leaves free against the boundary data of the problem the side states
    (above): one finding with the rule's own reason, per node layer of a slab; [] where the deck holds what the data
    say, or where the deck or the problem is not read (it never stops the lint)."""
    try:
        return _held_boundary_findings(root, deck, path)
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


def _held_boundary_findings(root, deck, path) -> list:
    import json
    from core import catalogue_inputs as CI
    from participant_lib.openpaso_interface import (_on_piece, box_pieces, held_boundary_reason, interface_geometry,
                                                    outer_data)
    side, src = _declared_problem(path)
    data = side.cfg.get("u_outer") if side is not None else None
    dim = CI.declared_dimension(side) if data is not None else None
    dom, _why = CI._domain_of(side, dim) if dim else (None, "")
    if (not dom or dom[0] != "box" or any(len(s) for t in ("Step", "Rigid", "Constraints", "Contact")
                                          for s in root.findall(t))
            or any((bc.get("type") or "").strip() not in ("zero displacement", "prescribed displacement")
                   for bnd in root.findall("Boundary") for bc in bnd.findall("bc"))):
        return []
    X, box = {i: deck.nodes[i] for _t, c in deck.elems for i in c}, dom[1]
    along = list(zip(*X.values()))
    tol = coord_tol(None, max(max(v) - min(v) for v in along), list(X.values()))
    if any(abs(min(v) - lo) > tol or abs(max(v) - hi) > tol for v, (lo, hi) in zip(along, box)):
        return []                                       # another domain than the problem's
    held: dict = {}
    for _name, _t, set_name, dofs, _val in _holds(deck):
        for i in deck.node_set(set_name)[0]:
            held.setdefault(i, set()).update(dofs)
    gamma = interface_geometry(side.cfg, dim)
    pieces, on_gamma = box_pieces(box, gamma)
    outer = outer_data(data, pieces, ncomp=dim, names=("x", "y", "z")[:dim], key="u_outer", interface=on_gamma)
    edge = [i for i, p in X.items() if any(abs(p[a] - v) <= tol for a in range(dim) for v in box[a])
            and not any(_on_piece(p[:dim], pc, tol) for pc in (gamma or {}).get("pieces") or [])]
    layers = ([(None, edge)] if dim == 3 else
              [(lo, [i for i in edge if lo <= X[i][2] <= hi]) for lo, hi in _levels(along[2], tol)])
    by: dict = {}                                       # the rule's reason ('' none) -> the z of its node layers
    for z, ids in layers:
        flags = [["xyz"[c] in held.get(i, ()) for c in range(dim)] for i in ids]
        why = held_boundary_reason([X[i][:dim] for i in ids], flags, outer, box, tol, gamma=gamma, cfg=side.cfg,
                                   unknowns=("ux", "uy", "uz")[:dim])
        by.setdefault(why, []).append(z)
    if not any(by):
        return []

    def at(zs):
        return "" if dim == 3 else "at every z " if len(by) == 1 else f"at z = {' and '.join(f'{z:g}' for z in zs)} "
    said = "; ".join(at(zs) + (why or "the deck holds what the data say") for why, zs in sorted(
        by.items(), key=lambda kv: not kv[0]))
    return [f"THE HELD BOUNDARY IS NOT THE PROBLEM'S: {said}. The data are u_outer = {json.dumps(data)} of {src}; a "
            f"boundary node no <bc> holds is free in FEBio (zero traction), and FEBio says nothing."]


# ── THE NODAL LOADS AGAINST THE PROBLEM'S SOURCE (4 Dec 2026) ───────────────────────────────────────────────────────
# A DECK MAY APPLY THE SOURCE f AS NODAL LOADS, node a carrying its share int N_a f dV by a quadrature of its writer's.
# body_force_findings reads no deck that loads nodes, so nothing compared such a deck with its problem. MEASURED on the
# recorded decks of 55 FEBio runs: four runs applied the source so, their loads -1, -8, 5 and -3.4 times the source's in
# x (the minus FEBio gives a body force written on a nodal load, the slab's thickness left out, a time factor applied
# twice); FEBio ran each deck to its end, none of the four results was right, and no check said a word.
# HOW FEBio READS ONE (FENodalLoad::LoadVector, FENodalForce, FENodalDOFLoad): each node of the load's set receives the
# value as written, with its sign, times its load controller's; a "nodal_force" has a <value> of three components, a
# "nodal_load" a <scale> on one <dof>: numbers, an expression in X, Y, Z and t at the node, or a table, taken by
# position in the node set. Not read: a load relative to the node's present load, one on a shell's bottom, any other
# type, and a deck that has body loads too (its nodal loads are then not its whole load inside the domain).
# WHAT IS COMPARED: the sums of the loads of the nodes inside the domain, per component, against the source integrated
# over the elements with those nodes' shape functions. A node on the boundary carries a partner's traction too, or is
# held, where a load does nothing and a deck may leave it out. The time: the step time, of those FEBio applies the loads
# at within the problem's interval (its last step for a steady problem), at which the two part most.
# THE ROOM THE TWO HAVE is the quadrature's own error, measured on the deck's elements: the integral by four rules, the
# element's centre, its corners, and 2 and 3 Gauss points per direction; the widest spread of the four over an element,
# summed over the elements. Beside it: the digits the deck prints its loads and its controllers' numbers with (THE ZERO
# (2)); the digits it prints its nodes with, since a load was computed before its node was printed (their coordinate
# identity moves an element's measure by 2 tol over its extent in each direction); and the one relative zero of a sum
# (REL_FLOOR).
# MEASURED: 2100 slab decks that apply one of nine sources rightly (seven quadratures, uniform and graded meshes of four
# boxes, every node loaded or the free ones alone, printed with 5 to 17 digits), and 300 whose time factor is a load
# controller's, none named; the 300 with the factor left out, a ramp in its place, or the sign turned, each named.
# FEBio's sign: the recorded deck of the -3.4 with its loads divided by it has the field of a deck with the right body
# force, to the 0.5 % its one-point quadrature is off on that mesh.
def _nodal_loads(root, deck, lits: list) -> list:
    """[(controller or None, {component: (node ids, table or expression)})] of every <nodal_load>, as FEBio reads it
    (above): a table {node id: the number as printed} (a node with no entry takes 0), or the tree of an expression."""
    out = []
    for nl in (n for lo in root.findall("Loads") for n in lo.findall("nodal_load")):
        ns, ty = deck.node_set(nl.get("node_set")), (nl.get("type") or "").strip()
        dofs = {"nodal_force": "xyz", "nodal_load": (nl.findtext("dof") or "").strip()}.get(ty, "")
        v = nl.find("value" if ty == "nodal_force" else "scale")
        if (ns is None or not ns[1] or len(set(ns[0])) != len(ns[0]) or v is None or dofs not in ("xyz", "x", "y", "z")
                or any((nl.findtext(t) or "0").strip() != "0" for t in ("relative", "shell_bottom"))):
            raise _NotRead
        vt, text = (v.get("type") or "").strip(), v.text or ""
        comps: dict = {c: (ns[0], {}) for c in dofs}
        if vt == "map":
            m = deck.maps.get(text.strip())
            if (m is None or m["generator"] or None in m["lids"] or m["scalar"] != (len(dofs) == 1)
                    or m["set"] is None or deck.node_set(m["set"]) != ns):
                raise _NotRead
            for lid, entry in zip(m["lids"], m["values"]):
                numbers = entry.split(",")
                if (not 1 <= lid <= len(ns[0]) or len(numbers) != len(dofs)
                        or not all(map(_PLAIN_NUMBER.match, numbers))):
                    raise _NotRead
                for c, number in zip(dofs, numbers):
                    comps[c][1][ns[0][lid - 1]] = number
        else:
            pieces = _vec3_pieces(text) if len(dofs) == 3 else [text]
            if vt != "math" and not all(map(_PLAIN_NUMBER.match, pieces)):
                raise _NotRead
            comps = {c: (ns[0], _MathReader(q, ("X", "Y", "Z", "t"), lits).tree()) for c, q in zip(dofs, pieces)}
        out.append((_controller(root, v.get("lc"), lits) if v.get("lc") is not None else None, comps))
    return out


def nodal_load_findings(root, deck, path) -> list:
    """The nodal loads the deck applies inside the domain against the source of the problem the side states (above): one
    finding with the two sums of each component that departs; [] where they agree within the quadrature's own error, or
    where the deck or the problem is not read (it never stops the lint)."""
    try:
        return _nodal_load_findings(root, deck, path)
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


def _nodal_load_findings(root, deck, path) -> list:
    np = _np()
    from core import catalogue_inputs as CI
    from tools.interface_stats import shape
    from tools.pde_consistency import datum_at, stated
    sections = root.findall("Loads")
    if not any(lo.find("nodal_load") is not None for lo in sections) or any(
            lo.find("body_load") is not None for lo in sections):
        return []
    side, _src = _declared_problem(path)
    if (side is None or side.cfg.get("equation") not in ("elasticity", "near_incompressible", "viscoelastic")
            or not deck.elems or any(t != "hex8" or len(c) != 8 for t, c in deck.elems)):
        return []                                       # (a thermoelastic side's nodal loads: its thermal load too)
    dim = CI.declared_dimension(side)
    comps = [c for c in "xyz"[:dim or 0] if stated(side.cfg, f"source_u{c}")]
    dom, _why = CI._domain_of(side, dim) if comps else (None, "")
    if not dom or dom[0] != "box":
        return []
    # the deck's nodes, where they fill the problem's box, and which of them lie inside it, off each of its faces
    ids = sorted({i for _t, c in deck.elems for i in c})
    X, at = np.array([deck.nodes[i] for i in ids], float), {i: k for k, i in enumerate(ids)}
    extent, box = float(np.max(np.ptp(X, axis=0))), np.asarray(dom[1], float)
    tol = coord_tol(None, extent, X)
    if np.any(np.abs(X.min(0)[:dim] - box[:, 0]) > tol) or np.any(np.abs(X.max(0)[:dim] - box[:, 1]) > tol):
        return []
    inside = np.all((X[:, :dim] > box[:, 0] + tol) & (X[:, :dim] < box[:, 1] - tol), axis=1)
    conn = np.array([[at[i] for i in c] for _t, c in deck.elems])
    conn = conn[inside[conn].any(axis=1)]
    if not len(conn):
        return []
    # the four rules on the elements: (their points, the weight of each with the inside nodes' shape functions)
    on_01 = [((g + 1.0) / 2.0, h / 2.0) for g, h in map(np.polynomial.legendre.leggauss, (1, 2, 3))]
    rules = []
    for r, w in on_01 + [(np.array([0.0, 1.0]), np.array([0.5, 0.5]))]:
        R = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
        phi, dphi = shape((3, 8), R)
        dV = np.einsum("i,j,k->ijk", w, w, w).ravel() * np.abs(np.linalg.det(np.einsum("cad,qam->cqdm", X[conn], dphi)))
        of_inside = np.einsum("qa,ca->cq", phi, inside[conn].astype(float))
        rules.append((np.einsum("qa,cad->cqd", phi, X[conn]), dV * of_inside))

    lits: list = []
    loads, times = _nodal_loads(root, deck, lits), _step_times(root)
    transient = CI._transient(side)
    if transient:
        t0, t1 = float(side.cfg.get("t0") or 0.0), float(side.cfg["t_end"])
        e = REL_FLOOR * max(abs(t0), abs(t1))           # the interval's ends at the floating-point zero of their scale
        times = times[(times >= t0 - e) & (times <= t1 + e)]
    else:
        times = times[-1:]
    if not len(times):
        return []

    # each load's part in a component: the sum of its table over the inside nodes with its room, or an expression there
    parts: dict = {c: [] for c in comps}
    for c, ctrl, (nodes, value) in ((c, ctrl, comp[c]) for ctrl, comp in loads for c in comps if c in comp):
        nodes = [i for i in nodes if i in at and inside[at[i]]]
        if isinstance(value, dict):
            numbers = [value[i] for i in nodes if i in value]
            room = math.fsum(max(-lo, hi) + conv for lo, hi, conv in map(_printed_offsets, numbers))
            parts[c].append((ctrl, math.fsum(map(float, numbers)), room, None))
        else:
            parts[c].append((ctrl, value, None, X[[at[i] for i in nodes]].reshape(-1, 3)))

    def applied(c, changed):
        """(the sum of the inside nodes' loads in component c, its bound) at the step times."""
        tot, err = np.zeros(len(times)), np.zeros(len(times))
        for ctrl, value, room, P in parts[c]:
            if P is None:
                v, ve = np.full(len(times), value), np.full(len(times), room)
            else:
                env = dict(zip("XYZ", P.T))
                got = [_math_eval(value, {**env, "t": np.full(len(P), t)}, lits, changed) for t in times]
                v, ve = (np.array([float(np.sum(np.broadcast_to(g[k], (len(P),)))) for g in got]) for k in (0, 1))
            if ctrl is not None:
                v, ve = _mul_err(v, ve, *ctrl(times, changed))
            tot, err = _add_err(tot, err, v, ve)
        return tot, err

    def integral(c, rule, t):
        """The source's component c against the inside nodes' shape functions, per element, by one rule."""
        P, weight = rule
        f = datum_at(side.cfg, f"source_u{c}", P.reshape(-1, 3)[:, :dim], t=float(t) if transient else None)
        return np.sum(weight * np.reshape(np.broadcast_to(np.asarray(f, float), (weight.size,)), weight.shape), axis=1)

    with np.errstate(all="ignore"):
        got = {c: applied(c, {}) for c in comps}
        k = max((abs(got[c][0][k] - float(np.sum(integral(c, rules[0], t)))), k) for c in comps
                for k, t in enumerate(times))[1]                                              # where the two part most
        # a load was computed before its node was printed: the identity of the digits the deck prints its nodes with
        digits = max(len(re.sub(r"[eE].*|\D", "", v).lstrip("0")) for nb in root.iter("Nodes")
                     for n in nb.findall("node") for v in (n.text or "").split(","))
        printed = 2.0 * coord_tol(min(max(digits, 1), 17), extent, X) * np.sum(1.0 / np.ptp(X[conn], axis=1), axis=1)
        said = []
        for c in comps:
            by = np.array([integral(c, rule, times[k]) for rule in rules])                    # (rule, element)
            size = np.max(np.abs(by), axis=0)
            up, down = _one_sided(lits, applied, c, *got[c])
            room = float(np.sum(np.ptp(by, axis=0)) + np.sum((printed + REL_FLOOR) * size) + max(up[k], down[k])
                         + got[c][1][k] + REL_FLOOR * abs(got[c][0][k]))
            a, b = float(got[c][0][k]), float(np.sum(by[2]))                                  # 3 Gauss points
            if math.isfinite(room) and abs(a - b) > room:
                said.append((c, *_two_numbers(a, b)))
    if not said:
        return []
    n = int(inside.sum())
    sums, sources, theirs = (" and ".join(x) for x in zip(*((f"{a} in {c}", f"source_u{c}", b) for c, a, b in said)))
    return [(f"At t = {times[k]:.6g}, the" if transient else "The") + f" nodal loads this deck applies at its {n} "
            f"node{'' if n == 1 else 's'} inside the domain add up to {sums}, and the problem's {sources}, integrated "
            f"over the elements with the shape functions of those nodes, to {theirs} (FEBio applies a nodal load as "
            f"written, with its sign; the minus is a body_load's)."]


# ── THE MATERIAL AGAINST THE PROBLEM'S CONSTANTS ────────────────────────────────────────────────────────────────────
# The materials the deck's domains use (<MeshDomains>: each domain's mat names a <material> by its name, as
# FEModel::FindMaterial reads it) are read where FEBio's own parameters are the problem's data (FEBioMech, the source of
# this install's febio4):
#   "isotropic elastic" and "neo-Hookean": E and v, Young's modulus and Poisson's ratio, from which both take
#     lambda = v E / ((1 + v) (1 - 2 v)) and mu = E / (2 (1 + v)) (FEIsotropicElastic, FENeoHookean): against the E and
#     nu of the problem, mu (3 lam + 2 mu) / (lam + mu) and lam / (2 (lam + mu)) of config.json's lam and mu (the
#     three-dimensional pair, which a slab held in z uses), or its E and nu where it states those alone;
#   "viscoelastic" over one of the two (FEViscoElasticMaterial): S = g0 S_e + sum_i g_i H_i, H_i the elastic stress's
#     history relaxed with t_i (g0 1, g_i 0, t_i 1 where the deck writes none). S_e is linear in E at a given v, so the
#     data are v and the products g0 E and g1 E, with t1 where g1 is not 0 -- the problem's sigma_e(g0 u + g1 H) with
#     lam and mu, g0, g1, t1 (pde_consistency "viscoelastic") gives the same products; a split of the same products
#     between E and the g's is the same material. A deck with a second relaxation term (g2 to g6) is not read.
# A material whose constants are not plain numbers (a map, a math parameter, a load controller), another material
# type, an elastic material for a viscoelastic problem or the reverse, and a problem stated by regions are not read.
# MEASURED on this install (a one-hex8 cube under a uniaxial strain of 1e-6, FEBio's printed stress, 12 digits, against
# the small-strain law with the problem's lam and mu): "isotropic elastic" and "neo-Hookean" with E 1800.0 and v 0.2975,
# the E and nu of lam 1019.0537358167416 and mu 693.6416184971098, within 1.5e-6, not named; E 1000 (44 % off) and v 0.35
# (20 and 53 % off) named. Viscoelastic, the strain held after one step, 8 steps of 0.125, against the problem's model by
# FEBio's recursion with lam 1311.7411890418025, mu 1635.9918200408997, g0 = g1 = 0.5, t1 0.1625: E 2000 with g1 1 and no
# g0, and E 4000 with g0 = g1 = 0.5, within 1.5e-6 at every step, not named; E 4000 with g1 0.5 and no g0 (twice the
# stress) named on g0 E, and t1 0.3 (18 % off) named.
_ELASTIC_TYPES = ("isotropic elastic", "neo-Hookean")


def _plain(el):
    """The text of a parameter written as one plain number (no attribute), or None."""
    if el is None or el.attrib or len(el) or not _PLAIN_NUMBER.match(el.text or ""):
        return None
    return (el.text or "").strip()


def _problem_constants(cfg: dict, src: str = "config.json"):
    """{"E": ..., "v": ...} of the problem, each (value, its conversions for THE ZERO (3), how `src`, the file the
    problem was read from (_declared_problem), gives it), from lam and mu first (as result_audit.operator_of reads them),
    else E and nu; for the viscoelastic equation also g0 E, g1 E and t1 (and g1 itself). None where the equation is not
    one with these constants, or the problem does not state them as numbers a material can have."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    eq = cfg.get("equation")
    if eq not in ("elasticity", "near_incompressible", "viscoelastic"):
        return None
    out = {}
    lame = num(cfg.get("lam")) and num(cfg.get("mu")) and cfg["lam"] + cfg["mu"] != 0
    if lame:
        env = {"lam": float(cfg["lam"]), "mu": float(cfg["mu"])}
    elif num(cfg.get("E")) and num(cfg.get("nu")):
        env = {"E": float(cfg["E"]), "nu": float(cfg["nu"])}
    else:
        return None
    forms = _conversions_of(_CONVERSIONS, env)
    if not forms:
        return None
    if lame:
        e_v, n_v = (float(_py_eval(_CONVERSIONS[c][0], env)[0]) for c in ("E", "nu"))
        of = f"the lam {cfg['lam']!r} and mu {cfg['mu']!r} of {src} give"
        out["E"] = (e_v, forms["E"], f"{of} E = mu (3 lam + 2 mu) / (lam + mu) = {e_v!r}")
        out["v"] = (n_v, forms["nu"], f"{of} nu = lam / (2 (lam + mu)) = {n_v!r}")
    else:
        out["E"] = (env["E"], forms["E"], f"{src} states E = {env['E']!r}")
        out["v"] = (env["nu"], forms["nu"], f"{src} states nu = {env['nu']!r}")
    if eq != "viscoelastic":
        return out
    if not all(num(cfg.get(k)) for k in ("g0", "g1", "t1")):
        return None
    for g in ("g0", "g1"):
        pv = float(cfg[g]) * out["E"][0]
        lead = (f"the {g} {cfg[g]!r}, lam {cfg['lam']!r} and mu {cfg['mu']!r} of {src} give {g} E = {g} mu "
                f"(3 lam + 2 mu) / (lam + mu)" if lame else f"the {g} {cfg[g]!r} and E {cfg['E']!r} of {src} "
                f"give {g} E")
        # g E: E's conversions with g's rounding beside, |g| (carried + |E|), and one operation more
        out[f"{g}E"] = (pv, [(abs(float(cfg[g])) * (a + abs(out["E"][0])), n + 1) for a, n in forms["E"]],
                        f"{lead} = {pv!r}")
    out["t1"] = (float(cfg["t1"]), [(abs(float(cfg["t1"])), 0)], f"{src} states t1 = {float(cfg['t1'])!r}")
    out["g1"] = float(cfg["g1"])
    return out


def material_findings(root, path) -> list:
    """Each constant of a material the deck's domains use that departs from the problem's (above), named with both
    values; [] where they agree or where the deck or the problem is not read (it never stops the lint)."""
    try:
        return _material_findings(root, path)
    except Exception:                                   # noqa: BLE001 -- _NotRead, or anything else this reading meets
        return []


def _material_findings(root, path) -> list:
    side, src = _declared_problem(path)
    if side is None or side.cfg.get("regions") is not None:
        return []
    want = _problem_constants(side.cfg, src)
    if want is None:
        return []
    visco_problem = "g0E" in want
    used = {(d.get("mat") or "").strip() for md in root.findall("MeshDomains") for d in md}
    mats = {(m.get("name") or "").strip(): m for ms in root.findall("Material") for m in ms.findall("material")}
    out = []
    for name in sorted(n for n in used if n in mats):
        m = mats[name]
        ty = (m.get("type") or "").strip()
        if ty in _ELASTIC_TYPES and not visco_problem:
            out += _elastic_findings(f"material '{name}' ({ty})", m, want)
        elif ty == "viscoelastic" and visco_problem:
            out += _viscoelastic_findings(name, m, want)
    return out


def _elastic_findings(label: str, m, want: dict) -> list:
    """E and v of an elastic material against the problem's E and nu."""
    out = []
    for key in ("E", "v"):
        tok = _plain(m.find(key))
        if tok is None or key not in want:
            continue
        lo, hi, _conv = _printed_offsets(tok, integer_unit=True)      # its own rounding is _forms_agree's first term
        w, forms, said = want[key]
        if _departs(float(tok), lo, hi, 0.0, w, forms):
            out.append(f"{label} states {key} {tok}, and {said}")
    return out


def _viscoelastic_findings(name: str, m, want: dict) -> list:
    """v, g0 E, g1 E and t1 of a viscoelastic material over an elastic one against the problem's (above)."""
    base = m.find("elastic")
    if base is None or (base.get("type") or "").strip() not in _ELASTIC_TYPES:
        return []
    for i in range(0, 7):
        el = m.find(f"g{i}")
        if el is not None and (_plain(el) is None or (i >= 2 and float(_plain(el)) != 0.0)):
            return []                                   # a g that is not a plain number, or a second relaxation term
    label = f"material '{name}' (viscoelastic over {(base.get('type') or '').strip()})"
    out = _elastic_findings(label, base, {"v": want["v"]})
    e_tok = _plain(base.find("E"))
    if e_tok is None:
        return out
    e_lo, e_hi, e_conv = _printed_offsets(e_tok, integer_unit=True)
    for g in ("g0", "g1"):
        g_tok = _plain(m.find(g))
        if g_tok is None:                               # FEBio's defaults: g0 1, g1 0 (exact: the deck writes none)
            g_val, g_lo, g_hi, g_conv = (1.0 if g == "g0" else 0.0), 0.0, 0.0, 0.0
            g_said = f"no {g} (FEBio takes {1 if g == 'g0' else 0})"
        else:
            g_val, (g_lo, g_hi, g_conv) = float(g_tok), _printed_offsets(g_tok, integer_unit=True)
            g_said = f"{g} {g_tok}"
        prod, mu_prod = _mul_err(g_val, g_conv, float(e_tok), e_conv)
        # THE ZERO (2) of the product: each factor moved to either end of its interval, the one-sided changes summed
        up = max(0.0, (g_val + g_hi) * float(e_tok) - prod, (g_val + g_lo) * float(e_tok) - prod) + max(
            0.0, g_val * (float(e_tok) + e_hi) - prod, g_val * (float(e_tok) + e_lo) - prod)
        down = max(0.0, prod - (g_val + g_hi) * float(e_tok), prod - (g_val + g_lo) * float(e_tok)) + max(
            0.0, prod - g_val * (float(e_tok) + e_hi), prod - g_val * (float(e_tok) + e_lo))
        w, forms, said = want[f"{g}E"]
        if _departs(float(prod), -down, up, float(mu_prod) + 2 * _U * abs(float(prod)), w, forms):
            out.append(f"{label} states {g_said} and its elastic E {e_tok}, g{g[1]} E = {float(prod)!r}, and {said}")
    if want["g1"] != 0.0:
        t_tok = _plain(m.find("t1"))
        if m.find("t1") is not None and t_tok is None:
            return out
        if t_tok is None:
            t_val, t_lo, t_hi, t_said = 1.0, 0.0, 0.0, "no t1 (FEBio takes 1)"
        else:
            t_val, (t_lo, t_hi, _conv), t_said = float(t_tok), _printed_offsets(t_tok, integer_unit=True), f"t1 {t_tok}"
        w, forms, said = want["t1"]
        if _departs(t_val, t_lo, t_hi, 0.0, w, forms):
            out.append(f"{label} states {t_said}, and {said}")
    return out


_STOP_BOX = re.compile(r"^\s*\*\s{1,3}(?!E R R O R|ERROR\s|WARNING\s)([^*\n]*?\S)\s*\*\s*$", re.M)


def febio_stop_lines(console: str) -> str:
    """FEBio's own error lines from a console: the text inside the boxes after an ERROR banner."""
    if not isinstance(console, str) or "*" not in console:
        return ""
    out, inside = [], False
    for line in console.splitlines():
        s = line.strip()
        if re.fullmatch(r"\*\s+ERROR\s+\*", s):
            inside = True
            continue
        if inside:
            if set(s) <= {"*"} and s:
                inside = False
                continue
            m = re.fullmatch(r"\*\s+(.*?\S)\s*\*", s)
            if m:
                out.append(m.group(1))
    return " | ".join(dict.fromkeys(out))
