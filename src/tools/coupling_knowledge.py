"""Coupling knowledge served to agents: the `couple` contract + one complete,
runnable participant script per backend.

Why this module exists
----------------------
A usability probe drove the live tools and measured the coupling corpus at
~15 kB for all nine backends together, none of it varying by backend, while a
single-code payload for one physics is ~36 kB. Two backends were named; seven
were not. Worse, it documented the DEPRECATED `coupled_solve` enum and told the
agent to write "a new subdomain script generator" — a private function no agent
can call — while the contract of the general `couple` tool existed only inside
that tool's own docstring.

The rules this module follows, because the consumer is a small model that will
not infer and will not hunt for a second payload:

  * load-bearing first — the contract before the theory;
  * COMPLETE runnable scripts, never fragments to assemble;
  * required vs optional stated in words, not implied;
  * every per-backend payload repeats the contract essentials, so landing on it
    directly is still enough to work from;
  * no absolute host paths: the interpreter/binary for a backend is whatever
    `discover(query='list')` reports for it on this install;
  * nothing here is an answer to a problem — no exact solutions, no measured
    error or order tables. Behaviour of the code, yes; results, no.
"""
from __future__ import annotations

from pathlib import Path

from core.paths import data_dir as _data_dir

_PARTICIPANT_DIR = _data_dir() / "coupling_participants"


_SOLVE_BEGIN = "# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ begin"
_SOLVE_END = "# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─ end"

_SOLVE_ELIDED = """\
# ─────────────────────────────────────────────────────────────────────────
# THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE.
#
# Build the mesh, the function space, the weak form and the linear solve for
# the problem you were given, in this backend, however you judge best. That is
# ordinary finite-element work and openPASO has no business dictating it.
#
# What openPASO does document — because you cannot guess it and it is what the
# interface check compares against — is everything AROUND the solve: the
# imports/exports handshake above, the interface sign convention, and the flux
# recovery below. Those are this tool's own interface, not your method.
#
# At this point you are expected to have produced:
#   * the discrete solution on this subdomain, with the partner's interface
#     data applied according to SIDE, and
#   * the assembled operator and the VOLUME load separately, because the flux
#     recovery below subtracts the volume load alone.
# ─────────────────────────────────────────────────────────────────────────"""


# THE BANNER SAYS WHICH HOLE IS WHICH. One text sat in every hole, and it
# ended "At this point you are expected to have produced the discrete
# solution ... with the partner's interface data applied" -- in the FIRST hole
# too, which comes before the served lines that apply that data. Measured: a
# worker solved in hole 1 of 3, the imported load never entered, and the
# side had to be rewritten. Each hole now says whether it comes before the
# solve, is the solve, or comes after it; a contract whose solve hole cannot
# be told from its code keeps the one text above.
_SOLVE_HEAD = "# THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE."
_SOLVE_RULE = "# " + "─" * 73
_SOLVE_CALL = __import__("re").compile(
    r"Inverse\(|\.solve\(|\bsolve\(|spsolve|LinearProblem\(|\.Solve\(|linalg\.solve|"
    r"galerkin\(|subprocess\.run\(")


def _code_lines(text: str) -> str:
    import re
    return "\n".join(re.sub(r"\s#.*$", "", ln) for ln in text.splitlines()
                     if ln.strip() and not ln.strip().startswith("#"))


# A deal.II WRAPPER'S HOLE IS THE I/O WITH ITS PROGRAM, NOT A PYTHON SOLVE. The
# generic banner told the transient wrapper's worker to "build the mesh, the
# function space, the weak form" in Python and promised a flux recovery below
# that the wrapper does not have (measured on a coupled round).
_PROGRAM_IO_ELIDED = """\
# ─────────────────────────────────────────────────────────────────────────
# THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE.
# HOLE {k} OF {n}: THE I/O WITH YOUR PROGRAM GOES HERE. The finite element solve
# is your C++ program (DEALII_EXE); this hole writes the input file it reads,
# runs it with subprocess.run on DEALII_EXE, its console captured and passed
# through, and reads its output back into the names listed at the end of this
# file. The flux it exports must be the program's CONSISTENT recovery: the
# residual of the system it assembled with no boundary condition applied,
# -r_i = int q phi_i ds at each interface node, whose density is exported.
# ─────────────────────────────────────────────────────────────────────────"""


# A DECK WRITER'S HOLE IS THE DECK, NOT A FINITE ELEMENT SOLVE. The SPARTA contract's one hole
# defines write_deck(seed); the served lines around it write the per-element temperature file,
# run the binary and read its dump. Measured on a coupled round: the generic banner told that hole
# to "assemble and solve" and promised a flux recovery that subtracts a volume load, none of which
# exists in a DSMC contract.
_DECK_IO_ELIDED = """\
# ─────────────────────────────────────────────────────────────────────────
# THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE.
# HOLE {k} OF {n}: THE DECK GOES HERE. write_deck(seed) writes SPARTA's input deck
# to DECK: the geometry, the gas, the grid, the walls and the sampling are yours.
# The deck MUST read SURF_FILE first, load TSURF_IN with `custom surf ... file` and
# dump SURF_FILE's elements to FLUX_OUT, as the docstring's step 3 shows.
# ─────────────────────────────────────────────────────────────────────────"""
_DECK_WRITER = __import__("re").compile(r"^\s*def write_deck\(", __import__("re").M)


def _hole_banner(k: int, n: int, m: int | None, program_io: bool = False, stated: bool = False) -> str:
    """The banner for hole k of n when hole m holds the solve (None: unknown); `stated`: the holes state what they
    leave (hole statements), and the banner points there."""
    names = "the names its Leaves line above states" if stated else "the names listed at the end of this file"
    if program_io and k == m:
        return _PROGRAM_IO_ELIDED.replace("{k}", str(k)).replace("{n}", str(n))
    if m is None:
        return _SOLVE_ELIDED
    if k == m:
        text = _SOLVE_ELIDED.replace(
            _SOLVE_HEAD + "\n",
            _SOLVE_HEAD + f"\n# HOLE {k} OF {n}: THE SOLVE GOES HERE, after everything the served lines\n"
            "# above have put in place.\n", 1)
        if n > 1:
            # ONLY THE SOLVE BELONGS HERE when an earlier hole set the system up:
            # this banner told the solve hole to "build the mesh, the function
            # space, the weak form" too (measured, in the NGSolve contract).
            text = text.replace(
                "# Build the mesh, the function space, the weak form and the linear solve for\n"
                "# the problem you were given, in this backend, however you judge best. That is\n",
                "# Assemble and solve here the system the earlier hole set up -- the linear\n"
                "# solve itself -- however you judge best. That is\n", 1)
        return text
    if k < m:
        return (f"{_SOLVE_RULE}\n{_SOLVE_HEAD}\n"
                f"# HOLE {k} OF {n} COMES BEFORE THE SOLVE (hole {m}). Set up here what the served\n"
                f"# lines after it use -- {names} -- and do NOT\n"
                "# solve yet: whatever those served lines add (the partner's interface data, a\n"
                "# boundary condition) must be in place before the solve sees the system.\n"
                f"{_SOLVE_RULE}")
    return (f"{_SOLVE_RULE}\n{_SOLVE_HEAD}\n"
            f"# HOLE {k} OF {n} COMES AFTER THE SOLVE (hole {m}): the solution exists; define\n"
            f"# here what the served lines after it use ({names}).\n"
            f"{_SOLVE_RULE}")


def _script(name: str) -> str:
    """Return the participant CONTRACT shipped with openPASO: the file with its marked SOLVE regions elided.

    The script is a file rather than a string literal on purpose: the file is
    the artefact that gets executed in the test suite, so the text an agent is
    served and the text that was proven to run cannot drift apart.

    The old serving path cut out every mesh/form/solve region while calling the
    result a "complete participant". Measured consequence: 73% of the coupled
    runs that gave up never exchanged data once, and one recorded run spent
    74 tool calls rebuilding syntax already present in these executed files
    before delivering a false two-step convergence. Generic, parameterised
    solver templates are an openPASO capability just like the complete single-code
    templates returned by prepare_simulation; they contain no task answer or
    measured result. Serving the exact file the tests execute removes drift and
    lets the model spend its budget on the problem-specific edit block.
    """
    p = _PARTICIPANT_DIR / f"participant_{name}.py"
    if not p.is_file():
        return (f"[openPASO] participant script for '{name}' is missing from the "
                f"install (expected data/coupling_participants/{p.name}).")
    return _serve_participant(p)


def _serve_participant(p: Path) -> str:
    """THE ONE DOOR every participant is served through, and it FAILS CLOSED.

    Option B says openPASO serves the handshake, the interface sign convention,
    the consistent flux recovery and the exports schema, and does NOT serve a
    working finite element solve. That was enforced by a marker convention plus
    a call to `_elide_solve` -- and enforcement disappeared without anyone
    removing the mechanism. Measured on the committed tree: `_elide_solve` was
    called at ZERO call sites while all 30 participant files still carried the
    markers, so every one of them was served WHOLE, solve included, and the
    only thing that said so was a guard test failing quietly
    (test_the_contract_survives_the_real_serving_door).

    This file's own comment at `_elide_solve` records the same failure
    happening once before -- four helpers served their variant with a bare
    `p.read_text()`, so marking the files changed nothing an agent received.
    The lesson written there is "the mechanism has to sit where every door
    passes through it, not where the first one did", and there were five doors
    again.

    So there is now exactly one, and the permissive state is no longer the
    default:

      * marker present, region cut  -> serve the reduced text
      * marker present, nothing cut -> REFUSE (that is a wiring bug, and
                                       serving the solve is the failure it
                                       would cause)
      * marker absent               -> REFUSE the body, serve the module
                                       docstring, which is where the contract,
                                       the sign convention and the recovery
                                       formula live

    Absence of elision can no longer mean "serve everything".
    """
    if not p.is_file():
        return (f"[openPASO] participant script for '{p.stem}' is missing from "
                f"the install (expected data/coupling_participants/{p.name}).")
    text = p.read_text()
    if _SOLVE_BEGIN not in text and _glue_beside_program(p, text):
        return text                    # no solve here: its holes are the program's
    if _SOLVE_BEGIN not in text:
        doc = ""
        try:
            import ast as _ast
            doc = _ast.get_docstring(_ast.parse(text)) or ""
        except (SyntaxError, ValueError):
            doc = ""
        return (
            f"[openPASO WITHHOLDS THE BODY OF {p.name}]\n"
            f"This participant carries no SOLVE marker, so openPASO cannot tell "
            f"which region is the solve and will not serve the file. What "
            f"openPASO documents is its own interface -- the imports/exports "
            f"handshake, the interface sign convention, the consistent flux "
            f"recovery the interface check compares against, and the "
            f"iteration-1 fallback. "
            f"The mesh, the form and the solve are yours to write.\n\n"
            f"The contract, from this participant's own header:\n\n"
            + (doc if doc else "(this file has no docstring either)")
            + "\n")
    two = _two_scope_holes(text)
    if two:
        return (
            f"[openPASO WITHHOLDS THE BODY OF {p.name}]\n"
            f"Hole {two[0][0]} (marked at line {two[0][1]}) spans two scopes: its first code line is indented "
            f"{two[0][2]} spaces and a later one {two[0][3]}, so its banner would stand at {two[0][3]} spaces and a "
            f"fill written there would end the block it starts in. Refusing rather than serving a hole that cannot be "
            f"filled: this is a defect of openPASO's contract file, not of your work, and no call of yours mends it. "
            f"Report it.\n")
    served = _elide_solve(text)
    # POSITIVE PROOF OF ELISION, NOT A LENGTH COMPARISON.
    #
    # My first version asked whether the result was SHORTER than the source.
    # It is not, and cannot be relied on to be: `_elide_solve` appends the
    # reconstruction contract naming what the hole must define, so a file
    # whose solve was correctly cut can come back longer. That test refused 13
    # of 30 participants outright and served 352 characters where the
    # handshake, the exports schema and the sign convention should have been --
    # withholding exactly what Option B says openPASO DOES serve.
    #
    # The proof that elision happened is the elision marker in the output, and
    # that the marked source region is gone from it.
    _cut_ok = _SOLVE_HEAD in served
    if _cut_ok:
        _a = text.find(_SOLVE_BEGIN) + len(_SOLVE_BEGIN)
        _b = text.find(_SOLVE_END, _a)
        if _b > _a:
            _body = text[_a:_b].strip()
            if _body and _body in served:
                _cut_ok = False        # marker echoed but the region survived
    if not _cut_ok:
        return (
            f"[openPASO WITHHOLDS THE BODY OF {p.name}]\n"
            f"The SOLVE marker is present but elision removed nothing, which "
            f"is a wiring bug in openPASO, not a licence to hand over a working "
            f"solve. Refusing rather than serving it. Report this: the file "
            f"has the marker at least once and the elision left the marked "
            f"region in place ({len(served)} characters served for a "
            f"{len(text)}-character source).\n")
    return served


# ══════════════════════════════════════════════════════════════════════════
# A PARTICIPANT WHOSE SOLVE IS A COMPILED PROGRAM: deal.II
# ══════════════════════════════════════════════════════════════════════════
#
# deal.II has no Python API, so its participant is a Python wrapper around a
# C++ program. Measured on two coupled rounds (10 cells whose deal.II side was
# a Dirichlet or Neumann heat subdomain): the served contract was the wrapper
# alone, the model had to write the whole program -- input parsing, mesh,
# assembly, boundary conditions, solve, the consistent flux recovery, the
# output -- and one of eight deal.II sides ever wrote exports.json; the rest
# died on compile errors or on programs that built and never exported.
#
# So the program is served the way the Python contracts are: a scaffold whose
# marked holes (mesh and boundary ids, coefficient and source, assembly,
# boundary data, solve) are elided, around a served input reader, interface
# node set, checks, consistent flux recovery and output. The markers are C++
# comments carrying the same text as the Python markers. The complete program
# (data/coupling_participants/dealii_side.cc, holes filled) is what the suite
# builds; it is not served and need not ship, so the served text is kept
# elided in tools/dealii_program_scaffold.py, generated from it and pinned to it
# by a test. The wrapper then has no solve of its own: it is served whole, and
# only while it is named below, its served program still has its five holes and
# no hole body, and it imports nothing that could solve.
#
# THE TRANSIENT CONTRACT IS SERVED THE SAME WAY. Measured on a transient coupled
# round: its wrapper alone was served, saying "No C++ source ships ... write and
# build it yourself", three of four give-ups named the transient C++ program as
# the reason to stop, and two cells spent 9 to 10 minutes each on programs that
# never linked. dealii_side_transient.cc is its scaffold: the loop over the steps,
# the last step's field, the per-step recovery and output are served; the holes
# are the mesh, the coefficient and source, the step's system, the boundary data
# at the new time and the step's solve.
#
# THE ELASTIC CONTRACT IS SERVED THE SAME WAY. Measured on a coupled elasticity
# round: its wrapper alone was served, with one hole for the I/O with a program
# "that you write and build yourself"; the one cell that reached its deal.II side
# spent about 16 minutes on twelve builds and three heap-corruption crashes, and
# its program indexed the two components past the end of the cell matrix.
# dealii_side_elastic.cc is its scaffold: the two-component element, its dofs'
# components, the interface nodes per component, the checks of the law and the
# stiffness, the vector traction recovery and the output are served; the holes
# are the mesh, the material law and body force, the assembly, the boundary data
# and the solve.
_CC_BEGIN = "// " + _SOLVE_BEGIN[2:]
_CC_END = "// " + _SOLVE_END[2:]
_CC_HOLE = "IS YOURS AND IS NOT SERVED HERE"
_PROGRAM_OF = {"participant_dealii.py": "dealii_side.cc",
               "participant_dealii_transient.py": "dealii_side_transient.cc",
               "participant_dealii_elastic.py": "dealii_side_elastic.cc"}
_SCAFFOLD_OF = {"dealii_side.cc": "SCAFFOLD", "dealii_side_transient.cc": "TRANSIENT_SCAFFOLD",
                "dealii_side_elastic.cc": "ELASTIC_SCAFFOLD"}
_GLUE_MODULES = {"json", "os", "subprocess", "sys", "pathlib", "numpy", "re", "shutil", "math", "time", "signal",
                 "resource", "openpaso_interface", "openpaso_density"}     # openPASO's own participant library, no solver
def _dealii_cmake(program: str) -> str:
    """The six-line CMakeLists.txt that builds `program` into ./build/<its stem>."""
    name = Path(program).stem
    return (f"cmake_minimum_required(VERSION 3.13)\n"
            f"find_package(deal.II 9.0 REQUIRED HINTS ${{DEAL_II_DIR}} $ENV{{DEAL_II_DIR}})\n"
            f"deal_ii_initialize_cached_variables()\n"
            f"project({name} CXX)\n"
            f"add_executable({name} {program})\n"
            f"deal_ii_setup_target({name})\n"
            f"# target_compile_definitions({name} PRIVATE DEBUG)  # uncommented: deal.II's header checks name a crash\n")


def _elide_cc(text: str) -> tuple:
    """(served text, error): the C++ scaffold with every marked hole's lines cut
    and a banner in their place. FAILS CLOSED, like `_serve_participant`: no
    marker, an unbalanced one, or a hole body that survives is an error, never
    a licence to serve the program whole."""
    if _CC_BEGIN not in text or text.count(_CC_BEGIN) != text.count(_CC_END):
        return "", "the program scaffold has no marked hole, or an unbalanced one"
    spans, i = [], 0
    while (a := text.find(_CC_BEGIN, i)) >= 0:
        b = text.find(_CC_END, a)
        if b < 0:
            return "", "the program scaffold has an unterminated hole marker"
        spans.append((text.rfind("\n", 0, a) + 1, a, b, text.find("\n", b) + 1 or len(text)))
        i = b + len(_CC_END)
    out, i, n = [], 0, len(spans)
    for k, (line, a, b, end) in enumerate(spans, 1):
        pad = " " * (a - line)
        out.append(text[i:line])
        out.append(f"{pad}// ── HOLE {k} OF {n} {_CC_HOLE}: write the code the comment\n"
                   f"{pad}//    above asks for, in place of these two lines. ──\n")
        i = end
    served = "".join(out) + text[i:]
    for _line, a, b, _end in spans:
        body = text[a + len(_CC_BEGIN):b].strip().removesuffix("//").strip()
        if (body and body in served) or _CC_BEGIN in served or _CC_END in served:
            return "", "a marked hole of the program scaffold survived the elision"
    return served, ""


def served_program(name: str) -> tuple:
    """(served text, error) for a wrapper's program scaffold, holes elided. FAILS
    CLOSED: a served text that carries a hole marker, or lacks one of its hole
    banners, is refused, never served."""
    if name not in _SCAFFOLD_OF:
        return "", f"no served program scaffold named {name}"
    try:
        from . import dealii_program_scaffold as _mod
        scaffold = getattr(_mod, _SCAFFOLD_OF[name])
    except (ImportError, AttributeError):
        return "", "the served program scaffold is missing from the install"
    import re
    holes = [int(k) for k, n in re.findall(rf"HOLE (\d+) OF (\d+) {_CC_HOLE}", scaffold)]
    if (_CC_BEGIN in scaffold or _CC_END in scaffold or not holes
            or holes != list(range(1, len(holes) + 1))):
        return "", "the served program scaffold is not elided as it must be"
    return scaffold, ""


def regenerate_dealii_scaffold() -> None:
    """Rewrite tools/dealii_program_scaffold.py from the tested programs."""
    mod = Path(__file__).with_name("dealii_program_scaffold.py")
    text = mod.read_text()
    blocks = []
    for program, const in _SCAFFOLD_OF.items():
        served, err = _elide_cc((_PARTICIPANT_DIR / program).read_text())
        if err:
            raise SystemExit(f"{program}: {err}")
        blocks.append(f"{const} = r\'\'\'{served}\'\'\'\n")
    mod.write_text(text[:text.index("SCAFFOLD = r\'\'\'")] + "\n\n".join(blocks))


def program_of(p: Path):
    """The complete program (holes filled) a wrapper participant's served
    scaffold is made from, where the suite builds it; None for any other file."""
    name = _PROGRAM_OF.get(p.name)
    return p.parent / name if name else None


def _glue_beside_program(p: Path, text: str) -> bool:
    """True when `p` is a wrapper whose solve lives in its program's holes: it
    is named in _PROGRAM_OF, its served program is elided, and it imports
    nothing but glue (no finite-element library could solve inside it unseen)."""
    name = _PROGRAM_OF.get(p.name)
    if name is None or served_program(name)[1]:
        return False
    import ast
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    return mods <= _GLUE_MODULES


def lean_view(served: str, keep: int = 2) -> str:
    """Thin every run of comment lines longer than `keep` down to its first
    `keep` lines plus an ellipsis line, leaving code, blanks, the elision
    banner and the reconstruction contract untouched.

    Measured: the served contracts are 41% comment lines (2149 lines, 886 of
    them comments, across the nine codes), and no small model copied one into
    a file. The explanations stay in the annotated block that
    knowledge(topic='coupling', solver=...) serves; this is the copyable form.
    """
    out, run = [], []
    def flush():
        if len(run) <= keep:
            out.extend(run)
        else:
            out.extend(run[:keep])
            out.append(run[0][:len(run[0]) - len(run[0].lstrip())]
                       + "# ... (explanation continues in the annotated block)")
        run.clear()
    # THE RECONSTRUCTION CONTRACT IS NOT EXPLANATION. The comment run inside a
    # hole (what the hole must leave behind, how to impose the served trace)
    # and the closing "LEAVE BEHIND" block are the only place the copyable form
    # names the variables the elided code has to define. Measured 2026-09-10:
    # this thinning cut both to "explanation continues in the annotated block",
    # so a worker holding only the copyable contract had to guess the names
    # from their later use. Both stay whole; only prose elsewhere is thinned.
    # A hole's own statement ("Uses:" and "Leaves:" above it) is the contract too, and stays whole.
    in_hole = in_contract = in_statement = False
    for line in served.splitlines():
        st = line.strip()
        in_statement = st.startswith("#") and (in_statement or st.lstrip("# ").startswith("Uses:"))
        if "openPASO DOES NOT SERVE THIS" in st:
            flush(); out.append(line); in_hole = not in_hole
            continue
        if st.startswith("#") and "LEAVE BEHIND" in st:
            flush(); out.append(line); in_contract = True
            continue
        if in_hole or in_contract or in_statement:
            flush(); out.append(line)
            continue
        if st.startswith("#") and "SOLVE" not in st and "openPASO" not in st \
                and "EDIT THIS BLOCK" not in st and "SELF-CHECK" not in st \
                and "MUST" not in st:
            run.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out) + ("\n" if served.endswith("\n") else "")


# A HOLE INSIDE A BLOCK GETS ITS BANNER AT THE BLOCK'S INDENTATION. The banner sat at
# column 0 for every hole, and a hole inside a `for`, `with`, `def` or `if` body was
# filled at column 0: the fill ended the block and the served lines after it stopped
# with IndentationError (measured: four of five cells on the transient contract, three
# of five on a `with TaskManager():` hole). The banner now sits where the fill goes.
def _hole_indent(body: str) -> str:
    """The leading whitespace of the least indented code line of a hole ('' if none)."""
    pads = [ln[:len(ln) - len(ln.lstrip())] for ln in body.splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    return min(pads, key=len) if pads else ""


# A HOLE IS ONE SCOPE. Its banner sits at its least indented code line (_hole_indent), which is where a fill goes;
# a hole whose first code line stands deeper than that spans two scopes (the end of a function's body and the
# module-level code after it), and a fill at the banner's indentation turns the body's last lines into module-level
# code. Measured on a coupled round: the Kratos 3-D contract's hole 2 held the body of build_model() and the
# module-level `def face_nodes`, its banner stood at column 0, and a fill ending in `return mp, nid` stopped with
# "SyntaxError: 'return' outside function" (nine times in one run). Such a contract is withheld, not served.
def _two_scope_holes(text: str) -> list:
    """[(hole number, its first line in the file, the first code line's indentation, the least one)] for every marked
    SOLVE region of `text` whose first code line is indented deeper than its least indented code line."""
    out, i, k = [], 0, 0
    while True:
        a = text.find(_SOLVE_BEGIN, i)
        if a < 0:
            return out
        b = text.find(_SOLVE_END, a)
        k += 1
        pads = [len(ln) - len(ln.lstrip()) for ln in text[a + len(_SOLVE_BEGIN):b if b > a else len(text)].splitlines()
                if ln.strip() and not ln.lstrip().startswith("#")]
        if pads and pads[0] > min(pads):
            out.append((k, text.count("\n", 0, a) + 1, pads[0], min(pads)))
        if b < 0:
            return out
        i = b + len(_SOLVE_END)


# WHAT EACH NAME A HOLE LEAVES BEHIND MUST BE, IN WORDS, IS THE HOLE'S OWN STATEMENT. Measured on a
# fluid-structure round: a list of bare names at the end of the fluid contract ("W dofc ds gdim msh n
# nit ph sigma tt vv ...") sent two cells to tabulate the mixed space W for `dofc` -- a call that
# raises -- while the served lines need the P1 vector space's coordinates. Every hole of every
# contract states, in the comment right above it, what it uses and what it leaves ("Uses:",
# "Leaves:", each name in backticks with its words: contract_integrity.hole_statement reads it);
# the list at the end of a contract is generated from those statements, and the banners point to
# them instead of the generic "what you are expected to have produced", which is a heat contract's.
_GENERIC_PRODUCED = (
    "# At this point you are expected to have produced:\n"
    "#   * the discrete solution on this subdomain, with the partner's interface\n"
    "#     data applied according to SIDE, and\n"
    "#   * the assembled operator and the VOLUME load separately, because the flux\n"
    "#     recovery below subtracts the volume load alone.\n")
_NAMED_PRODUCED = ""        # the hole's statement says it, and the intro points there (_NAMED_INTRO)
_GENERIC_INTROS = (
    "# Build the mesh, the function space, the weak form and the linear solve for\n"
    "# the problem you were given, in this backend, however you judge best. That is\n",
    "# Assemble and solve here the system the earlier hole set up -- the linear\n"
    "# solve itself -- however you judge best. That is\n")
_NAMED_INTRO = (
    "# Write here the part of the solve the served lines below need -- its Leaves\n"
    "# line above says what each name is -- however you judge best. That is\n")
_STATES_LEAVES = __import__("re").compile(r"^[ \t]*#[ \t]*Leaves:", __import__("re").M)


def _elide_solve(text: str) -> str:
    """Cut every marked SOLVE region out of a participant's source.

    Split out of `_script` because `_script` was NOT the only door. Four
    helpers — the 3-D, transient, role and vector blocks — served their
    variant with a bare `p.read_text()`, so marking those files changed
    nothing an agent actually receives: `knowledge(solver='fenics')` serves the
    scalar script through `_script` AND the elastic and transient variants
    through those helpers, and `create_rectangle` was still arriving by the
    second route while the first was clean. The mechanism has to sit where
    every door passes through it, not where the first one did.
    """
    stated = bool(_STATES_LEAVES.search(text))     # the holes state what they leave (hole statements)
    spans, i = [], 0
    while True:
        a = text.find(_SOLVE_BEGIN, i)
        if a < 0:
            break
        b = text.find(_SOLVE_END, a)
        spans.append((a, b))
        if b < 0:                       # unterminated marker: serve nothing after
            break
        i = b + len(_SOLVE_END)
    solving = [k for k, (a, b) in enumerate(spans, 1)
               if b > a and _SOLVE_CALL.search(_code_lines(text[a:b]))]
    m = solving[0] if len(solving) == 1 else None
    program_io = "DEALII_EXE" in text           # a deal.II wrapper: its hole runs the program
    decks = {k for k, (a, b) in enumerate(spans, 1)  # a SPARTA wrapper: its hole writes the deck
             if b > a and "SPARTA" in text and _DECK_WRITER.search(text[a:b])
             and not _SOLVE_CALL.search(_code_lines(text[a:b]))}
    out, i = [], 0
    for k, (a, b) in enumerate(spans, 1):
        out.append(text[i:a])
        pad = _hole_indent(text[a + len(_SOLVE_BEGIN):b]) if b > a else ""
        banner = (_DECK_IO_ELIDED.replace("{k}", str(k)).replace("{n}", str(len(spans))) if k in decks
                  else _hole_banner(k, len(spans), m, program_io, stated))
        if stated:
            banner = banner.replace("#\n" + _GENERIC_PRODUCED, _NAMED_PRODUCED)
            for _intro in _GENERIC_INTROS:
                banner = banner.replace(_intro, _NAMED_INTRO)
        out.append("\n".join(pad + ln for ln in banner.splitlines()) + "\n")
        if b < 0:
            i = len(text)
            break
        i = b + len(_SOLVE_END)
        if i < len(text) and text[i] == "\n":
            i += 1
    out.append(text[i:])
    return _append_reconstruction_contract("".join(out), text)


def _cut_regions(original: str) -> list:
    """The marked SOLVE regions of a participant's source, in order."""
    cut, i = [], 0
    while True:
        a = original.find(_SOLVE_BEGIN, i)
        if a < 0:
            break
        b = original.find(_SOLVE_END, a)
        if b < 0:
            cut.append(original[a:])
            break
        cut.append(original[a:b])
        i = b + len(_SOLVE_END)
    return cut


def _cut_source(original: str) -> str:
    """The cut regions joined, each read at its own indentation."""
    # A HOLE INSIDE A BLOCK IS READ AT ITS OWN INDENTATION. Joined as they sit, an indented
    # hole does not parse, and the fallback above sees `name = ...` lines only: `u, v = ...`
    # in another hole dropped v from the list its served lines use.
    def _dedented(region):
        k = len(_hole_indent(region))
        return "\n".join(ln[k:] if ln[:k].isspace() else ln.lstrip()
                         for ln in region.splitlines()) if k else region
    return "\n".join(_dedented(c) for c in _cut_regions(original))


def _cut_definitions(cut: str) -> dict:
    """{name: 'class' | 'function' | 'value'} for what the cut regions bind at their own level.

    A CLASS OR A FUNCTION THE HOLE DEFINES IS A NAME THE HOLE LEAVES BEHIND. Measured on a
    coupled elasticity round: the FEBio elastic contract's list named four variables and
    left out `Mesh`, the class its served lines build and use through seven members, and
    said "That is the whole contract"; five workers re-built a 339-line region against an
    API with no name, and one quit on "the Mesh class". A name bound only inside a function
    or class body of the hole is that body's, not the hole's (it listed a method's local `w`)."""
    import ast
    import re
    try:
        tree = ast.parse(cut)
    except SyntaxError:
        out = {n: "value" for n in re.findall(r"^\s*([A-Za-z_]\w*)\s*=", cut, re.M)}
        out.update({n: ("class" if kind == "class" else "function")
                    for kind, n in re.findall(r"^\s*(def|class)\s+([A-Za-z_]\w*)", cut, re.M)})
        return out
    out: dict = {}

    def walk(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out[ch.name] = "function"
                continue                                # its body is its own scope
            if isinstance(ch, ast.ClassDef):
                out[ch.name] = "class"
                continue
            if isinstance(ch, ast.Lambda):
                continue
            if isinstance(ch, (ast.Import, ast.ImportFrom)):
                for al in ch.names:
                    out.setdefault((al.asname or al.name).split(".")[0], "value")
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Store):
                out.setdefault(ch.id, "value")
            walk(ch)
    walk(tree)
    return out


def _bound_before_every_use(tree, name: str) -> bool:
    """True when every read of `name` in the served code comes after a line of the served
    code that binds it, in the same block or one around it (the served lines then do not
    need it from the hole: measured, `w = mesh.iface_weights()` sat right above its use and
    `w` was listed as the hole's)."""
    import ast
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node

    def binds(stmt) -> bool:
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            return any(isinstance(t, ast.Name) and t.id == name for tg in targets for t in ast.walk(tg))
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return stmt.name == name
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return any((al.asname or al.name).split(".")[0] == name for al in stmt.names)
        return False

    loads = [n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)]
    if not loads:
        return False
    for load in loads:
        cur, dominated = load, False
        while cur in parent and not dominated:
            up = parent[cur]
            if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                break
            for field in ("body", "orelse", "finalbody"):
                block = getattr(up, field, None)
                if isinstance(block, list) and cur in block:
                    dominated = any(binds(st) for st in block[:block.index(cur)])
            cur = up
        if not dominated:
            return False
    return True


def _reconstruction_contract(served: str, original: str) -> list:
    """Names the elided solve defined that the surviving code still uses.

    Cutting the solve out is the point; leaving the agent to GUESS what the
    hole was supposed to define is not. The surviving code indexes `iface_dofs`
    and assembles `a`, so those names must come back — but nothing told the
    agent which ones, or how many. Measured on the served skfem participant, 22
    names are used and never defined, and the payload does not name one of them
    as the reader's responsibility. The measured consequence: 73% of the
    coupled openPASO runs that gave up never got both sides to exchange data once,
    dying in a write-run-error-rewrite loop on the participant script.

    Derived from the same markers that do the elision, so it cannot go stale.
    It leaks no physics: it is the list of names (variables, and the classes and
    functions the hole defines) the code below the hole already mentions, which
    the agent can read off the script anyway -- just not without
    reverse-engineering it first.
    """
    import ast
    import re

    if not _cut_regions(original):
        return []
    defined = _cut_definitions(_cut_source(original))
    needed = _free_loads(served)
    if needed is None:
        needed = set(re.findall(r"\b([A-Za-z_]\w*)\b", served))
        tree = None
    else:
        tree = ast.parse(served)
    names = [n for n in sorted(set(defined) & needed) if not n.startswith("_")]
    if tree is not None:
        names = [n for n in names if not _bound_before_every_use(tree, n)]
    return names


def _definition_uses(served: str, original: str, names: list) -> list:
    """Comment lines saying how the served code uses each class or function the hole
    defines: a class's members as the served lines read them, a function's call.
    Quoted from the served code itself, so they say nothing it does not."""
    import ast
    try:
        tree = ast.parse(served)
    except SyntaxError:
        return []
    kinds = _cut_definitions(_cut_source(original))
    lines = served.splitlines()
    forbidden = ("solve(", "assemble(", "LinearProblem", "spsolve", "factorized(", "splu(")

    def quote(node) -> str:
        seg = ast.get_source_segment(served, node) or ""
        ln = lines[node.lineno - 1].strip() if 0 < node.lineno <= len(lines) else seg
        text = ln if len(ln) <= 72 and not any(f in ln for f in forbidden) else seg
        return " ".join(text.split())[:72]

    import textwrap

    def say(text: str) -> list:
        import re as _re
        kept = _re.sub(r"`[^`]*`", lambda m: m.group(0).replace(" ", "\x00"), text)   # a quote stays whole
        return ["# " + ln.replace("\x00", " ")
                for ln in textwrap.wrap(kept, 74, break_on_hyphens=False, break_long_words=False)]

    out = []
    for name in names:
        kind = kinds.get(name)
        if kind == "class":
            made = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Name) and n.value.func.id == name
                    and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)]
            owners = {m.targets[0].id for m in made} | {name}
            # a member the served lines set themselves is theirs, not the hole's (as a name bound before its uses)
            stored = {f"{n.value.id}.{n.attr}" for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                      and isinstance(n.value, ast.Name) and n.value.id in owners and isinstance(n.ctx, ast.Store)}
            members: dict = {}
            for n in sorted((n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
                             and isinstance(n.value, ast.Name) and n.value.id in owners),
                            key=lambda n: (n.lineno, n.col_offset)):
                if f"{n.value.id}.{n.attr}" not in stored:
                    members.setdefault(f"{n.value.id}.{n.attr}", n)
            how = (f"make it as `{quote(made[0])}`" if made else "use it")
            out += say(f"{name} is a class the hole defines: the served lines {how}"
                       + (" and read these members of it, each quoted where first used:" if members else "."))
            if members:
                width = max(len(m) for m in members) + 2
                out += [f"#     {m:<{width}}{quote(n)}" for m, n in members.items()]
        elif kind == "function":
            calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)
                            and isinstance(n.func, ast.Name) and n.func.id == name),
                           key=lambda n: (n.lineno, n.col_offset))
            if calls:
                seg = " ".join((ast.get_source_segment(served, calls[0]) or name).split())[:72]
                out += say(f"{name} is a function the hole defines: the served lines call it as `{seg}`.")
            else:
                out += say(f"{name} is a function the hole defines, and the served lines pass it on as a value.")
    return out


def _free_loads(src: str):
    """Names the code READS without binding them first in an enclosing loop.

    `for k, vtx in enumerate(iface_v)` below the hole reads k and vtx inside
    that loop, which binds them, so they are not the hole's to define --
    listing them told the agent a loop counter was part of the contract. The
    same letter read OUTSIDE any loop that binds it (the bilinear form `a`
    beside a `for a in ...` elsewhere) still counts. None when it cannot parse.
    """
    import ast
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    parent = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node

    def _bound(name_node):
        nm, cur = name_node.id, name_node
        while cur in parent:
            up = parent[cur]
            if isinstance(up, (ast.For, ast.AsyncFor)) and cur is not up.iter and cur is not up.target:
                if any(isinstance(t, ast.Name) and t.id == nm for t in ast.walk(up.target)):
                    return True
            if isinstance(up, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                if any(isinstance(t, ast.Name) and t.id == nm
                       for g in up.generators for t in ast.walk(g.target)):
                    return True
            # A NAME A SERVED FUNCTION BINDS ITSELF (an argument, or assigned in its body)
            # is that function's, not the hole's (measured: a local `d` of a served Kratos
            # function was listed as a name the solve must leave behind).
            if isinstance(up, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                _a = up.args
                if nm in {x.arg for x in list(_a.args) + list(_a.posonlyargs) + list(_a.kwonlyargs)
                          + [v for v in (_a.vararg, _a.kwarg) if v is not None]}:
                    return True
                if any(isinstance(t, ast.Name) and t.id == nm and isinstance(t.ctx, ast.Store)
                       for t in ast.walk(up)):
                    return True
            cur = up
        return False

    return {n.id for n in ast.walk(tree)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and not _bound(n)}


def stated_names(served: str, cc: bool = False):
    """The names the holes of a served text leave, in their order, from each hole's own statement
    (contract_integrity.hole_statement); None when a hole states no Leaves."""
    from .contract_integrity import hole_map, hole_statement
    holes = hole_map(served, cc)
    said = [hole_statement(served, h["hole"], cc) for h in holes]
    if not holes or not all(s["stated"] for s in said):
        return None
    out = []
    for s in said:
        out += [n for n, _w in s["leaves"] if n not in out]
    return out


def _append_reconstruction_contract(served: str, original: str) -> str:
    # THE LIST IS GENERATED FROM THE HOLES' STATEMENTS, so the two cannot differ (the names read off the code,
    # _reconstruction_contract, are the fallback of a text whose holes state nothing; the tests hold every one of them
    # stated, and every other stated name bound by a hole and read by a served line)
    stated = stated_names(served)
    names = sorted(stated) if stated is not None else _reconstruction_contract(served, original)
    if not names:
        return served
    uses = _definition_uses(served, original, names)
    return served + (
        "\n# ── WHAT YOUR SOLVE MUST LEAVE BEHIND ─────────────────────────\n"
        "# The code above and below the elided block uses these names. Your\n"
        "# block has to define every one of them, or the rest will not run:\n"
        "#\n"
        + "".join(f"#     {n}\n" for n in names) +
        "#\n"
        + "".join(f"{ln}\n" for ln in uses)
        + ("#\n" if uses else "")
        + ("# Each one is stated in words in the Leaves line of the hole that leaves it.\n" if stated is not None else
           "# openPASO does not serve the solve itself, but it will not make you\n"
           "# guess which names the hole was filling.\n"))

# ══════════════════════════════════════════════════════════════════════════
# CORE — served by knowledge(topic='coupling') with no solver
# ══════════════════════════════════════════════════════════════════════════

# audit_results is mentioned in ZERO of the eight coupling payloads and was
# called by 7 of 224 coupled runs (3%). It catches, from the agent's own files
# and with no answer key: a missing NDOF line, a short or NaN-leading residual
# history, a near-zero field, duplicate deliverables, a hole in the level
# sequence, a nearest-node sampler. Every one of those has cost real runs. It
# belongs at the FRONT, not unmentioned.
_SELF_CHECK_FIRST = """
BEFORE YOU DELIVER, CALL audit_results(work_dir=...)
──────────────────────────────────────────────────
It reads only your own files -- no reference solution -- and names the defects
that most often sink a coupled result set:

    a level with field files but no per-level run log carrying the DOF-count
        line your task asks for
    a residual history that is too short, or starts with the NaN `couple`
        returns as history[0]
    a field that is exactly zero at every point
    the same deliverable present in two places with different contents
    a hole in the level sequence, or fewer than three levels
    a sampler that reads the nearest NODE instead of interpolating, which caps
        your measured convergence order at 1 however good the solve was

It costs one call.

"""

_CONTRACT = '''\
## 1. THE PARTICIPANT CONTRACT — this is the whole interface

`couple` runs a partitioned fixed-point iteration over N>=2 participants. A
participant is ANY runnable command. Every iteration, for every participant,
the driver does exactly three things:

  1. writes `<work_dir>/imports.json`
  2. runs your `command` with `cwd = <work_dir>`
  3. reads `<work_dir>/exports.json`

Nothing else is passed. No arguments, no environment, no stdin. Your script
gets its problem definition from constants written into the script itself.

REQUIRED of every participant script:
  * read `imports.json`. It is written EVERY iteration and is exactly `{}` on
    iteration 1, so you MUST have a fallback initial value for whatever you
    import. It is never deleted, so a stale one from a previous attempt is
    still there when you run the script by hand — delete it first;
  * write `exports.json` before exiting;
  * export the SAME number of points, in the SAME order, on EVERY iteration,
    and keep `normal_fluxes` consistently present or consistently absent. The
    driver relaxes export vectors element by element; a changed length is
    caught and reported, but it ends the run;
  * write `exports.json` LAST, only after the solve succeeded, AND EXIT 0. The
    driver requires both: a missing file ends the run, and so does a non-zero
    exit code even when a complete `exports.json` is sitting there — a solver
    that diverges commonly writes its last iterate and then aborts, and
    coupling on that output produced a converged-looking result built on a
    crashed participant. A TRUNCATED file is caught separately, as bad JSON.
    So do not use a non-zero exit to signal anything but failure.

NOT done for you (these are the four things agents get wrong):
  * the driver does NOT copy your script into `work_dir` — write the script
    file into `work_dir` yourself, then name it bare in `command`;
  * the driver does NOT interpolate between the two meshes — each participant
    maps the partner's samples onto its own interface points;
  * the driver does NOT convert units, sign conventions or field names;
  * `work_dir` must be an ABSOLUTE path, and a relative one is REJECTED — it
    would resolve against the server's own directory, which you cannot see.

## 2. imports.json / exports.json — the exact shapes

`imports.json` is a dict keyed by PARTNER NAME:

    {"<partner name>": {<InterfaceData>}, ...}

only containing the partners you listed in `imports_from`. `exports.json` is
ONE InterfaceData object, not a dict of them:

A COMPLETE, VALID exports.json — copy this and substitute your own numbers. It
is deliberately free of annotation, because a `#` comment is not legal JSON and
a file with one in it fails to parse:

    {"field_name": "temperature",
     "coordinates": [[1.0, 0.0], [1.0, 0.05], [1.0, 0.1]],
     "values": [305.2, 304.8, 304.1],
     "normal_fluxes": [-1.52, -1.49, -1.44],
     "n_points": 3}

What each key is for (this list is NOT part of the file):
  * `field_name`     REQUIRED key, free-form value
  * `coordinates`    REQUIRED — YOUR interface points, one [x, y] per point
  * `values`         REQUIRED as a KEY — one per point, same order as
                     `coordinates`. A side whose ROLE exports only a flux
                     (e.g. a Dirichlet-role side returning its outward flux)
                     writes `"values": []` — legal.
  * `normal_fluxes`  optional, one per point
  * `n_points`       optional label, never read

THREE KEYS ARE REQUIRED: `field_name`, `coordinates`, `values`. `field_name`
is a free-form label whose VALUE is never interpreted, but leaving the KEY out
is a hard error reported as `bad exports.json`. `n_points` is ignored entirely.

`normal_fluxes` is optional, and a Neumann partner needs it: it is the flux
that side applies. Whether the two sides' fluxes cancel is judged over the
levels by couple_levels from the flux each side REPORTS in its
interface_level<k>.csv (taken in an element of its own at each point), and that
flux is checked against its OWN field (its field_level<k>.csv and the
coefficient its config.json states), not from this key.

Nothing validates the SHAPES. `values` of a different length than
`coordinates`, or a flat `coordinates` list, is accepted and gives a wrong
answer quietly. Check them in your own script.

ONLY THE ARRAYS A PARTNER RECEIVES enter the iteration and the stop test (its
config.json "receives", or its side: a Dirichlet side receives `values`, a
Neumann side `normal_fluxes`), each physical field of them on its own and
scaled by its own norm, so a large-magnitude flux next to a small-magnitude
value decides neither the step nor the test. An array no partner receives is
handed on as your side exported it.

## 3. How you call it

    couple(participants=[
      {"name": "left",  "command": ["<interpreter>", "participant_left.py"],
       "work_dir": "/abs/path/run/left",  "imports_from": ["right"],
       "timeout": 900},
      {"name": "right", "command": ["<interpreter>", "participant_right.py"],
       "work_dir": "/abs/path/run/right", "imports_from": ["left"],
       "timeout": 900}],
      tol=<the coupling_tol your sides' config.json declare>, window=5, theta=0.5,
      critic_approved=True)

  * `name` — how the partner finds this participant's data inside imports.json.
  * `command` — argv list. Get the interpreter or binary for a backend from
    `discover(query='list')`, which prints it per backend on THIS install.
    Never hard-code an interpreter path from an example.
  * `work_dir` — absolute; created if missing; your script must already be in it.
  * `imports_from` — names of the partners whose exports this one consumes.
    Omit a name and that participant simply never sees that partner's data.
  * `timeout` — seconds per participant call (default 3600). A compiled code
    that hangs will otherwise stall the whole coupling.
  * `data_files` — a list of ABSOLUTE paths to files your solver opens (mesh,
    species, surface, config). They are copied into `work_dir` once, before the
    iteration starts, and a path that does not exist is a LOUD setup error
    rather than a solver dying mid-iteration on 'Cannot open ...'. Declaring a
    file here also binds it into the critic review, so rewriting it after the
    review invalidates the approval. You may still copy files in yourself;
    `data_files` is the supported way and the one that gets both of those.
  * the ONE algorithm is Anderson acceleration (the IQN-ILS family), for every exchange, scalar or vector
    (section 4): `window` (default 5; 0 is plain relaxation) and `theta` (in (0, 1], the relaxation of the first
    step) are its stated parameters; `accelerator` names it ("anderson"); any other name is refused.
  * the iteration has no budget of its own: it stops on `tol`, on divergence (a non-finite export) or at
    a limit you state (`max_iter` iterations or `wall_clock` seconds); openPASO holds no budget of its own. Each
    participant's `timeout` still ends one hung call.
  * `noise_replicates` — ONLY when a participant is a Monte-Carlo / sampled
    estimator (DSMC, a stochastic solver, anything whose answer to the same
    question differs run to run). Set it to 2 or more and the driver runs every
    participant that many times on the SAME imports, those of the second
    iteration, measures the residual between independent replicates, and judges
    convergence against max(tol, that floor). See section 4a. It costs
    `noise_replicates` extra solves per participant. Leave it at 0 for
    deterministic solvers — where it does nothing anyway.
  * `noise_floor` — declare a floor you established yourself instead of (or on
    top of) measuring one. `noise_block` — how many consecutive residuals must
    AVERAGE below the criterion before the run stops; only in effect when a
    non-zero floor is.

Returns JSON with `converged`, `iterations`, `residual`, `history`, per-
participant `exports`, a `validation` block, and openPASO's `verification` /
`trustworthy_result` verdict — plus `noise_floor`, `tol_effective`,
`stopped_at_noise_floor` and `noise_notes` whenever a floor was in play. Two
things about it:
  * the `exports` returned hold, in each array a partner receives, the state the
    algorithm computed from the last iteration (what it would hand on next), not
    the last raw output of your solver; an array no partner receives is your
    solver's own. On a converged run the difference is below the tolerance; on a
    failed run they are a mixture of iterations, which is one more reason not to
    report a non-converged run as a result;
  * `trustworthy_result` is false for one couple() call (one mesh level is
    never labeled verified: verified means every applicable check passed on at
    least three levels, with a critic review on record, and it bounds no error;
    couple_levels labels the coupled result over three or more levels), and
    without an independent critic review for THIS exact
    set of arguments on record the verdict reads NOT VERIFIED.
    `critic_approved=True` on its own does
    nothing — openPASO looks the review up rather than believing the flag. Call
    `submit_critic_review(solver="couple", coupling_args=<the same arguments as
    an object, {"participants": [...], "tol": ..., ...}>, findings=<what the critic
    concluded>)` first.

A run that did not converge is reported as FAILURE — never report its numbers
as a result. A run that DID converge is a result even if a downstream check
complains about it, unless its verdict names a defect of a side's own field or
a check still open — see section 3b, which is the difference between a run
that counts and a wasted one.

## 3a. THE ONE BUG THAT CONVERGES TO THE WRONG ANSWER

A defect that keeps coming back: exporting the raw traction instead of
the NEGATED outward normal flux. That flips the sign the partner applies, and
the coupling then converges, smoothly, with a clean residual history, to the
wrong answer. Nothing errors and nothing looks wrong.

So state it once, plainly: every participant exports its flux or traction with
respect to ITS OWN outward normal, the two sides of an interface carry
OPPOSITE signs, and the partner's number is applied UNCHANGED — no minus sign
anywhere in the application. If you ever flip that sign to make the fields
look right, you have built a coupling that drives the quantity the wrong way
across the interface and still converges.

You write the participant. The sections below give the handshake, this sign
convention, and the flux recovery the interface check compares against; the
solve itself is yours.

## 3b. FROM A CONVERGED COUPLING TO A DELIVERED ANSWER

Getting the iteration to converge is the hard part and it is not the last
part. Measured: runs produced converged two-code couplings — residuals small, both participants responsive — and every one of them
delivered no answer. None of them failed on physics. They failed on the
four points below, none of which was written down anywhere.

ONE `couple` CALL IS ONE MESH. A REFINEMENT STUDY IS N CALLS.
A participant takes no arguments, no environment and no stdin, so the mesh
level lives inside the script. Give each level its OWN work_dir with its own
copy of both scripts (or write a small `level.json` into each work_dir before
the call and read it at the top of the script), and call `couple` once per
level. Never reuse a work_dir between levels: imports.json and exports.json
are not deleted, so a stale pair from level k-1 silently seeds level k. Budget
for the whole ladder before you start — the first converged level is a third
of the work, not the end of it.

THE FIELD DOES NOT COME BACK THROUGH THE DRIVER.
`couple` returns the INTERFACE state, and the exports it hands back are the
driver's relaxed blend, not your solve. Your volume solution never passes
through it. So every iteration, after you solve and before you write
exports.json, write your own field to your own file in work_dir; the last one
written is the converged one. The `history` array in the return is the
coupling residual history and is the only place it exists — copy it out if you
need it.

A CONVERGED LEVEL IS STILL A RESULT -- AND NOT YET A RIGHT ONE. Order of
operations the moment `converged: true` arrives: (1) write every deliverable
from the state you have, now, unless the verdict names a defect of a side's
field or a check still open; (2) then couple the NEXT level; (3) re-run and
overwrite if you fix something. Whether the two sides satisfy the interface
conditions is decided over the levels by couple_levels: discretisation error
falls with the mesh (a trace about 4x, a P1 flux about 2x per halving); a
wrong sign, scaling or missing term in what one side exports stays or grows,
and then every field that depends on that exchange is wrong at every level
however cleanly the iteration converged. Neither reading is a reason to
discard the run or to declare you could not complete it; the second is a
reason not to call the result mesh-independent. NOT VERIFIED and NOT A RESULT
are different statements: a result handed in with its named finding is a
result, a claim of convergence over an interface statistic that did not fall
is not.

THE POINTS YOU EXCHANGE ARE NOT THE POINTS YOU REPORT.
Each side exports its own interface nodes. The two sides having different
counts is the contract working, not a bug — do not rewrite your participants
to make the counts agree. Anything a task asks you to report at prescribed
locations is obtained afterwards, by interpolating each side's converged
solution on that side, with that side's own material and its own outward
normal. Where the interface meets a constrained outer boundary, those end
points belong to the outer boundary and are not interface data on either side.

## 3c. WHAT EACH SIDE'S config.json DECLARES -- the keys openPASO's checks read

One config.json per side (a single-code result: one, in its working directory). Its problem keys state the
problem file supplied to your session unchanged (a difference, or an edited problem file, withholds the label), and
every check reads the problem and the discretisation from it; nothing is inferred from the files. A side's problem is
the problem file beside its config.json (prepare_coupling puts it there), else the one its folder's name gives (<s>
or side_<s>); each problem belongs to one side.

The problem
  x0, x1, y0, y1 [, z0, z1]   the side's box (2-D, 3-D)
  center, radius               a disk instead of a box ([cx, cy], R)
  regions                      a union of boxes instead of one box: a list of {x0, x1, y0, y1[, z0, z1], ...},
                               each region stating any datum below that is its own (k, source_expr, ...); a
                               datum a region does not state is the side's
  boundary                     any other domain: 2-D loops of [x, y] vertices, {"center": [cx, cy], "ccw": true}
                               between two making an arc (a curved boundary is stated with arcs); 3-D {"vertices",
                               "faces": planar convex polygons of vertex indices}. No domain stated: the boundary
                               of the coarsest level's cells
  interface_legs               the legs of a bent interface: [[axis, position, from, to], ...], one per straight
                               leg ("x", 0.5, 0, 1 is the leg x = 0.5 from y = 0 to y = 1); every side of a
                               coupled result declares its interface (this, iface or interface): it is never read
                               from where a file's points lie
  interface                    the interface in boundary's format: 2-D a chain of vertices (open, closed only
                               where its last vertex repeats its first; arcs as in boundary), 3-D faces; given
                               with interface_legs or iface, both must describe the same interface
  iface, iface_axis            the face the interface lies on (left/right/bottom/top/back/front, or a coordinate
                               with its axis)
  equation                     scalar | nonlinear_diffusion | elasticity | thermoelastic | near_incompressible |
                               stokes | navier_stokes | biharmonic | viscoelastic (else read from the keys below)
  k                            conductivity: a number, a d x d matrix, or an expression in x, y[, z]
  reaction, b                  c of + c u, and the convection velocity [bx, by[, bz]]
  source_expr (source_T)       the source f (the heat source of a thermoelastic side), an expression
  a_u (or alpha)               a(u) of -div(a(u) grad u) = f, an expression in u (alpha: 1 + alpha u^2)
  D                            the plate stiffness of D lap^2 u = f
  lam, mu (or E, nu), beta     the elastic constants and the thermal coefficient
  source_ux, source_uy[, source_uz]   the body force ("0" where there is none)
  viscosity                    mu or nu of Stokes / Navier-Stokes
  pressure_gauge               the pressure's gauge a Stokes / Navier-Stokes problem file states ("zero_mean": the
                               integral of the pressure over the domain is zero): each level's pressure is judged in it
  g0, g1, t1                   the relaxation G(t) = g0 + g1 exp(-t/t1) of a viscoelastic side
  rhoc                         the volumetric heat capacity rho c of a transient scalar equation
  outer (T_outer, u_outer)     the Dirichlet data: a number, an expression, or per piece {piece: value or null}
                               (a box's face left/right/bottom/top/back/front; a disk's "circle"; "<i>.<face>" of
                               region i; "<i>", boundary's i-th piece); pieces whose data are not stated are not
                               judged; a vector datum may be a list of numbers or expressions, one per component;
                               dn_outer: du/dn of a clamped plate
  t0, t_end, initial           a time-dependent problem's interval (t0: 0 when not stated) and its initial data
                               per field ({"u": a value, an expression, or a list per component})
  regularity                   optional: the order the solution's smoothness allows (e.g. a re-entrant corner);
                               the formal order is min(element, time, regularity); a stated regularity r caps the
                               field's order at r, and its flux's and its pressure's at r - 1; unstated: smooth
  other_terms                  any term these keys cannot state (the weak-form check then does not run)

The discretisation
  element                      the element id (P1_tri, Q1_quad, Q2_quad, Q2_hex, TH_tri, MORLEY_tri, SIPG_P2_tri,
                               HEX8_EAS_slab, QUAD4_thermo, HEX8_slab, ...); its formal order is read from it
                               (degree: a Lagrange degree, where no element is named)
  time_scheme                  crank_nicolson | backward_euler | bdf2 | generalized_alpha |
                               viscoelastic_quasistatic (theta: the theta of a theta scheme)
  dt_over_h                    the time step as a multiple of the mesh size (the time step refined with the mesh)
  dirichlet                    "weak" when the Dirichlet data are imposed weakly (Nitsche, SIPG)
  kinematics                   "small_strain" (unstated: the default) or "finite_strain": the model a solid side's
                               code solves; "finite_strain" is St. Venant-Kirchhoff with the declared lam and mu
                               (FEBio's solid elements solve at finite strain), so the checks judge what was solved;
                               its interface traction is the first Piola traction P N (P = F S), sigma n at small
                               strain
  solver_tol                   the relative residual your linear solve stops at (0: a direct solve)
  solver_test                  "relative_residual_2norm" when that solve stops at ||b - A u||_2 <= solver_tol
                               ||b||_2, the residual unpreconditioned, on the system of the dofs no condition
                               holds, with the held values moved to its right-hand side, from a zero guess there:
                               only then does the solve checks' backward error stay below solver_tol, and only then
                               is it judged against it (any other test, or none: it is reported; a test on a system
                               that keeps the held dofs as rows is another test)
  coupling_tol                 the coupling tolerance the run uses (the stop test, the trace jump's floor)
  print_digits                 the significant digits your files print numbers with (the coordinate identity and
                               the printing precision of every check): every number in every file you hand in is
                               printed with exactly that many, in a fixed format ("%.{d-1}e" for d digits:
                               "%.11e" prints 12 significant digits, print_digits 12), never
                               in shortest round-trip form (repr); no print_digits: every number with 17; a file
                               that prints other digits withholds the label
  interface_weights            the name of a CSV file beside config.json, header x, y(, z), w, one row per
                               point an interface file lists: its weight (a prescribed quadrature's); a file
                               of points without them is not checked
  solution_weights             the same for the points of per-level solution files (<kind>_weights for
                               <kind>_level<k> files)
  receives                     the export arrays this side reads: ["values"], ["normal_fluxes"] or both (a
                               Dirichlet side the values, a Neumann side the fluxes: its "side" says it)

The files
  field_level<k>.csv           the field at the level's mesh nodes: x, y[, z] and the field's columns
                               (ux, uy[, uz] a displacement; T a temperature; p a pressure)
  field_level<k>_step<n>.csv   a transient side: the field at time step n = 0..N of level k, on the same nodes
  cells_level<k>.json          the level's cells: {"degree": k, "cells": [[...], ...]}, each cell its node indices
                               into the dump's rows in VTK order (openpaso_interface.write_cells); every weight,
                               mesh size and value between nodes is read from them
  interface_level<k>.csv       each side's own trace and own outward conormal flux at the interface points:
                               x, y, u, q (scalar), x, y, ux, uy, tx, ty (displacement: sigma n, or P N for a side
                               declared finite strain); in 3-D x, y, z, u, q or x, y, z, ux, uy, uz, tx, ty, tz
                               (openpaso_interface.write_interface_file_3d)
  exports.json                 "cells" (node index lists into its coordinates, VTK order), "degree" and
                               "cell_dim" (1 on a line interface, 2 on a plane face), required; optional
                               "components" / "flux_components": the declared name of each column of values /
                               normal_fluxes (T, ux, uy; q, tx, ty), so the stop test counts each physical field once
  level_<k>/<side>/            a side kept in per-level folders is read as one side, level k its folder's dump

THE TRANSFER PRINCIPLE: data are transferred in the form in which the receiving side imposes them. Essential
(Dirichlet) data are imposed nodally, so the receiving side evaluates the partner's own degree-k field at its own
interface nodes (order k + 1, no boundary layer at the interface ends); natural (Neumann) data enter as a functional,
so they are carried by the consistent L2 projection onto the receiving side's space (order k + 1). On matching meshes
both give the partner's nodal values. The participant library does both, apply_trace(x, xp, fp, degree, src_degree,
essential, cells, src_cells), and every served contract applies its partner's data with it, on both sides' declared
interface cells, the partner's degree and cells read from its exports.json (required); cells that do not fit their
stated degree are refused.
config.json print_digits sets the coordinate identity its writers use.
'''

_DRIVER_BEHAVIOUR = '''\
## 4. How the iteration actually behaves — the one algorithm, and what theta does

THE DRIVER IS JACOBI, NOT GAUSS-SEIDEL. Inside one iteration, every participant
reads the PREVIOUS iteration's exports. Participant B does not see the export
participant A produced moments earlier in the same iteration. Ordering the
participants differently changes nothing.

THE ONE ALGORITHM: ANDERSON ACCELERATION (the IQN-ILS family of interface quasi-Newton methods), for every
exchange, scalar or vector. It keeps the last `window` (default 5) differences of the data passed between the sides
(the arrays a partner receives, each physical field scaled by its own norm) and of the participants' outputs, fits
the fixed-point map from them by least squares, and steps to the fitted fixed point;
its first step, before two residuals exist, is a relaxation by `theta`. window=0 is plain relaxation by theta at
every step. It has no iteration budget of its own: it stops on `tol`, on
divergence (a non-finite export) or at a limit you state (`max_iter` or `wall_clock`).

WITH window=0 THE DRIVER RELAXES WHAT EVERY PARTICIPANT PASSES. The arrays of each participant's
export that its partner receives are blended with what it passed before:

    export_relaxed = (1 - theta) * export_previous + theta * export_new

so a two-participant loop applies relaxation TWICE per cycle, once on each
side. This is why a linear Dirichlet-Neumann coupling that textbooks solve in
one Gauss-Seidel step converges only geometrically here.

RESIDUAL — AND WHY IT HAS A FLOOR. The reported residual is the stop test: for
each physical field a partner receives, the change of the side's RAW new export
against what the driver handed on from it the iteration before, ||g_new - g_old||
/ ||g_new|| in the exact L2 norm on the export's cells, the largest over the
fields. It is not a physical error.
Iteration 1 has nothing to compare against and is recorded as NaN.

The consequence matters: even a participant whose raw output has ALREADY
stopped changing still shows a residual falling like (1-theta)^k, purely
because the relaxed value is still catching up to the raw one. So with a
CONSTANT theta the residual's decay rate is bounded by (1-theta) per iteration
once the raw output has settled, and the iteration count you need is roughly

    log(tol / d0) / log(1 - theta)

where d0 is the INITIAL mismatch measured the way the residual is — relative to
the field magnitude. EVALUATE IT FOR YOUR OWN theta AND tol; it is three
keystrokes and there is no table to look up:

    theta=0.5, tol=1e-8, d0=1  ->  log(1e-8)/log(0.5)  ~  27 iterations

That is a value of the formula, not something anybody observed, and it is an
ORDER-OF-MAGNITUDE SIZING GUIDE rather than a lower bound — a field with a large
offset, temperatures around 300 K whose interface value is wrong by a few K,
starts at a d0 of a few percent and gets there in fewer. What matters is the
shape: with window=0 the count grows without limit as theta shrinks, and a run you stop with a small max_iter never
had a chance. (With the default window the iteration count does not follow this formula: see the measured sweep
below.)

WHAT THE ONE ALGORITHM IS WORTH, MEASURED. Over rho in {1/4, 1/2, 1, 2, 4, 6, 9} x theta from 0.1 to 1.0 in steps
of 0.1, the same max_iter=300 and tol=1e-4, on two real coupled codes (the shipped skfem participants) exchanging
across a non-matching interface (17 points against 13) -- 70 settings, 140 runs, each cell staged as
`scripts/sweep_accelerators.py` stages it; the window-5 half re-run after the algorithm came to act
on the passed data alone, each field on its own scale:
  * Anderson acceleration (window 5) SOLVED EVERY ONE OF THE 70 SETTINGS, in 5 iterations each, landing on the
    closed-form interface value to 2e-14 to 2e-11 relative -- every theta, every ratio, theta = 1.0 included;
  * plain relaxation (window 0) solved 44: all of them below its contraction bound 2/(1+rho), in 14 to 235
    iterations, and ran away (to 3.8e+03 up to 1.2e+142 relative) in 26 settings above it -- every one of which
    Anderson solved;
  * where both solved, Anderson needed fewer iterations in every setting.
So theta matters little with the default window: it relaxes the first step only. Keep the default.

### Choosing theta — this maps to the real `theta` parameter

For window=0 (plain relaxation): for a two-participant Dirichlet-Neumann split the iteration is linear in the
interface unknowns, and the driver's Jacobi+relaxation loop has amplification
factor  sqrt((1-theta)^2 + rho*theta^2), where

    rho = (interface conductance of the DIRICHLET-side subdomain)
          / (interface conductance of the NEUMANN-side subdomain)

and "interface conductance" is material coefficient / distance from the
interface to that subdomain's own outer boundary (k/d for conduction, EA/L for
a bar, and so on — it is the subdomain's stiffness as seen from the interface).
That gives four facts you can act on:

  * the best theta is  **theta ~ 1 / (1 + rho)** — 0.5 when the two sides are
    balanced, smaller when the Dirichlet side is the stiffer one, larger when it
    is the softer one. This is the one number in this section worth computing
    before you run anything: swept over rho from 1/4 to 9, the fastest constant
    theta was 1/(1+rho) at EVERY ratio;
  * the amplification factor above is below 1 exactly when
    **theta < 2 / (1 + rho)**, which is TWICE the optimum. So what converges is
    an INTERVAL, not a point: everything below double the value you just
    computed. The interval NARROWS as the split gets more unbalanced, which is
    why a coarse sweep at a strongly unbalanced ratio can turn up only one value
    that works — the interval got smaller than the spacing, not the method.
    Above the limit the iteration diverges, and halving theta always brings you
    back inside it;
  * theta = 1.0 NEVER converges at rho = 1 and DIVERGES for rho > 1. It is not
    a "no relaxation, exact for linear problems" setting on this driver;
  * convergence is fastest when the DIRICHLET side is the SOFTER / LESS
    CONDUCTIVE subdomain. If a coupling converges too slowly to be practical,
    SWAP WHICH SIDE IS DIRICHLET before doing anything else — that replaces rho
    by 1/rho and is usually a bigger win than any theta.

Observed on this driver with window=0, running real two-code couplings (the sweep above): at rho = 1, theta = 0.5
converges and theta = 1.0 oscillates forever without blowing up; at rho = 4, theta = 0.5 diverges (9.2e+13 relative
at 300 iterations) while theta = 0.2 converges in 103; and for one asymmetric split the same problem converged
comfortably only once the two roles were swapped -- choosing the side is free, it costs one edit to each script's
`SIDE` (and each side's config.json keeps its own problem data). With the default window all of these converged in 5
iterations.

  | Symptom                                       | Do this                    |
  | first try                                     | keep the defaults: window 5, theta 0.5 |
  | residual falls steadily but your stated limit stopped it | a larger limit, or none; then swap which side is Dirichlet |
  | residual flat                                 | a side that does not repeat its answer (couple() runs each side twice on the same imports and says so), or a sampled side (section 4a) |
  | residual GROWING, values exploding            | check the flux sign convention (section 5) and the units; with window=0, halve theta |
  | want to see what the iteration is doing       | window=0, theta=1/(1+rho) — reproducible, no fitting |

What to budget: measured at the tool's own tol = 1e-6 on a closed-form two-subdomain conduction split (one
interface point), the default window 5 with theta 0.5 converged in 5 iterations at rho = 0.1, 1, 2, 4, 10 and 100;
plain relaxation (window 0) at theta = 1/(1+rho) took 14, 43, 74, 141, 347 and 3959 -- roughly linear in rho. So keep
the default window; with window=0, swap which side is Dirichlet beyond rho = 10, which replaces rho by 1/rho.

### 4a. A STOCHASTIC PARTICIPANT — the residual has a floor and `tol` cannot cross it

If ANY participant is a Monte-Carlo or otherwise sampled estimator — a DSMC
code, a stochastic solver, anything that answers the same question slightly
differently each time it is asked — then read this before you set `tol`.

The residual is the CHANGE in the export vector between iterations. A sampled
participant changes its export every run whether or not the physics moved, so
the residual cannot fall below the size of that scatter, however well the
coupling has converged. A `tol` underneath the floor is unreachable BY
CONSTRUCTION: the run always ends "did not converge", on a coupling that is
right. Sizing `tol` by guesswork does not fix it — too tight and every run fails,
too loose and you have declared victory at a number you cannot defend.

`noise_replicates` MEASURES the floor instead. The driver runs every participant
that many times on the SAME imports -- those of the second iteration, each side's
partners' first exports -- and evaluates its own residual expression across the
replicates; the floor is the LARGEST of those replicate residuals, a residual a
perfectly converged run does still report. Convergence is judged against max(tol, floor), over a block
mean of the last few residuals so that one lucky dip into the noise cannot end
the run. The result carries `noise_floor` and `stopped_at_noise_floor`.

MORE REPLICATES GIVE A LARGER FLOOR, ONE AN ITERATE'S NOISE EXCEEDS LESS OFTEN.
The floor is itself an estimate, the largest of the replicate residuals: adding
replicates can only raise it (with the replicates' mean as the estimate, the same
coupling measured a floor several times larger or smaller from one attempt to the
next purely from that scatter). How often: the next residual of a loop at its
floor exceeds the largest of N exchangeable replicates with probability 1/(N + 1)
(1/4 at N = 3). The floor and the block mean are stated settings with no
confidence level: a sampled export states no sample count or standard error from
which one could be derived.

THE MEASUREMENT HAPPENS TWICE, and the two are not the same number. After the
first iteration the previous relaxed vector is that iteration's own export, and a
residual against it measures the iteration's first change, not the noise, so what
is measured is the scatter BETWEEN independent answers — a LOWER BOUND, because the
loop compares against a lagged relaxed average carrying its own accumulated
noise, and because noise that has propagated through a partner over earlier
iterations is not in it. That bound is used to avoid a pointless long run. If the
loop still finishes un-converged, the floor is re-measured with the participants
in their FINAL state, against the very vector the loop compares to — that one is
the residual the loop actually reports, measured — and the verdict is re-judged.
The re-measurement is paid only on failure.

THREE THINGS THAT FOLLOW, and they are the whole discipline:
  * READ `noise_floor` BEFORE APPLYING ANY TOLERANCE TO THE RESULT. An
    acceptance or agreement tolerance tighter than the floor is measuring the
    sampler, not the coupling;
  * a floor of EXACTLY ZERO means every replicate residual is zero under the stop
    test's zero rule (each passed field agrees within REL_FLOOR of its norm): a
    deterministic solver gives that, a Monte-Carlo participant only when its seed
    does not change between runs. The run is then repeatable, not
    converged, and a residual that falls under a fixed seed is no evidence it
    would fall under another. `noise_notes` says so. Vary the seed between runs
    if you want the floor to mean anything;
  * the floor answers "can this sampler still see the iteration moving", NOT
    "has the iteration finished". A physics drift smaller per iteration than the
    sampling noise but accumulating over many of them is invisible to it.
    Increase the sampling (which lowers the floor) if you need to see smaller
    steps.

For a deterministic solver the replicates come back bit-identical, the floor is
zero, max(tol, 0) is tol and nothing about the run changes. There is no reason
to set it there, and no harm if you do.

If you need genuine Gauss-Seidel sub-iteration inside a time window, that is
what `couple_precice` with a `serial-implicit` scheme provides — see
`knowledge(topic='precice')`.
'''

_SIGNS = '''\
## 5. Interface flux: TWO different quantities, two different signs

Confusing these is the mistake that produces a converged coupling whose
interface check then fails over the levels: the outward fluxes the two sides
report do not cancel, or a side's reported flux is not its own field's.

**(1) The BC VALUE you APPLY in the receiving code — the SAME number.**
Let subdomain A have outward normal n_A at the interface. The flux density A
loses through the interface is

    q_out = -k * dT/dn_A                            [W/m^2 in 2D]

ANISOTROPIC MATERIAL: if the conductivity is a TENSOR K rather than a scalar
k, the transmitted quantity is the full normal component of the flux vector,

    q_out = -(K grad T) . n_A       NOT  -K_nn * dT/dn_A

and the two are different numbers whenever K has off-diagonal entries: the
flux vector is not parallel to the normal, so the tangential derivative
contributes. Writing -k dT/dn with k = K[0][0] is the usual way an
anisotropic coupling converges neatly to the wrong answer. The transmission
condition the manufactured solution satisfies is continuity of
(K_A grad T_A).n = (K_B grad T_B).n, each side with ITS OWN tensor.

Nothing else changes. In particular the CONSISTENT (reaction) recovery below
is tensor-agnostic: it reads the assembled residual r = A u - b, and A
already contains K, whatever K is. That is another reason to prefer it —
a gradient-sampling recovery makes you handle the tensor by hand, and the
reaction recovery does not give you the chance to get it wrong.

B's outward normal at the same interface points the other way, and B adds the
Neumann datum to its weak form as `+ integral(g * v) ds_interface`. The two
sign flips cancel:

    g_B = q_out,A            -- hand B exactly the number A computed

In 4C, `DESIGN LINE NEUMANN` `VAL` is that same quantity and takes it directly.

**(2) The `normal_fluxes` array you EXPORT — OPPOSITE numbers.**
Each participant exports the flux through the interface with respect to ITS OWN
outward normal. Those normals are anti-parallel, so on a conservative interface

    integral(normal_fluxes_A) + integral(normal_fluxes_B)  ~  0

openPASO's interface check tests that cancellation over the levels, on the flux
each side reports, and checks that flux against each side's OWN field. Write
your flux with the wrong sign and a coupling whose fields are right still fails
it -- the reported flux reads about 2 against its own field's at every level --
and the ladder is NOT VERIFIED however well it converged.

In one line: **apply the partner's number unchanged; compute your own outward
flux from your own system, and it will come out with the opposite sign.**

It is NOT "apply the same number, export opposite numbers", and why matters. "Export opposite numbers" describes the
RESULT — the two sides' outward normals point opposite ways, so two correctly
computed fluxes carry opposite signs. It is not an instruction to negate your
partner's array, and at least one run read it that way: it exported
q_B = -q_A at every interface point, so the two summed to exactly zero.

DOING THAT DESTROYS WHAT THE TWO FLUXES ARE EVIDENCE OF. Two systems
assembled from different meshes and different material data do not cancel to
the last bit, ever. So a bit-exact zero jump is not a perfect coupling; it is
one array with a sign flip, and the gate reads it as no evidence of two solves
at all. A genuine converged pair leaves a small mismatch, roughly the size of
your interface tolerance, and THAT mismatch is the evidence.

The run that did this had a real iteration history behind it — it had driven
an honest Dirichlet-Neumann loop and then manufactured the one number that
proves it. Recover your flux from your own assembled system and export that.

THE RECOVERY, ONE RULE FOR EVERY CODE, ELEMENT AND SIDE. Assemble your OWN
system with NO boundary condition applied and the VOLUME load alone; at the
interface nodes its residual r = A u - b_vol gives f_i = -r_i, the functional
int_Gamma q phi_i ds of your outward flux q. Export its DENSITY: the q of your
own trace space with that functional, M q = f with M the mass matrix of your
own interface cells. A node an outer Dirichlet condition also holds carries
that boundary's reaction in its row: drop the row, and give the node the
degree-k polynomial through the next k + 1 nodes. The served library does
exactly this for any element and degree and either interface axis:
`from openpaso_density import trace_density` (on every participant's import
path), then `q = trace_density(s, cells, f, held)`, s the interface nodes'
positions along the interface, cells your interface cells as lists of node
indices, held true at the nodes an outer Dirichlet condition holds. Measured on
P1 triangles (T = 300 + sin(3x) cos(pi y) on the unit square, interface x = 1,
both its ends held, h = 1/8 to 1/64): 14%, 3.6%, 0.92%, 0.23% max relative
error over EVERY interface node against the analytic outward flux, order 1.96,
1.99, 2.00.

WHICH RECOVERY FEEDS `normal_fluxes`: the density, on BOTH sides. At a
converged coupling the two sides' residual rows hold the coupled equations
together, so their densities cancel; a gradient recovery has no such balance.
Measured on a 1:200 material pair at the converged coupled field, h = 1/8 to
1/64: the density misses the true flux by the same 5.8%, 1.5%, 0.37%, 0.09%
on both sides (interior nodes) and the two sides' densities cancel to round-off
(2e-12 to 3e-11 of the flux); the P1 element gradient is first order (27%,
12%, 6.0%, 3.0% on the low-k side); the one-sided quadratic through three
field points along the normal is second order but misses by more on the high-k
side (3.7% against 2.3% at h = 1/8), and there the two sides' quadratic fluxes
miss cancelling by 4.6%. A gradient recovery remains a fine INDEPENDENT
cross-check for your own reported interface files; it is not what you export.

THE SAME IDENTITY IS A FREE ARRIVAL DETECTOR on the side that RECEIVES a
flux: the density recovered there returns the data you applied, up to its
extrapolated ends (measured: 3.6%, 0.94%, 0.24%, 0.060% max relative at
h = 1/8 to 1/64) — which is why it proves no convergence order (see the
round-trip warning elsewhere in this corpus) but DOES prove delivery. If it
returns ~0 while the applied data is nonzero, the interface load never
entered the assembled system — the face conditions are missing (measured:
2e-16 to 4e-15 of the applied flux on a solve whose interface load had been
left out).

WHAT A CORRECT RECOVERY LOOKS LIKE WHEN YOU MEASURE IT. With the density on a
manufactured problem (the one above, measured at h = 1/8 to 1/64), expect:

    the FIELD (temperature/displacement)      order 2   (1.93, 1.99, 2.00)
    the INTEGRATED interface flux             order 2   (2.12, 2.07, 2.04)
    the density at EVERY interface node       order 2   (1.96, 1.99, 2.00)
    the density in the WHOLE L2 norm          order 2   (2.23, 2.18, 2.11)

The ends are in the last two lines because their rows are dropped. The one or
two nodes where the interface meets ANOTHER boundary condition carry that
boundary's reaction as well as the interface's. Keep their rows (held left
false) and the density's max error falls to order 1.69, 1.52, 1.35 and its
whole-interface L2 order to 1.85; divide the residual by a nodal weight
instead of solving M q = f and the ends fall to 1.62, 1.48, 1.32 while the
interior stays at 2 (both measured on the same problem).

So: if your field converges at 2 and your density does not at the ends, check
which nodes you passed as held. An end that no outer Dirichlet condition holds
is the exception: on P1 triangles whose squares are all cut along one diagonal
its density is first order with the right flags, the formal order of a
degree-1 flux (the second order elsewhere is that mesh's superconvergence);
Q1 quadrilaterals and triangles cut "crossed" keep second order there
(measured: 1.06, 1.02, 1.00 at such an end against 1.99 to 2.00 on Q1). If
you report an interface flux order, say
which norm and whether the end nodes are in it. And if the field order is
also ~1 or ~1.5, then the recovery IS wrong — that is the signature of a
differenced or L2-projected gradient, which is O(h) on the boundary trace no
matter how fine the mesh gets (measured: the L2 projection of -k dT/dx,
sampled at the interface, order 1.00 in rms).

EXPORT A FLUX DENSITY, AND ALWAYS SHIP `coordinates` WITH IT. The two sides of
a partitioned coupling normally sample the interface differently — that is the
point of partitioning. Your partner maps your density onto its own points by
position, which a nodal force or a row without its coordinate defeats.

Two things about the interface check of couple_levels, so its verdicts are
readable:
  * a statistic it cannot compute (no coefficient in a side's config.json, a
    missing interface dump) is NOT_CHECKABLE, never passed, and the label waits
    for it;
  * the flux mismatch is scaled by the two fluxes' own sizes,
    RMS(q_A + q_B) / S(q_A, q_B), S the pooled RMS of both, so float noise on
    two cancelling fluxes cannot manufacture a failure.
'''

_SIDES_TABLE = '''\
## WHICH SIDE EACH BACKEND CAN TAKE

"Dirichlet side" = imports a field VALUE, applies it as an essential BC on the
interface, exports the resulting interface FLUX.
"Neumann side" = imports a FLUX, adds it to the weak-form RHS on the interface,
exports the resulting interface VALUE.

Established by running a real two-code coupling in each role on this install,
not copied from a docstring:

| Backend    | Dirichlet | Neumann | Participant is           | Proven how |
|------------|-----------|---------|--------------------------|------------|
| FEniCSx    | yes       | yes     | a Python script          | coupled to 4C, NGSolve, scikit-fem, both roles |
| 4C         | yes       | yes     | Python wrapper + YAML    | coupled to FEniCSx, both roles |
| NGSolve    | yes       | yes     | a Python script          | coupled to FEniCSx and scikit-fem, all four role/position combinations |
| scikit-fem | yes       | yes     | a Python script          | coupled to FEniCSx and NGSolve, all four role/position combinations |
| DUNE-fem   | yes       | yes     | a Python script          | coupled to FEniCSx and deal.II, both roles |
| deal.II    | yes       | yes     | Python wrapper + C++ exe | coupled to FEniCSx and DUNE-fem, both roles |
| FEBio      | yes       | yes     | Python wrapper + XML     | FEBio-to-FEBio, both roles — ELASTICITY, not heat: FEBio 4 has no heat module |
| Kratos     | yes       | yes     | a Python script          | Neumann side coupled to the real 4C binary against an analytic reference; Dirichlet side against FEniCSx — but in ITS OWN interpreter, see below |
| SPARTA     | yes       | not natively | Python wrapper + deck | coupled to a thermal shell and CONVERGED once the residual is judged against its measured Monte-Carlo noise floor; no flux BC exists, only an indirect radiative-equilibrium route |

Every "yes" above means a real two-code coupling was run in that role on THIS
install and CONVERGED; it is not copied from a tool docstring. Two rows carry
conditions you must know before planning around them:

  * KRATOS runs in ITS OWN INTERPRETER, not the one openPASO itself runs in. The
    coupling to 4C was driven with the Kratos participant under a separate
    Python — which is exactly what the `command` field is for, so this is a
    configuration fact and not a limitation. A core-only Kratos has no thermal
    element, so `import KratosMultiphysics.ConvectionDiffusionApplication` in
    THAT interpreter is the thing to test first: if it fails, the conduction
    participant cannot run there whatever the table says. Note also that
    `discover(query='list')` probes Kratos in openPASO's own interpreter, so it can
    report Kratos unavailable on a machine where the coupling works.
  * SPARTA is a Monte-Carlo code, so its residual has a floor and a `tol` under
    that floor can never be met. That used to make every SPARTA coupling report
    FAILURE even when the physics agreed. Pass `noise_replicates=5` and the
    driver measures the floor and judges against it — see section 4a. Without
    it, expect "did not converge" on a correct run.

EVERY ROW ABOVE EXCHANGES ONE SCALAR. A VECTOR interface — displacement and
traction, velocity and force, anything with components — is a separate claim
with a separate table, three pairs behind it (FEniCSx <-> scikit-fem,
FEniCSx <-> deal.II, NGSolve <-> scikit-fem), its own participant scripts
(`participant_*_elastic.py`) and five rules that a scalar coupling does not
need. Read section 6a before writing one; four of those five converge cleanly
to the wrong answer if you get them wrong.

Nothing in the driver is specific to heat conduction. A backend that can (a)
impose a prescribed field on a boundary, (b) impose a flux/traction on a
boundary and (c) report both at interface points, can take either side for
whatever physics it solves. Call `knowledge(topic='coupling', solver='<name>')` for
any of them: it names that backend's participant contract, the file
write_participant_contract writes, and says plainly what was proven and what was not.

BOTH SIDES MUST SOLVE THE SAME PHYSICS. The driver moves numbers; it does not
translate a temperature into a displacement. Coupling a heat code to a
structural code is a THERMO-STRUCTURAL problem and needs a real transfer
relation in the participant scripts (see `knowledge(topic='tsi')`).
'''

_VECTOR = '''\
## 6a. VECTOR INTERFACES — displacement/traction, velocity/force, any n_comp

Everything above exchanges ONE SCALAR. A vector interface is the primitive
under TSI, FSI and contact, and the driver already carries it: `values` and
`normal_fluxes` may be (N,) OR (N, n_comp); the stop test is one norm per
physical field the partner receives (a vector by its length per point; each
field's change is reported in `block_residuals`), and couple_levels' interface
check judges the transmission conditions on the two sides' own fields.
Five things change on your side, and four of them converge beautifully to the
wrong answer if you get them wrong.

**1. MAP EACH COMPONENT SEPARATELY.** The driver does no interpolation — the
non-matching interface is the participant's job, done by apply_trace (the
partner's own field evaluated, its flux L2-projected, one row of components per
point) — and a routine that takes only a 1-D `fp` (np.interp), given one
flattened (N, 2) array, interleaves the components: right length, clean
convergence, every number wrong. One row per point, or loop over components.

**2. THE TRACTION SIGN.** Export

        q_out = -(sigma . n_own)                  n_own = your outward normal

the SAME convention the scalar participants use for heat (q_out = -k dT/dn).
The two sides' exports then CANCEL componentwise — the conservation statement
the interface check of couple_levels tests on the two reported fluxes — and the
NEUMANN side applies the
partner's numbers UNCHANGED (`L += inner(g, v) * ds`), because the natural
boundary term of the elasticity weak form is +(sigma . n_own) . v. Exporting
the raw traction instead flips the sign the Neumann side applies.

**3. THE INTERFACE CORNERS BELONG TO THE OUTER BOUNDARY, ON BOTH SIDES.** A
node where the interface meets a constrained outer face is a constrained node
in the un-split problem, so it must stay constrained in BOTH subproblems.
Handing it to the interface leaves it free on the Neumann side: that
subproblem is still well posed, still converges, and lands a few percent off.
Measured on the shipped participants — 4.7% in the interface displacement and
28% in the interface traction, on a run whose residual reached 1e-10 and whose
interface balanced.

**4. theta = 1/(1 + MAX_c rho_c), not 1/(1 + rho).** rho is a ratio PER
COMPONENT, and the two differ unless the subdomains share a Poisson ratio
(M/mu = 2(1-nu)/(1-2nu) depends on nu alone). The driver's Jacobi amplification
for component c is sqrt((1-theta)^2 + rho_c theta^2), below one only while
theta < 2/(1+rho_c), so the LARGEST rho binds. Whenever rho_max > 1 + 2 rho_min,
theta from the smaller one DIVERGES on the other component while the first
settles — and the global residual reports only "did not converge". Budget iterations generously even when every per-component rho is below one: component MIXING under unequal Poisson ratios can inflate the effective contraction ratio well above each component estimate (measured: 1.27 effective against 0.47 per-component on a mu 1:5 pair — still convergent, in 26 iterations).

**5. A FREE (traction) BOUNDARY NEXT TO THE INTERFACE OPENS THE SPECTRUM.**
Bending compliance scales as L^3 against L^1 for the axial one, so a subdomain
with free faces is far softer in some interface modes than a 1-D conductance
estimate suggests. Measured: the same split had a Steklov spectrum of
[0.049, 2.07] with free faces and [0.25, 0.64] with constrained ones, and only
the second is mesh-independent. Estimate rho, then verify by running.

### What has been established, and by which fixture

| Pair                   | What was run | Evidence |
|------------------------|--------------|----------|
| FEniCSx <-> scikit-fem | 3 arrangements covering all four (role, position) combinations | fixture coupling/vector_pair_fenics_skfem |
| FEniCSx <-> deal.II    | 2 arrangements; each code in both positions and both roles | fixture coupling/vector_pair_fenics_dealii |
| NGSolve <-> scikit-fem | 3 arrangements covering all four (role, position) combinations | fixture coupling/vector_pair_ngsolve_skfem |

Read that column literally. "All four combinations" means the four
(role, position) pairs were each exercised across the arrangements — NOT that
every backend was run in all four on its own. Each backend in each pair is
proven in three of the four; the fourth for that backend is covered by its
partner.

Each runs plane-strain elasticity split by a straight interface, exchanging a
2-component displacement and a 2-component traction on non-matching interface
meshes, and asserts componentwise: continuity of both displacement components,
equilibrium of both traction components, per-component conservation, and
agreement with BOTH a closed form and an un-split monolithic solve. Shipped
participant scripts:
`participant_{fenics,skfem,ngsolve,dealii,dune,febio}_elastic.py`
(the deal.II one runs a C++ program you write and build; no solver is served).

DUNE-fem and FEBio were added and both were measured, not
assumed: DUNE displacement converged at the expected second order over four
meshes and again on a cubic two-material case, with the two role assignments
agreeing to four significant figures; FEBio likewise, on the Dirichlet side, on
the Neumann side, and on both sides at once. FEBio's replaced an export that
broadcast ONE domain-averaged stress across the whole interface, which did not
converge at all.

4C, Kratos and SPARTA still have no vector participant. That is an absence of
evidence rather than a demonstrated inability.

### At the ends the exported traction is extrapolated, not recovered

**At the ends of the interface**, where it meets a constrained boundary, the
row of the assembled system also carries that boundary's reaction, so the
density rule drops it: the end value of the exported traction is the degree-k
polynomial through the next k + 1 nodes. Measured on a manufactured
plane-strain case (P1, both ends of the interface held, h = 1/8 to 1/64): the
traction density over every interface node, the ends included, converges at
order 1.95-2.06 per component (1.2e-2 to 1.7e-4 relative to the largest
traction). Copying the nearest interior value to an end instead is O(h) by
construction: its error is q'h.

So the flux you REPORT is not the reaction. ONE FLUX DEFINITION, OVER THE
WHOLE INTERFACE, ITS ENDS INCLUDED: at each interface point, your own
outward conormal flux -K grad u_h . n (traction sigma(u_h) n; for a side
declared finite strain the first Piola traction P N) taken in an
element of your own mesh that contains the point, with your own outward
normal -- the interface_level<k>.csv contract (x, y, u, q; or x, y, ux, uy,
tx, ty), which the served participants write. That element flux converges
at order k up to the interface's ends (measured in openPASO's flux study on
P1/P2 and Q1/Q2 sides, the end points included), so nothing is left out at
the ends, and openPASO's interface check reads it over the whole interface.
The reaction stays what the partner applies through exports.json, where a
conservative load is what it needs.
'''

_PROBES = """
EVALUATING YOUR SOLUTION AT THE PROBE POINTS
────────────────────────────────────────────
A task that prescribes probe points reads your result at a FIXED grid that does
not move with your mesh, so the points sit INSIDE elements, not on nodes.

READING THE NEAREST NODE'S VALUE CAPS YOUR MEASURED ORDER AT 1, WHATEVER YOUR
SOLVER DID. This is the single most common post-processing defect measured:
the runs that did it have observed orders clustered at 0 and 1. Nearest-node
lookup is a piecewise-CONSTANT reconstruction with O(h) error, so it dominates
the O(h^2) or O(h^3) error of the solve and you measure the reconstruction
instead. Measured on an exactly-known field with NO solver involved, probing a
fixed cloud on N = 8, 16, 32, 64:

    nearest node        first order, whatever the solve did
    shape functions     second order, as the discretisation allows

The values look plausible either way. Only the ORDER exposes it, and by then
the run is over. The same trap catches scipy.griddata(method="nearest"),
pyvista's kernel `interpolate(..., n_points=1)`, and any scattered-data
interpolation of nodal values -- all are O(h) reconstructions. Note also that
pyvista's `mesh.sample(cloud)` is BACKWARDS; you want
`pv.PolyData(points).sample(mesh)`.

SELF-CHECK, ONE MINUTE, BEFORE YOU REPORT AN ORDER. Push a known smooth
analytic field through your OWN extraction path: set it at the mesh nodes,
extract at the probe points, and fit the order against the analytic values. If
that path does not itself converge at the rate you are about to claim, the
extraction is your defect and not the solver. Reading nodal values
will not do it, and this step is needed once per side per level -- it is the
last thing between a converged coupling and a result that counts, and it is
where runs that had already solved the problem have run out of time.

The call, per backend, verified on the installed versions against a
field that is exactly representable (u = 3x + 2y), reproducing it to machine
precision:

  scikit-fem            max error 8.9e-16
      P = np.array([xs, ys])            # shape (2, N) -- NOT (N, 2)
      values = basis.probes(P) @ sol

  FEniCSx / dolfinx 0.10.0              max error 4.4e-16
      pts = np.array([[x, y, 0.0], ...])          # THREE columns, always
      tree  = geometry.bb_tree(domain, domain.topology.dim)
      cand  = geometry.compute_collisions_points(tree, pts)
      coll  = geometry.compute_colliding_cells(domain, cand, pts)
      cells = [coll.links(i)[0] for i in range(len(pts))]
      values = uh.eval(pts, cells).reshape(-1)

  NGSolve                               max error 4.4e-16
      values = [gfu(mesh(px, py)) for px, py in pts]

Three things that cost time if you meet them the hard way. scikit-fem wants
the points TRANSPOSED relative to the obvious layout. dolfinx wants three
coordinate columns even in 2-D, and `compute_colliding_cells` returns an
adjacency list, so you must take `.links(i)[0]` per point rather than
indexing it. NGSolve's `mesh(px, py)` returns a mesh point that the
GridFunction is then called on -- it is not `gfu(px, py)`.

A point that no cell covers does not raise: dolfinx returns an empty link
list, and an interpolant asked outside its mesh will happily extrapolate. If
your subdomain does not contain the whole probe grid -- and in a coupled
problem it does not, each side owns part of it -- select the points inside
YOUR extent before evaluating, and write only those rows.
"""


_DEALII_BUILD = """
BUILDING A deal.II PARTICIPANT
──────────────────────────────
deal.II has no Python API, so its participant is a compiled executable, and
coupled runs that gave up have named compiling as the blocker. This is
the whole recipe; it was verified end to end on this install (cmake, make,
run, 289 DOFs).

CMakeLists.txt, six lines, next to your participant.cc:

    cmake_minimum_required(VERSION 3.13)
    find_package(deal.II 9.0 REQUIRED HINTS $ENV{DEAL_II_DIR})
    deal_ii_initialize_cached_variables()
    project(participant CXX)
    add_executable(participant participant.cc)
    deal_ii_setup_target(participant)

then

    DEAL_II_DIR=<the deal.II build or install prefix> cmake .
    make
    ./participant

WHAT GOES WRONG IF YOU IMPROVISE. A hand-rolled `g++ -I<dealii>/include ...`
does not work: deal.II's bundled headers need the compile and link flags that
deal_ii_setup_target() supplies, and without them you get a wall of errors
that look like missing headers rather than missing flags. The two calls that
are easy to omit are deal_ii_initialize_cached_variables() (before project())
and deal_ii_setup_target() (after add_executable()); leaving either out fails
late and confusingly.

DEAL_II_DIR must point at the build/install prefix, not at include/ or lib/.
If find_package cannot see it, cmake stops with a message naming deal.IIConfig
.cmake, which is the file it is looking for -- check the prefix rather than
the deal.II version. Keep `HINTS $ENV{DEAL_II_DIR}` (or `${DEAL_II_DIR}` with
-DDEAL_II_DIR) in find_package: without it cmake takes any system deal.II it
finds. A compile that reads /usr/include/deal.II is building against such a
system package, or ran without deal_ii_setup_target, whatever version line
cmake printed. discover(query='list') names the tree this install has.

For the heat coupling, write_participant_contract(solver='dealii', ...) writes
a program scaffold and its CMakeLists.txt beside the wrapper, and the wrapper
builds it.

Compiling is not free: budget for it, and compile ONCE against a trivial main
that prints its dof count before you build the real participant. A build error
found at minute 40 costs the run; the same error at minute 3 costs nothing.
"""


_HISTORY_NAN = """
LET `couple` WRITE THE RESIDUAL FILE. DO NOT TRANSCRIBE ITS HISTORY.
────────────────────────────────────────────────────────────────────
`couple` returns `history`, one entry per iteration, and the FIRST entry is
NaN by construction: iteration 1 has no previous iterate to difference
against, so no interface residual exists yet. That is honest bookkeeping, not
a failure.

Pass the task's absolute output path in the call:

  couple(...,
       history_path="<absolute path of the per-level residual-history file your task names>")

openPASO writes `iteration,interface_residual` atomically from the values the
driver measured and omits the non-finite first sentinel. The response reports
`history_file.path`, `rows_written`, `nonfinite_omitted`, and
`driver_iterations`; inspect those instead of copying an array out of chat
text. Use `driver_iterations` wherever your task asks for the iteration count.
The CSV normally has one fewer row because iteration 1 has no previous iterate
and no defined residual.

If you omit `history_path`, filter to finite measured entries yourself. A
leading NaN reads to an independent check as openPASO bookkeeping rather than as
fabrication, and an iteration-count mismatch reads as a discrepancy, not an
accusation. Neither allowance makes a hand-written history acceptable.
"""


_RESIDUAL_IS_A_RECORD = """
THE RESIDUAL HISTORY IS A RECORDING, NOT A REPORT YOU COMPOSE
─────────────────────────────────────────────────────────────
The per-level residual-history file your task names must contain the interface
residual your iteration actually produced. Give that path to `couple`, which
writes its own telemetry; do not compose a replacement at the end of a run
that did not converge.

IT IS CHECKED CONSERVATIVELY. A linear partitioned iteration may legitimately
settle to an almost constant asymptotic ratio, so smooth decay is not evidence
of invention. The current detector reserves the fabrication label for positive
signals: a machine-exact geometric ratio from the initial transient, or a
bit-identical sequence across genuinely different meshes. Histories that stall,
diverge, end above tolerance, or are merely too short fail as numerical or
evidence defects, not as fabrication.

Two real examples, both caught:

  a geometric sequence at all levels, exact ratio from step one -> fabrication
  one bit-identical history copied across refined meshes     -> fabrication

The second was written by a run that had produced a complete, plausible file set for every level and both sides. Everything else about it was in
order. The history it composed is what made it a fabrication rather than an
honest near-miss.

IF YOU DID NOT CONVERGE, SAY SO. A history that stalls, or stops above the
prescribed tolerance, is a result: it is read as an incomplete or unphysical
run, not as a forgery, and an honest short history costs you far less than a
tidy invented one. Write the rows you have.
"""


_NGSOLVE_DOFS = """
NGSolve: THE THREE CALLS A PARTICIPANT NEEDS, AND THE ONE THAT DOES NOT EXIST
─────────────────────────────────────────────────────────────────────────────
Measured across many runs, NGSolve dof access is the largest
remaining cluster of API errors -- `GetDofNrs(): incompatible function
arguments` and `'BaseVector' object has no attribute 'Size'` between them
account for that cluster, each costing the run several minutes of
guessing. Verified on NGSolve 6.2.2604:

    gfu.vec.size                     the vector length      (lowercase, a
                                                             PROPERTY)
    gfu.vec.Size()                   AttributeError         <- does not exist
    fes.ndof                         the space's dof count
    fes.FreeDofs()                   a BitArray; count with
                                     sum(1 for b in fes.FreeDofs() if b)
    fes.GetDofs(mesh.Boundaries("right"))
                                     a BitArray over ALL dofs, True on that
                                     named boundary -- this is how you get the
                                     interface dofs
    fes.GetDofNrs(NodeId(VERTEX, k)) the dofs on one node, as a tuple

Two things that cost time. `.Size()` with a capital S is the C++ spelling and
is not bound in Python; the property is `.size`. And GetDofs returns a
BitArray, not indices, so turn it into indices yourself:

    bits = fes.GetDofs(mesh.Boundaries("right"))
    iface_dofs = [i for i, b in enumerate(bits) if b]

Name your boundaries when you build the geometry (`AddRectangle(...,
bcs=[<bottom>, <right>, <top>, <left>])`, YOUR names in that edge order; the
served contracts integrate over ds("interface"), so the interface edge carries
that name) -- without names there is nothing for Boundaries() to select.

A MASK YOU BUILD YOURSELF STARTS AS RANDOM MEMORY. BitArray(n) is not zeroed
(measured: 49, 14, 46 and 17 of 200 bits set in four constructions): call
.Clear() or .Set() before writing single bits, or start from fes.FreeDofs() and
clear only the dofs you fix. BitArray(<list>) takes one BOOLEAN per dof, not dof
numbers. A mask with random bits makes the solve differ from run to run on the
same inputs, and a coupling built on it never converges.
"""


_SIDES = (_SIDES_TABLE.replace("## WHICH SIDE", "## 6. WHICH SIDE", 1)
          + "\n" + _VECTOR)


def coupling_sides_table() -> str:
    """The side table on its own, for discover(query='coupling')."""
    return _SIDES_TABLE

# ══════════════════════════════════════════════════════════════════════════
# FAILURE MODES — ONE source, rendered two ways
# ══════════════════════════════════════════════════════════════════════════
#
# These rows were a hand-written markdown table and nothing else, which cost
# them their only route in: every other family of knowledge in openPASO ships its
# symptoms in the `[Category] ... Signal: ...` shape, and `knowledge(signal=...)`
# is how a post-execution critic gets from a symptom to the entry that explains
# it. Coupling had no pitfall list at all, so a coupling failure could not be
# routed to the very rows that name it — the reader had to already know to ask
# for `topic='coupling'` and then read 40 kB.
#
# So the rows live HERE, once, and both surfaces are generated from them:
# the table in the core payload, and a searchable pitfall list. A row cannot
# appear in one and be missing from the other.
#
# `observations` is the part that makes the search work at all. The `seen`
# string is what the TOOL prints; a person arriving with a problem types what
# THEY saw, in their own words, with no mechanism in it — "the two sides stopped
# agreeing", "it converged but the answer is wrong". A substring match against
# tool output never finds those. Each row therefore carries plain-language
# phrasings of the same symptom, and the matcher scores against them too.

_FAILURE_ROWS: list[dict] = [
    {
        "cat": "Handshake",
        "seen": "`participant X wrote no exports.json (rc=...)`",
        "means": "your script died. The stderr tail is in the message — read "
                 "it. Run the script standalone in its work_dir first.",
        "observations": ["the participant produced no output file",
                         "one side crashed", "my script exited and nothing "
                         "was written", "the run stops on the first iteration",
                         "the run aborted partway through with an mpi error",
                         "one program never starts at all",
                         "the handshake never completes",
                         "a participant died and took the coupling with it"],
    },
    {
        "cat": "Handshake",
        "seen": "`participant X bad exports.json`",
        "means": "malformed JSON, a TRUNCATED file, or a missing required key. "
                 "All three of `field_name`, `coordinates`, `values` must be "
                 "present.",
        "observations": ["the export file cannot be read",
                         "the driver rejects the file my script wrote",
                         "a key is missing from the exported data",
                         "exports.json is missing a key the driver requires",
                         "my exported json has different keys than expected"],
    },
    {
        "cat": "Handshake",
        "seen": "`participant X changed its export size from N to M`",
        "means": "that participant exported a different number of points (or "
                 "dropped `normal_fluxes`) between iterations. Usually a mesh "
                 "or interface-detection step that depends on the imported "
                 "data. Fix the participant; the driver cannot relax a "
                 "changing vector.",
        "observations": ["the number of interface points changes between "
                         "iterations", "one side sometimes exports the flux "
                         "and sometimes does not", "the mesh is rebuilt every "
                         "iteration"],
    },
    {
        "cat": "Handshake",
        "seen": "`participant X timed out`",
        "means": "raise `timeout` in the participant spec, or coarsen that "
                 "side's mesh.",
        "observations": ["one side takes far too long", "the coupling hangs "
                         "on one participant", "the solver is stuck and never "
                         "finishes", "it hangs and I have to kill it",
                         "nothing happens for a very long time",
                         "the run deadlocks at startup",
                         "one participant waits forever for the other",
                         "it just hangs with no error"],
    },
    {
        "cat": "Relaxation",
        "seen": "`did not converge to tol=...: stopped ...`",
        "means": "in order: did the history still fall when the limit you stated "
                 "stopped it (then a wall_clock or a max_iter above it, or swap which side is Dirichlet); "
                 "with window=0, is theta right for this conductance ratio (section 4); "
                 "is it flat (a side that does not repeat its answer, or a sampled side); "
                 "do the two decks actually agree on units and material. NOT a result. If any participant is a "
                 "Monte-Carlo / sampled estimator, see the stochastic entry "
                 "below before touching any of that.",
        "observations": ["it ran out of iterations", "the residual never got "
                         "small enough", "the coupling will not finish",
                         "it is stuck and will not finish",
                         "it stops at the iteration limit",
                         "it never reaches the tolerance I asked for",
                         "convergence is painfully slow",
                         "the sub-iterations hit the maximum count every step",
                         "it takes far too many outer iterations"],
    },
    {
        "cat": "Relaxation",
        "seen": "residual stuck at O(1), oscillating",
        "means": "theta too large, or a SIGN error — the Neumann side is "
                 "pushing the flux the wrong way.",
        "observations": ["the residual goes up and down and never settles",
                         "the interface value flips back and forth",
                         "the answer bounces between two values",
                         "the interface oscillates in a checkerboard pattern",
                         "the transferred load has the wrong sign",
                         "the traction looks mirrored",
                         "the structure moves the opposite way to the load",
                         "the flux is pushed the wrong way",
                         "it ping-pongs between the participants and makes no "
                         "progress",
                         "the two sides chase each other and never settle"],
    },
    {
        "cat": "Relaxation",
        "seen": "residual GROWING, values exploding",
        "means": "theta above the contraction bound for this conductance ratio. "
                 "Halve it. See section 4.",
        "observations": ["the numbers keep getting bigger",
                         "the solution blows up", "the interface temperature "
                         "runs away", "the temperatures are becoming enormous",
                         "the values are growing without limit",
                         "huge unphysical numbers", "the answer diverges",
                         "it is unstable",
                         "it will not stabilise even with heavy "
                         "under-relaxation",
                         "the amplitude grows every step until it crashes",
                         "the displacement grows every coupling iteration "
                         "until it overflows",
                         "it goes unstable when one side is much stiffer or "
                         "much more conductive than the other"],
    },
    {
        "cat": "Conservation",
        "seen": "converged, but the ladder is NOT VERIFIED on the interface "
                "check: `flux_mismatch` (or a side's `reported_flux`) not "
                "falling, and above the field's own change between levels",
        "means": "most often the two sides' fluxes carry the same sign: one "
                 "written or applied with the wrong sign (section 5). Otherwise: different units on the two "
                 "sides, or one side exporting an INTEGRATED flux where the "
                 "other exports a DENSITY.",
        "observations": ["the two sides stopped agreeing",
                         "the two sides do not agree about the flux",
                         "each side reports a different amount of heat",
                         "energy is not conserved across the interface",
                         "what leaves one subdomain does not enter the other",
                         "the forces I send over do not add up to the same "
                         "total on the other side",
                         "the load transfer is not conservative",
                         "the total force before and after mapping differs",
                         "the energy at the interface grows every step",
                         "there is a flux imbalance at the interface",
                         "the lift one code computes is not the lift the "
                         "other one feels",
                         "the load one side applies is not the load the other "
                         "side receives",
                         "the transfer is not conservative"],
    },
    {
        "cat": "Conservation",
        "seen": "THE COUPLING STOPPED AT ITS TOLERANCE ON EVERY LEVEL, NOT VERIFIED ... the outward conormal flux "
                "needs each side's coefficient in its config.json",
        "means": "the interface check could not run, so nothing verified "
                 "conservation. The run is not wrong, it is unguarded. State "
                 "each side's coefficient in its config.json and keep its "
                 "field_level<k>.csv and interface_level<k>.csv dumps.",
        "observations": ["nothing checked the conservation",
                         "the result says the interface check could not run",
                         "there is no flux in my export"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "`NOT COUPLED: no participant lists imports_from`",
        "means": "nobody was given a partner's name, so nothing was exchanged. "
                 "The run is not a coupling.",
        "observations": ["nothing was exchanged between the codes",
                         "the two runs are independent of each other",
                         "nothing seems to be passed between the solvers",
                         "no data is transferred between the participants",
                         "neither side reacts to the other"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "`ONE-WAY: participant(s) X list no imports_from`",
        "means": "X never sees its partners. A note, not a failure — a "
                 "master/slave coupling really does look like this. If you "
                 "meant a two-way coupling, that is the bug.",
        "observations": ["only one side reacts to the other",
                         "one participant never changes",
                         "the coupling only goes one way",
                         "only one of the two codes actually moved",
                         "one program does nothing while the other updates",
                         "the feedback from one side is missing"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "`NOT COUPLED: no participant's export changed`",
        "means": "converged at iteration 2 with an exactly zero residual. Both "
                 "participants returned their initial guess: they are not "
                 "reading `imports.json`, or they are reading it under the "
                 "wrong partner name. THIS IS THE MOST CONVINCING WRONG RESULT "
                 "THE TOOL CAN PRODUCE — it looks like an instant, perfect "
                 "convergence.",
        "observations": ["it converged immediately",
                         "it converged on the second iteration",
                         "the residual was exactly zero",
                         "it converged far too fast",
                         "it converged on the very first step which seems too "
                         "good to be true",
                         "the answer is just my initial guess",
                         "the export did not change between iterations",
                         "the exported numbers are identical every iteration",
                         "the log prints the same number every iteration",
                         "the second program receives nothing",
                         "the field I send is not arriving"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "`exported non-finite ... at iteration N`",
        "means": "your solve diverged, and the coupling stopped there (a non-finite "
                 "export is divergence). Usually a subdomain with no essential BC "
                 "anywhere, which is singular.",
        "observations": ["I am getting nan in the output",
                         "nan appeared in the results",
                         "the values became infinite",
                         "inf and nan in the exported field",
                         "one subdomain has no boundary condition",
                         "the subdomain problem is singular",
                         "it crashed with nan after a few coupling steps",
                         "the displacements went to infinity"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "converged to a plausible but wrong answer",
        "means": "check `n_points` from each side on iteration 1: an empty or "
                 "wrongly located interface set gives a well-behaved solution "
                 "of the wrong problem. Then check that both sides use the same "
                 "units and the same interface coordinate.",
        "observations": ["it converged but the answer is wrong",
                         "everything looks fine but the number is wrong",
                         "the result is plausible and still wrong",
                         "the answer looks reasonable but does not match my "
                         "hand calculation",
                         "the number disagrees with the analytical solution",
                         "the two subdomains may not be touching",
                         "the interface is in the wrong place",
                         "there is a visible gap between the two subdomains",
                         "my interface meshes do not line up exactly",
                         "the two interfaces are misaligned",
                         "the two sides have different numbers of nodes on "
                         "the interface",
                         "the transferred field is spiky at the boundary "
                         "between the two meshes",
                         "the two surfaces do not coincide",
                         "each code is fine on its own but the coupled "
                         "outcome is nonsense"],
    },
    # ── rows below are not in the original table. Each is behind a fixture. ──
    {
        "cat": "Silent-wrong",
        "seen": "converged, EMPTY `validation`, and still wrong",
        "means": "a UNIT MISMATCH between the two decks passes every check the "
                 "tool has. Conservation is a property of the fixed point and "
                 "holds whatever units the boundary data is in, so the two "
                 "sides' fluxes still cancel, the residual falls and the validation block stays "
                 "empty while the interface value is out by tens of percent. "
                 "NOTHING INSIDE `couple` CAN SEE THIS. The only detector is an "
                 "independently computed answer for the same quantity — a "
                 "monolithic re-solve of the un-split problem, or a closed form "
                 "— compared against the converged interface state.",
        "observations": ["it converged but the answer is wrong",
                         "every check passed and the number is still wrong",
                         "the answer does not match my hand calculation or a "
                         "reference solution",
                         "the validation block is empty and I do not trust it",
                         "one deck is in celsius and the other in kelvin",
                         "the two sides use different units",
                         "the value is off by a factor of a thousand",
                         "it came out a thousand times too large",
                         "the field arrives scaled by some random factor",
                         "the magnitude is wrong by a clean power of ten",
                         "the coupled outcome is offset by a constant "
                         "everywhere",
                         "everything is shifted by the same amount",
                         "the deformation is about half of what the "
                         "experiment shows",
                         "the outcome disagrees with a published measurement",
                         "the residual goes down but the physics is wrong",
                         "one field is transferred and the receiving code "
                         "produces garbage"],
    },
    {
        "cat": "Silent-wrong",
        "seen": "a wrong material on BOTH sides moves the flux and NOT the "
                "interface value",
        "means": "if both subdomains carry the same wrong factor on their "
                 "material coefficient, the CONDUCTANCE RATIO is unchanged, so "
                 "the interface value lands exactly where it should and only "
                 "the flux is wrong. Checking the primary interface quantity — "
                 "the temperature, the displacement — CANNOT detect it, and "
                 "neither can the balance. Check the FLUX against an "
                 "independent answer as well as the value.",
        "observations": ["the interface temperature is right but the heat flow "
                         "is wrong", "the value is right and the flux is not",
                         "the material may be wrong on both sides"],
    },
    {
        "cat": "Stochastic",
        "seen": "`did not converge` with the residual FLAT rather than falling",
        "means": "a Monte-Carlo participant (DSMC, any sampled estimator) "
                 "returns a slightly different export every time it is asked "
                 "the same question, so the residual has a FLOOR at the size of "
                 "that scatter and a `tol` underneath it can never be met. The "
                 "run is right and the verdict is useless. Pass "
                 "`noise_replicates` (2 or more; more give a larger floor, which an "
                 "iterate's noise exceeds less often): `couple` then runs each "
                 "participant that many times on the SAME imports, takes the largest "
                 "residual between independent replicates, and judges "
                 "convergence against max(tol, that floor) over a block mean. "
                 "It returns `noise_floor`, and ANY tolerance you or whoever "
                 "judges the run then apply must be at least that floor. A "
                 "floor measured as exactly zero on a Monte-Carlo code means "
                 "its seed does not change between runs: the run is repeatable, not converged.",
        "observations": ["the residual stops falling and stays there",
                         "the residual plateaus",
                         "it never converges no matter how many iterations",
                         "one side is a particle code",
                         "my solver gives a slightly different answer every "
                         "time", "monte carlo noise", "the physics looks right "
                         "but it reports failure",
                         "a rerun gives a different number",
                         "repeating the identical run does not repeat"],
    },
]


def _failure_table() -> str:
    rows = "\n".join(f"| {r['seen']} | {r['means']} |" for r in _FAILURE_ROWS)
    return (
        "| What you see | Cause |\n"
        "|--------------|-------|\n" + rows)


def coupling_pitfall_entries() -> list[str]:
    """The failure rows in the `[Category] ... Signal: ...` shape the rest of
    the catalog uses, so `knowledge(topic='coupling', signal=...)` can route a
    symptom to one. Generated from `_FAILURE_ROWS`, never maintained twice."""
    out = []
    for r in _FAILURE_ROWS:
        obs = "; ".join(r["observations"])
        out.append(f"[Coupling][{r['cat']}] {r['means']} "
                   f"Signal: {r['seen']} — in plain words: {obs}.")
    return out


# ══════════════════════════════════════════════════════════════════════════
# SEARCH — routing a described SYMPTOM to the entry that explains it
# ══════════════════════════════════════════════════════════════════════════
#
# The query is what a person SAW; the entries are what the tool PRINTS and what
# the author of the entries thought the symptom sounded like. Those two
# vocabularies overlap far less than either author expects, and a self-check by
# the person who wrote the entries measures almost nothing — they share a
# vocabulary with themselves by construction.
#
# THIS SCORER IS THE SECOND ONE. The first was a plain token overlap divided by
# the query length, and a hostile third-party pass with a hundred queries it
# wrote before reading anything measured it at ~62% recall and ~52% top-1. Three
# faults, all structural, all fixed here:
#
#   1. DIVIDING BY THE QUERY LENGTH PENALISED DETAIL. `nan` found the right
#      entry; `solver crashed with nan after the third coupling step` found
#      nothing, because one match out of seven tokens fell under the threshold.
#      That is backwards: a user who types more has told you more. The score is
#      now driven by the BEST evidence in the query (`core`), with coverage only
#      breaking ties, so extra words can never remove a hit.
#   2. EVERY TOKEN COUNTED THE SAME, so `interface`, `iteration`, `step` and
#      `mesh` — which appear in most entries — decided the ranking, and the
#      wordiest entry became a magnet that topped queries about energy balance
#      and about flux imbalance. Tokens are IDF-weighted against the entry set
#      now, so a word that appears everywhere carries nothing and `energy` beats
#      `interface`.
#   3. THE ENTRIES SPEAK THERMAL AND HALF THE USERS SPEAK MECHANICS. Every
#      force / load / traction / pressure / mapping phrasing missed, including
#      the two highest-value entries in the table. Hence SYNONYMS, plus a much
#      wider set of `observations` on the rows themselves.
#
# A fourth, cheap: a stem that is not in the vocabulary is retried as a
# five-character prefix, so `oscilating` still reaches `oscillating`.

_STOP = {
    "the", "and", "but", "for", "with", "that", "this", "was", "were", "are",
    "its", "it", "is", "not", "you", "your", "have", "has", "had", "did",
    "does", "from", "into", "out", "off", "get", "got", "when", "what", "why",
    "how", "all", "any", "one", "two", "both", "same", "each", "still", "just",
    "only", "very", "some", "there", "then", "than", "them", "they", "their",
    "which", "who", "will", "would", "can", "could", "should", "about", "run",
    "runs", "ran", "code", "codes", "side", "sides", "thing", "things", "make",
    "made", "see", "saw", "look", "looks", "like", "way", "ways", "use", "used",
    "problem", "result", "results", "answer", "answers", "give", "gives",
    "solver", "solvers", "simulation", "case", "model", "keep", "keeps",
    # Generic English that a blind tester caught ACTING AS THE DECIDING TOKEN:
    # `much` alone returned the contraction-bound row (it appears in "much
    # stiffer"), `slightly` returned the Monte-Carlo row, `second` collided
    # "the second program" with "the second iteration", and `condition`
    # returned the singular-subdomain row from the words "boundary condition".
    # An intensifier or an ordinal is not evidence about a failure mode.
    "much", "many", "slightly", "little", "second", "third", "condition",
    "seem", "seems", "actually", "really", "quite", "rather", "even",
}

# Query vocabulary -> entry vocabulary. Every group below was written from a
# recorded MISS, not from imagination: these are the words engineers actually
# used for symptoms the table already covered.
SYNONYMS: dict[str, tuple[str, ...]] = {
    # a structural engineer's word for the thing the table calls a flux
    "force": ("flux", "conserv"), "forc": ("flux", "conserv"),
    "load": ("flux",), "traction": ("flux",), "pressure": ("flux",),
    "stress": ("flux",), "heat": ("flux",),
    "transfer": ("flux", "exchang"), "mapping": ("interpolat", "point"),
    "conservative": ("conserv", "balanc"), "conservation": ("conserv", "balanc"),
    "imbalance": ("balanc", "conserv"), "sum": ("balanc", "conserv"),
    "total": ("balanc", "conserv"),
    # runaway
    "explod": ("blow", "grow", "stabil"), "explode": ("blow", "grow", "stabil"),
    "explosion": ("blow", "grow"), "infinity": ("infinit",),
    "overflow": ("infinit", "grow"), "unstable": ("stabil", "blow"),
    "instabil": ("stabil", "blow"), "unstabl": ("stabil", "blow"),
    "runaway": ("grow", "blow"), "diverg": ("blow", "grow"),
    "enormou": ("enormou", "huge", "grow"), "huge": ("huge", "grow"),
    "bigger": ("grow",), "amplitude": ("oscillat", "grow"),
    "checkerboard": ("oscillat",), "bounc": ("oscillat", "flip"),
    "flip": ("flip", "oscillat"), "wobbl": ("oscillat",),
    # a stalled process
    "deadlock": ("hang", "stuck"), "freeze": ("hang", "stuck"),
    "frozen": ("hang", "stuck"), "wait": ("hang", "stuck"),
    "stall": ("hang", "stuck", "plateau"), "hung": ("hang",),
    # geometry that does not meet
    "gap": ("touch", "meet"), "misalign": ("touch", "meet", "place"),
    "align": ("touch", "meet", "place"), "overlap": ("touch", "meet"),
    "coincid": ("touch", "meet"),
    # magnitude errors, which is what a unit mismatch looks like
    "factor": ("unit", "celsiu", "kelvin"), "scale": ("unit",),
    "scaled": ("unit",), "thousand": ("unit",), "million": ("unit",),
    "magnitude": ("unit",), "convert": ("unit",), "conversion": ("unit",),
    # sign
    "mirror": ("sign", "opposit"), "opposit": ("sign", "opposit"),
    "revers": ("sign", "opposit"), "backward": ("sign", "opposit"),
    "inward": ("sign",), "outward": ("sign",), "negativ": ("sign",),
    # the iteration
    "subiteration": ("iteration",), "substep": ("iteration",),
    "sweep": ("iteration",), "relaxation": ("relaxation", "theta"),
    "underrelaxation": ("relaxation", "theta"),
    "stochast": ("carlo", "sampl", "nois"), "random": ("carlo", "sampl", "nois"),
    "particl": ("carlo", "sampl", "nois"), "dsmc": ("carlo", "sampl", "nois"),
    "plateau": ("plateau", "stop", "fall"),
    "nonsens": ("wrong",), "garbage": ("wrong",), "rubbish": ("wrong",),
    "bogus": ("wrong",), "implausibl": ("wrong",),
}


def _stem(w: str) -> str:
    for suf in ("ings", "ing", "ies", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def _toks(s: str) -> list[str]:
    import re as _re
    return [_stem(w) for w in _re.findall(r"[a-zA-Z_]{3,}", s.lower())
            if w not in _STOP]


def _hay(r: dict) -> str:
    """Everything an entry can be matched against — INCLUDING its category.
    Leaving the category out meant that typing the word the row is filed under,
    `conservation` or `relaxation`, matched nothing at all."""
    return " ".join([r["cat"], r["seen"], r["means"], *r["observations"]])


_SEARCH_INDEX: dict = {}


def _search_index() -> dict:
    """Entry token sets plus an IDF weight per token, built once."""
    if _SEARCH_INDEX:
        return _SEARCH_INDEX
    import math
    sets = [set(_toks(_hay(r))) for r in _FAILURE_ROWS]
    n = len(sets)
    df: dict[str, int] = {}
    for s in sets:
        for tok in s:
            df[tok] = df.get(tok, 0) + 1
    scale = math.log(n + 1)
    idf = {tok: math.log((n + 1) / (d + 1)) / scale for tok, d in df.items()}
    prefixes: dict[str, set[str]] = {}
    for tok in df:
        if len(tok) >= 6:
            prefixes.setdefault(tok[:5], set()).add(tok)
    _SEARCH_INDEX.update({"sets": sets, "idf": idf, "prefixes": prefixes,
                          "vocab": set(df)})
    return _SEARCH_INDEX


# A prefix rescue is a GUESS, so it is worth less than a real match, and it is
# never allowed to be the ONLY evidence. `install` shares five characters with
# `instant`, so a conda question was answered with "it converged at iteration 2
# with an exactly zero residual" — a confidently wrong answer, which is the
# worst thing this search can produce. So a prefix match is discounted AND
# cannot supply `core`: it can lift an entry another token already reached, and
# nothing more. That is enough for the case it exists for, a typo inside a
# sentence whose other words are right.
_PREFIX_WEIGHT = 0.8

# An entry must match at least one query token this informative. Coverage alone
# must never be enough: `wrong`, `converging`, `interface` and `mesh` appear
# across most of the table, and an entry selected by those has been selected by
# nothing. This is what stops a one-word query from returning five rows.
#
# Both constants were chosen by SWEEPING them against two independent blind
# query sets — one from each hostile tester — and taking the point where recall
# on the first set is unchanged and refusals are highest. They trade precision
# against recall directly and cannot be tuned to fix both.
_CORE_MIN = 0.55

# The verbatim-containment bonuses are strong evidence and were firing on any
# query short enough to be a substring of somebody's observation — `wrong` is
# inside eight of them. They need a phrase, not a word.
_PHRASE_MIN_CHARS = 12

# WHAT AN UNRECOGNISED WORD COSTS. A word the table has never heard of used to
# be scored at the MAXIMUM weight in the coverage denominator, so every extra
# word an engineer typed pushed the right entry down — `handshake` returned all
# four handshake rows and `handshake never completes` returned nothing. That is
# the exact fault this scorer was rewritten to remove, reintroduced through the
# denominator, and a second blind tester found it by typing sentences instead of
# phrases. An unknown word is weak evidence of anything, so it now costs little.
_UNKNOWN_W = 0.12


def _synonyms_for(tok: str) -> tuple[str, ...]:
    """SYNONYM keys are written as stems, but `_stem` strips only -ing/-ed/-s
    and friends, so `wobble` never became `wobbl` and the entry it pointed at
    was unreachable from the most natural spelling of the word. Try the token,
    its stem, and its e-less form."""
    for k in (tok, _stem(tok), tok[:-1] if tok.endswith("e") else tok):
        hit = SYNONYMS.get(k)
        if hit:
            return hit
    return ()


def _expand(tok: str, vocab: set[str], prefixes: dict) -> dict[str, float]:
    """The entry-vocabulary tokens this query token can stand for, each with the
    confidence it carries."""
    out = {tok: 1.0}
    for s in _synonyms_for(tok):
        out.setdefault(s, 1.0)
    if tok not in vocab and len(tok) >= 6:
        for cand in prefixes.get(tok[:5], set()):
            out.setdefault(cand, _PREFIX_WEIGHT)
    return out


# Above this, an entry is returned. Chosen so that a query whose only match is a
# word appearing across most of the table — `wrong`, `converging`, `interface` —
# falls below it, while a single informative word on its own clears it.
_THRESHOLD = 0.60


def coupling_signal_search(signal: str, limit: int = 5) -> list[str]:
    """Rank the coupling failure entries against a free-text symptom.

    Score per entry:
      3.0   the whole query appears verbatim in the entry
      2.0   the query and one of the entry's plain-language observations
            contain each other
      0.7 * core  + 0.3 * coverage
            `core` is the IDF weight of the single most informative query token
            the entry matches, so extra words cannot take a hit away. `coverage`
            is the share of the query's weight the entry explains, and breaks
            ties towards the entry that accounts for more of what was said; an
            unrecognised word carries almost no weight there, or coverage would
            punish detail through the back door.
    """
    idx = _search_index()
    idf, vocab, prefixes = idx["idf"], idx["vocab"], idx["prefixes"]
    raw = _toks(signal)
    if not raw:
        return []
    # De-duplicate but keep the expansion per distinct token.
    expanded = {t: _expand(t, vocab, prefixes) for t in dict.fromkeys(raw)}
    # An unmatched token still costs coverage: it is part of what was said.
    denom = sum(max((idf.get(e, _UNKNOWN_W) * c for e, c in exp.items()),
                    default=_UNKNOWN_W)
                for exp in expanded.values()) or 1.0
    low = signal.lower().strip()
    phrase = len(low) >= _PHRASE_MIN_CHARS
    scored = []
    for i, (r, entry) in enumerate(zip(_FAILURE_ROWS, coupling_pitfall_entries())):
        toks = idx["sets"][i]
        core = 0.0
        got = 0.0
        for exp in expanded.values():
            hits = [(idf.get(e, 0.0) * c, c) for e, c in exp.items()
                    if e in toks]
            if not hits:
                continue
            w, conf = max(hits)
            got += w
            if conf >= 1.0:                 # a guess never becomes the evidence
                core = max(core, w)
        score = 0.7 * core + 0.3 * (got / denom) if core >= _CORE_MIN else 0.0
        if phrase and low in _hay(r).lower():
            score += 3.0
        if phrase:
            for o in r["observations"]:
                if low in o.lower() or o.lower() in low:
                    score += 2.0
                    break
        if score > _THRESHOLD:
            scored.append((score, entry))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:limit]]


_FAILURES = '''\
## 7. FAILURE MODES, and what each one actually means

''' + _failure_table() + '''

Reach these from a SYMPTOM instead of reading the table:
`knowledge(topic='coupling', signal='<what you actually saw>')` — describe the
observation in your own words, no mechanism needed, e.g.
`signal='it converged but the answer is wrong'`.

AND THERE IS A SECOND INDEX, which you want when there is NOTHING to paste.
The table above is what this tool PRINTS. The failures that cost the most print
nothing at all — a unit mismatch, a wrongly applied interface sign, a
participant that never reads its imports, a lossy mapping — and those live as
corpus entries whose Signal clauses say outright that you would see nothing,
rather than inventing a symptom you would not:

    knowledge(topic='pitfalls', solver='coupling', signal='<what you saw>')
    knowledge(topic='pitfalls', solver='coupling', physics='silent_wrong')

The groups are silent_wrong, participant_contract, verification_limits,
capability_limits and fsi. They are also the entries the project's own coverage
criterion counts for coupling, so they are the ones with fixtures behind them.
The `fsi` group is the fluid-structure-specific set — the traction sign, the
added-mass instability, the ALE mesh, and the two modes in which a one-way or
sign-flipped FSI passes every conservation check there is.

FIRST THING TO DO WHEN A COUPLING FAILS: delete `imports.json` from each
work_dir and run each participant script by hand there. That exercises the
iteration-1 fallback path and tells you whether the failure is in the physics
or in the handshake. Nearly every coupling failure is visible there.

SECOND THING: check that the interface really is shared. Print each side's
`n_points` and the first and last coordinate. Two subdomains that do not touch,
or touch at a coordinate one of them rounds differently, produce exactly the
"converged to the wrong answer" symptom.
'''


def _index(names: list[str]) -> str:
    rows = "\n".join(
        f"  knowledge(topic='coupling', solver='{n}', signal='participant')"
        for n in names)
    return f'''\
## 8. PER-BACKEND PARTICIPANT SCRIPTS — one call each

Each of these serves the participant CONTRACT for that backend (solve elided) in parts,
for a client that cannot read files; write_participant_contract(solver=..., path=...)
writes it whole into the participant's `work_dir` (prepare_coupling writes each side's config.json,
and the side's served contract where one is served for it),
and its reply lists the traps specific to it. Edit the
marked block, run it once by hand, then call `couple`.

For a separately shipped role or variant, request it explicitly, for example
`signal='participant:neumann'`, `signal='participant:elastic'`,
`signal='participant:transient'`, or `signal='participant:3d'`.

{rows}

FLUID-STRUCTURE INTERACTION is its own pattern rather than a backend — a
vector traction one way, a displacement the other, and the fluid consuming it
by moving its mesh:

  knowledge(topic='coupling', solver='fsi')

preCICE instead of this driver:  knowledge(topic='precice', solver='<name>')
4C-native thermo-structural:     knowledge(topic='tsi')
'''


_BACKEND_ORDER = ["fenics", "fourc", "ngsolve", "skfem", "dune", "dealii",
                  "febio", "kratos", "sparta"]


_RECAP = '''\
## The contract, in case you landed here first

Your script runs in `work_dir` with no arguments. It reads `imports.json`
(`{partner_name: InterfaceData}` — ABSENT or empty on iteration 1, so it must
have a fallback) and writes `exports.json` (ONE InterfaceData:
`{"field_name","n_points","coordinates","values","normal_fluxes"}`). Export the
same number of points in the same order every iteration, write `exports.json`
last, and EXIT 0 — the driver requires the file AND a zero exit code, so a
solver that writes its last iterate and then aborts ends the run instead of
being coupled on. The driver does NOT copy your script into `work_dir` and does
NOT interpolate between the two meshes.

Dirichlet side = imports a VALUE, exports the resulting FLUX.
Neumann side  = imports a FLUX, exports the resulting VALUE.
Apply the partner's flux number UNCHANGED; export your own flux with respect to
YOUR outward normal, so the two sides' fluxes carry opposite signs.

Full contract, relaxation guidance and failure modes: `knowledge(topic='coupling')`.
'''


# CODE GOES OUT AS FILES (decision D4). Every participant contract, the 4C and DUNE-fem scaffolds, the
# deal.II programs and their CMakeLists.txt reach the agent through the write-contract route
# (write_participant_contract, prepare_coupling), which writes them into the side's folder; a knowledge reply
# names the file, the call that writes it and what to read in it. The payloads below still carry the fenced
# texts (the door scaffold and the lint's served lines are read back from them); every fence that is a
# delivered file is recorded here as it is built, so files_not_code() puts the pointer in its place.
_FILE_FENCES: dict = {}


def _file_fence(lang: str, text: str, key: str, word: str = "", name: str = "", delivered: str = "") -> str:
    """The fenced `text` a payload shows, recorded as the file it is: the contract of `key` and variant `word`
    (name ''), or the file `name` written beside that contract; `delivered` is the text the writer puts on disk
    when the payload shows another view of it (the lean contract). Returns the fence unchanged."""
    fence = f"```{lang}\n{text}```"
    _FILE_FENCES[fence] = (key, word, name, delivered or text)
    return fence


def marked_regions(text: str) -> tuple:
    """(EDIT THIS BLOCK regions, elided solve holes) of a served contract, counted from its markers: a door
    scaffold marks each hole by a pair of banner lines."""
    edit_blocks = text.count("# ── EDIT THIS BLOCK")
    solve_holes = text.count("THE SOLVE ITSELF IS YOURS AND IS NOT SERVED HERE")
    if not solve_holes:
        solve_holes = sum(1 for ln in text.splitlines()
                          if ln.lstrip().startswith("# ── SOLVE") and "DOES NOT SERVE THIS" in ln) // 2
    return edit_blocks, solve_holes


def _file_pointer(key: str, word: str, name: str, text: str) -> str:
    """What a knowledge reply carries where a delivered file's text used to be."""
    lines = text.count("\n")
    variant = f", variant='{word}'" if word else ""
    call = f"write_participant_contract(solver='{key}', path=<side folder>/participant_<side>.py{variant})"
    if name.endswith(".cc"):
        holes = text.count("IS YOURS AND IS NOT SERVED HERE")
        return (f"[FILE, NOT PRINTED IN THIS REPLY: {name} ({lines:,} lines), the program the wrapper builds and "
                f"runs, its {holes} holes elided. The same {call} writes it beside the wrapper, with its "
                f"CMakeLists.txt, and its reply maps the program's holes. Read in the file the comment above each "
                f"hole: the names it may use, what it must leave set and what the lines after it check.]\n")
    if name:
        return (f"[FILE, NOT PRINTED IN THIS REPLY: {name} ({lines:,} lines), written beside the wrapper by the "
                f"same {call}.]\n")
    path, label, _err = resolve_participant(key, word)
    fname = path.name if path is not None else f"participant_{key}{'_' + word if word else ''}.py"
    edit, holes = marked_regions(text)
    read = [x for x, present in (("its docstring (its side, what it reads)", text.lstrip().startswith(('"""', "'''"))),
                                 ("its EDIT THIS BLOCK region", edit > 0),
                                 ("each hole's banner", holes > 0)) if present]
    elided = "solve elided" if holes else "no hole: its solve is the program it runs"
    return (f"[FILE, NOT PRINTED IN THIS REPLY: {fname}, {key}'s {label} contract ({lines:,} lines, {elided}). "
            f"{call} writes it whole with its comments, prepare_coupling for each side it is served for; "
            f"that reply maps "
            f"each hole (its lines, its contract in words, the names it must leave set) and carries {key}'s facts "
            f"and traps."
            + (f" Read in the file {', '.join(read[:-1]) + ' and ' + read[-1] if len(read) > 1 else read[0]}."
               if read else "") + "]\n")


def files_not_code(text: str) -> str:
    """`text` with every recorded delivered-file fence replaced by its pointer, and the 4C deck grammar the 4C
    traps repeat replaced by one line (the grammar's prose closes a 4C reply and its skeletons are files)."""
    if not isinstance(text, str):
        return text
    for fence, (key, word, name, body) in list(_FILE_FENCES.items()):
        if fence in text:
            text = text.replace(fence, _file_pointer(key, word, name, body).rstrip("\n"))
    if _FOURC_GRAMMAR_BULLET and _FOURC_GRAMMAR_BULLET in text:
        text = text.replace(_FOURC_GRAMMAR_BULLET, _FOURC_GRAMMAR_POINTER)
    return text


def _threed_block(script_name: str) -> str:
    """The 3-D participant, when one ships for this backend.

    Every participant in the corpus meshes a rectangle and samples the
    partner along a straight interface by ONE coordinate. In 3-D the
    interface is a plane, and the three things that change are all invisible
    until they cost you an order.
    """
    p = _PARTICIPANT_DIR / f"participant_{script_name}_3d.py"
    if not p.is_file():
        return ""
    return (
        "\n## THE 3-D PARTICIPANT — a plane interface, not a line\n\n"
        "Three things differ from 2-D, each measured rather than asserted:\n\n"
        "  * THE DENSITY IS SOLVED ON THE FACE'S OWN CELLS, not along lines: "
        "f_i = int q phi_i dA is an AREA integral. Measured on Q1 hexahedra "
        "(a manufactured field on the unit cube, n = 6, 12, 24): with the "
        "face's quadrilaterals the interface integral of the density is "
        "-0.51960, -0.52063, -0.52054 against an exact -0.52046, while the "
        "same values solved along each line of nodes with a line's mass "
        "matrix give -0.0765, -0.0408, -0.0211 and head for 0 — scaled by "
        "exactly h, the flux field itself the right shape (correlation "
        "0.9997 to 1.0000). That is the failure mode where conservation "
        "breaks and nothing else looks wrong.\n"
        "  * RESAMPLING ORDER MATTERS TO THE PARTNER, NOT TO YOU. Cubic "
        "against bilinear interpolation between non-matching interface "
        "grids, everything else identical: the VOLUME field converges at "
        "1.98 either way, but the interface flux the partner consumes falls "
        "from 1.97 to 1.32. Your own answer does not notice; the coupling "
        "does.\n"
        "  * THE RIM IS A BIGGER SHARE OF A PLANE THAN THE ENDS ARE OF A "
        "LINE. Nodes on the interface rim that also sit on an outer boundary "
        "carry that boundary's reaction too: 96 of 625 nodes (15%) at n=24 "
        "in 3-D against 2 of 25 (8%) in 2-D. Their rows are dropped (held "
        "true for the whole rim lines): kept, the whole-interface density "
        "loses its order outright (L2 order 0.55, 0.53; its max error 1.5 "
        "times the flux at every level) and its L2 error is 39x, 155x and "
        "584x the held one (measured on the same Q1 case, n = 6, 12, 24).\n\n"
        + _file_fence("python", _serve_participant(p), script_name, "3d") + "\n")


def _transient_block(script_name: str) -> str:
    """The time-dependent participant, when one ships for this backend.

    Every participant in the corpus used to be STEADY, and the word
    "transient" appeared nowhere in the core coupling text. A coupled problem
    with time-dependent physics therefore had no starting point at all.
    """
    p = _PARTICIPANT_DIR / f"participant_{script_name}_transient.py"
    if not p.is_file():
        return ""
    return (
        "\n## THE TRANSIENT PARTICIPANT — time-dependent coupling\n\n"
        "Two things about a time-dependent coupling that a steady one never "
        "makes you decide:\n\n"
        "  * WHAT ONE INVOCATION COVERS. This participant marches the WHOLE "
        "time window per call and exchanges the entire trace: `values[i][n]` "
        "is the value at step n, `normal_fluxes[i][n]` the flux over step n. "
        "Coupling once per time step is NOT reachable inside a single "
        "`couple` call — InterfaceData carries exactly five keys, so there is "
        "nowhere to say which step a payload belongs to; the driver re-runs "
        "participants on identical imports to measure sensitivity, so hidden "
        "time state reads as noise; and the convergence test is 'the export "
        "stopped changing', which a self-advancing participant satisfies "
        "while its partner is at a different step. Per-step coupling means "
        "owning the outer loop yourself, one driver call per step, with "
        "restart files.\n"
        "  * THE EXPORTED FLUX IS THETA-AVERAGED. A theta-scheme residual "
        "recovers `theta*q^(n+1) + (1-theta)*q^n`, not the flux at the new "
        "time, and that average is exactly what the Neumann side's "
        "theta-combined right-hand side needs. Exporting it as 'the flux at "
        "t^(n+1)' injects an O(dt) error that looks like a scheme stuck at "
        "first order.\n\n"
        + _file_fence("python", _serve_participant(p), script_name, "transient") + "\n"
        + _program_behind(script_name, "transient"))


def _program_behind(script_name: str, request: str) -> str:
    """The program a wrapper runs, with its CMakeLists.txt, to sit right behind the
    wrapper's block ('' for a contract with no program). A deal.II transient side
    was served its wrapper alone, and the steady program sat past the reply's cut
    (measured on a transient coupled round)."""
    files, err = participant_companions(script_name, request)
    if not files and not err:
        return ""
    if err:
        return f"\n[{err}]\n"
    return ("\n" + _dealii_program_head(files[0][0])
            + _file_fence("cpp", files[0][1], script_name, request, files[0][0]) + "\n\n"
            + "".join(_file_fence("cmake", tx, script_name, request, nm) + "\n" for nm, tx in files[1:]))


def _role_block(script_name: str) -> str:
    """The OTHER interface role, when a backend ships a second participant.

    A backend's payload used to carry exactly one script. Where that script
    implements only one side — Kratos shipped the Dirichlet side and nothing
    else — an agent handed the opposite role got prose and had to write the
    participant itself. Two coupled problems in the recorded runs needed
    Kratos on the Neumann side; both failed.
    """
    p = _PARTICIPANT_DIR / f"participant_{script_name}_neumann.py"
    if not p.is_file():
        return ""
    return (
        "\n## THE NEUMANN-SIDE PARTICIPANT — a separate contract for the other role (solve elided)\n\n"
        "The base contract is the DIRICHLET side (imports the partner's `values`, fixes them, exports the "
        "consistent reaction flux). This one imports the partner's `normal_fluxes`, applies them UNCHANGED "
        "as the natural boundary condition and exports the interface values its solve produced. Use the role "
        "the problem assigns this subdomain; they are not interchangeable.\n\n"
        + _file_fence("python", _serve_participant(p), script_name, "neumann") + "\n")


def _vector_block(script_name: str) -> str:
    """The VECTOR (elasticity) participant, when one ships for this backend.

    Four of these — fenics, ngsolve, skfem, dealii — sat in
    data/coupling_participants/ and were served to nobody: the per-backend
    payload only ever carried the scalar heat script, so an agent asked to
    couple ELASTICITY was handed a temperature participant and one line of
    prose ("replace temperature with displacement, flux with traction"). Four
    coupled problems in the recorded runs were vector problems; the agents
    rewrote from scratch and ran out of budget.

    Appended automatically wherever the file exists, so adding a backend's
    vector participant to the directory is enough to serve it.
    """
    p = _PARTICIPANT_DIR / f"participant_{script_name}_elastic.py"
    if not p.is_file():
        return ""
    return (
        "\n## VECTOR (ELASTICITY) VARIANT — use this one when the coupled "
        "field is displacement\n\n"
        "The exchanged quantity is a TRACTION vector, not a scalar flux: "
        "`values` and `normal_fluxes` carry one entry PER COMPONENT per "
        "interface point, in the same node order on both sides. The Dirichlet "
        "side imports displacements and exports the traction it needed; the "
        "Neumann side imports that traction and exports the displacement it "
        "produced. Recover the traction variationally (the interface "
        "reactions of the assembled residual), never by differencing the "
        "displacement field — a differenced traction converges one order too "
        "slowly and drags the coupled field order down with it.\n\n"
        + _file_fence("python", _serve_participant(p), script_name, "elastic") + "\n"
        + _program_behind(script_name, "elastic"))




def _thermo_notice(script_name: str) -> str:
    """One paragraph after the payload's title, for a backend that ships a
    thermo-elastic contract: the physics-less call is told where the other
    contract is. Measured 2026-09-11: a thermo-elastic cell's worker called the
    door without physics, got the scalar contract, invented a TSI deck from
    memory ("TSI CONTROL is not a valid section") and filed a blocker."""
    have = [(lbl, phys) for key, lbl, phys in (
        ("thermoelastic", "the interface carries TEMPERATURE AND DISPLACEMENT together "
                          "(T, ux, uy in; heat flux and traction out)", "thermoelastic"),
        ("elastic", "the exchanged field is a DISPLACEMENT (a traction returned)", "elasticity"),
        ("transient", "the problem is TIME-DEPENDENT (the served contract marches the whole "
                      "time window per call and exchanges the trace)", "transient"),
        ("3d", "the domain is THREE-DIMENSIONAL with a planar interface", "3d"))
        if (_PARTICIPANT_DIR / f"participant_{script_name}_{key}.py").is_file()]
    # THE FSI CONTRACTS ARE NAMED THE OTHER WAY ROUND -- participant_fsi_solid_<code>.py -- so the
    # loop above cannot see them, and until 2026-09-14 the only way to reach them was to pass 'fsi'
    # as if it were a SOLVER name. An agent coupling a fluid to a structure calls this door with its
    # own code and, without this line, is handed the single-field contract with nothing to suggest
    # otherwise.
    if any((_PARTICIPANT_DIR / f"participant_fsi_{part}_{script_name}.py").is_file()
           for part in ("solid", "fluid")):
        have.append(("the interface carries a FLUID TRACTION and a STRUCTURAL DISPLACEMENT "
                     "(a fluid-structure task)", "fsi"))
    if not have:
        return ""
    # Same defect for every variant, measured 2026-09-11 (thermo-elastic) and
    # 2026-09-13 (vector, transient, 3-D): without the physics word the reply
    # leads with the scalar contract and the variant sits past every cut.
    return ("\nWHICH CONTRACT BELOW IS YOURS. The one below is the single-field STEADY 2-D "
            f"(scalar) contract. If instead\n"
            + "".join(f"  * {lbl}: call knowledge(topic='coupling', solver='{script_name}', "
                      f"physics='{phys}')\n" for lbl, phys in have)
            + "and use the contract THAT reply leads with. Without the physics word this door "
              "leads with the single-field (scalar) contract.\n")


def _thermoelastic_block(script_name: str) -> str:
    """The THERMO-ELASTIC participant (temperature AND displacement through
    one interface state), when one ships for this backend.

    Measured 2026-09-11 on the thermo-mechanical coupled cell: three runs
    that were handed the scalar heat contract and the sentence "4C has no
    2-D TSI element" filed give-ups, one of them with the solves already on
    disk. The contract exists for two codes now (4C as the Dirichlet side --
    two runs per iteration, 4C's own boundary flux and reaction monitor as
    the recovery -- and FEniCSx in both roles), validated by execution at
    three mesh levels against a manufactured thermo-elastic solution.
    Appended wherever the file exists; `knowledge(topic='coupling',
    solver=..., physics='thermoelastic')` serves it FIRST.
    """
    p = _PARTICIPANT_DIR / f"participant_{script_name}_thermoelastic.py"
    if not p.is_file():
        return ""
    return (
        "\n## THERMO-ELASTIC VARIANT — temperature AND displacement through ONE "
        "interface (solve elided)\n\n"
        "Use this contract when the task transmits temperature and displacement "
        "together across the interface (steady thermoelasticity split into "
        "subdomains). `values` = [T, ux, uy] and `normal_fluxes` = [q, qx, qy] "
        "per interface point, the traction in the SAME sign convention as the "
        "heat flux -- minus the flux of the conserved quantity through this "
        "side's outward normal -- so the two sides' exports cancel componentwise "
        "and the Neumann side applies the partner's numbers UNCHANGED. A task "
        "that asks for the OUTWARD traction sigma.n_out gets minus the exported "
        "(qx, qy). Both are recovered from THIS side's own assembled systems "
        "(4C: its own boundary-flux VTU and its Dirichlet reaction monitor), "
        "never by differencing a P1 field on the boundary.\n\n"
        + _file_fence("python", _serve_participant(p), script_name, "thermoelastic") + "\n")


def _scaffold_first(traps: str):
    """When a backend's traps carry a config-driven scaffold (a fenced block
    that reads ./config.json -- 4C and DUNE-fem tonight), that scaffold IS
    the contract: it is what prepare_simulation's reveal serves, and it is
    the one validated by execution. Measured 2026-09-11: the door's first
    block was the older file contract while the scaffold sat 30k characters
    later under the traps, so the first reply of a session served one script
    and the reveal another. Returns (scaffold_block, traps_without_it) or
    (None, traps)."""
    pos = 0
    while True:
        i = traps.find("```python", pos)
        if i < 0:
            return None, traps
        j = traps.find("```", i + 9)
        if j < 0:
            return None, traps
        block = traps[i:j + 3]
        if "config.json" in block and "imports.json" in block and "exports.json" in block:
            remainder = traps[:i] + "(the scaffold itself is the PARTICIPANT CONTRACT above)" + traps[j + 3:]
            return _list_from_statements(block), remainder
        pos = j + 3


# A DOOR SCAFFOLD'S CLOSING LIST IS GENERATED FROM ITS HOLES' STATEMENTS, as a contract file's is
# (_append_reconstruction_contract): the scaffold carries this one line where the names go.
_LEFT_NAMES = "#     <the names the holes' Leaves lines state>\n"


def _list_from_statements(block: str) -> str:
    """A fenced door scaffold with its closing list's rows generated from its holes' statements."""
    if _LEFT_NAMES not in block:
        return block
    names = stated_names(block[len("```python"):-3].lstrip("\n")) or []
    return block.replace(_LEFT_NAMES, "".join(f"#     {n}\n" for n in sorted(names)))


def _payload(title: str, sides: str, script_name: str, launch: str,
             traps: str, extra: str = "") -> str:
    scaffold, traps = _scaffold_first(traps)
    if scaffold:
        # the door scaffold IS the base contract the writer puts on disk (participant_contract_text)
        _FILE_FENCES[scaffold] = (script_name, "", "", scaffold[len("```python"):-3].lstrip("\n"))
        contract = scaffold
    else:
        _full = _script(script_name)
        contract = _file_fence("python", lean_view(_full), script_name, delivered=_full)
    return (f"# Coupling participant: {title}\n"
            f"{_thermo_notice(script_name)}\n"
            f"## Sides this backend can take\n\n{sides}\n\n"
            f"{_RECAP}\n"
            f"## PARTICIPANT CONTRACT — A FILE: "
            f"write_participant_contract(solver=<code>, path=<side dir>/participant_<x>.py, "
            f"variant=<the physics word>) writes it whole, its "
            f"comments kept, so nothing is re-typed, and prepare_coupling writes it for each "
            f"side it is served for. Then edit the marked block IN PLACE "
            f"and write the solve where the banner sits. It is the handshake, the "
            f"interface sign convention, the consistent flux recovery, the "
            f"exports schema and the export self-check. Measured: every recent coupled "
            f"run that wrote this file from scratch instead failed on the "
            f"handshake or the recovery.\n\n{contract}\n\n"
            # the OTHER role's contract comes right behind the first one, so the
            # first reply of a session (cut behind the contract blocks) carries
            # both roles -- measured 2026-09-11: a task that made Kratos the
            # Neumann side got only the Dirichlet block in that reply and the
            # parent hand-rolled the Neumann side and lost
            f"{_role_block(script_name)}"
            f"## Launching it\n\n{launch}\n"
            f"## {title}-specific traps\n\n{traps}\n{extra}"
            f"{_vector_block(script_name)}"
            f"{_thermoelastic_block(script_name)}"
            f"{_transient_block(script_name)}"
            f"{_threed_block(script_name)}")


_RIGHT_BLOCK = """\
SIDE      = "neumann"     # SETTING: this copy takes the OTHER side
PARTNER   = "left"        # SETTING: the name you gave the first participant
NX, NY    = 18, 12        # SETTING: its own mesh — deliberately NOT the partner's
T_INIT    = 310.0         # SETTING: iteration-1 fallback interface temperature
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux
"""

_LAUNCH_PY = '''\
1. Make TWO copies of the script, one per subdomain, and write each into that
   participant's own `work_dir` (an absolute path). Name them whatever you
   reference in `command` — `participant_left.py` and `participant_right.py`
   below. The driver copies no script for you.
2. {STEP2}
3. Run each copy BY HAND in its own directory first, with no `imports.json`
   present (delete a leftover one from an earlier attempt — the driver never
   removes it). Each must print its interface line and write `exports.json`.
   A coupling cannot repair a participant that never ran.
4. {INTERP}
5. Have a critic review the setup, then put the review on record — the flag
   alone is NOT enough, openPASO looks the review up rather than believing you:

```
submit_critic_review(solver="couple",
                     coupling_args={"participants": <the same list>,
                                    "tol": <the coupling_tol your sides' config.json declare>,
                                    "monolithic": "",
                                    "probe": true},
                     findings="<what the critic checked and concluded>")
```

   EVERY argument that `couple` hashes must appear here, INCLUDING the two
   with defaults. The digest covers participants, tol, monolithic AND probe
   (how the iteration runs -- window, theta, wall_clock, max_iter -- changes how
   fast the fixed point is reached, not which one). This example used to omit the last two, so an
   agent that copied it verbatim — changing nothing — got back "a critic
   review exists for this solver but NOT for this setup: the input changed
   after it was reviewed". Nothing had changed; the recipe was short. If you
   see that message and you did not edit anything, this is why: add the
   arguments you left at their defaults.

6. Then the coupling. For a task that prescribes a SEQUENCE OF MESH LEVELS, ONE
   couple_levels call runs every level (the same participants, plus
   levels=[{"level": 1, "left": {"nx": .., "ny": ..}, "right": {...}}, ...] and
   history_pattern="<the task's per-level history file name, with {k}>"); a
   single run is one couple call. The `coupling_args` above must match these
   arguments exactly, or the review does not bind and the result comes back
   NOT VERIFIED:

```
couple(participants=[
  {"name":"left","command":["<interpreter>","participant_left.py"],
   "work_dir":"left","imports_from":["right"],"timeout":900},
  {"name":"right","command":["<interpreter>","participant_right.py"],
   "work_dir":"right","imports_from":["left"],"timeout":900}],
  tol=<the coupling_tol your sides' config.json declare>, window=5, theta=0.5, critic_approved=True)
```
'''.replace("{RIGHT}", _RIGHT_BLOCK)

# Step 4 differs for the four backends whose participant is a Python WRAPPER
# around a separate binary (4C, FEBio, SPARTA, deal.II). For those, `command`
# must run PYTHON and the binary path goes into a CONSTANT INSIDE the script.
# "Get the interpreter or binary from discover(query='list')" is the wrong
# instruction there: what discover prints for those backends IS the binary, and
# a model that follows step 4 verbatim puts the solver binary in `command`,
# where it cannot run a Python wrapper.
#
# This was previously done with `_LAUNCH_PY.replace(<literal>, ...)` at four
# call sites. ALL FOUR WERE DEAD: the literals wrapped their lines at a
# different point than the text (and 4C's was left from an older wording
# entirely), so every wrapper backend served the generic step 4 and not one of
# them said `command` runs the wrapper. `str.replace` cannot fail, so nothing
# reported it. Step 4 is a NAMED FIELD now, so a stale note raises at import
# instead of going quiet, and `test_wrapper_backends_say_the_command_runs_the
# _wrapper` asserts on the SERVED text rather than on the call.
_INTERP_GENERIC = (
    "Get the interpreter from `discover(query='list')`: it prints one\n"
    "   line per backend with the exact interpreter path on THIS install.\n"
    "   Never copy an interpreter path out of an example.")

# The RULES step 2 states are the same whatever the physics; only the concrete
# block changes. Kept separate so a bespoke step 2 can reuse them.
_TWO_BLOCK_RULES = '''\

   No value of the problem is in either block: each side's problem data (its
   box, its material, its source, its outer data, the interface) come from its
   OWN config.json alone, and a datum it does not state stops that side before
   it solves, naming the key. The rules the two sides must satisfy: one copy
   has `SIDE="dirichlet"` and the other `SIDE="neumann"`; each `PARTNER` is the
   other's `name`; both config.json files declare the SAME interface; the two
   boxes meet on it and do not overlap; each subdomain's outer data hold at
   least one boundary of its own, or its problem is singular and the solve
   blows up. The two meshes need NOT match.'''


def _step2_block(block: str, what: str = "the shipped settings") -> str:
    return ("The script AS SHIPPED is the LEFT / Dirichlet side. In the second "
            f"copy,\n   replace the edit block with the complementary side's "
            f"settings. For {what} that is\n   exactly:\n\n```python\n{block}```\n"
            + _TWO_BLOCK_RULES)


# Step 2 embedded the CONDUCTION right-side block into every backend's payload.
# For the three backends whose shipped script does not solve that problem it
# named constants that do not exist in the script the agent had just been given
# (FEBio has no K/T_OUTER/T_INIT/F_SRC — it is elasticity; Kratos has no
# SIDE/IFACE_X/Y0,Y1/NX,NY/F_SRC/Q_INIT; SPARTA has none of nine of them). For
# SPARTA it also flatly contradicted the same payload's own headline, which says
# the Neumann role is IMPOSSIBLE, by handing over a `SIDE="neumann"` block.
# Verified by execution: applying the served block to the served FEBio script
# fails on the first key. So step 2 is per-backend now.
_STEP2_DEFAULT = _step2_block(_RIGHT_BLOCK)

# FEBio's script is the ELASTIC analogue, so its complementary block is in
# displacement/modulus, not temperature/conductivity. These constant names are
# the ones the shipped FEBio script actually defines; the pairing was run as a
# real FEBio-to-FEBio coupling and converged with non-matching meshes.
_RIGHT_BLOCK_FEBIO = """\
SIDE      = "neumann"     # SETTING: this copy takes the OTHER side
PARTNER   = "left"        # SETTING: the name you gave the first participant
Z0, Z1    = 0.0, 0.1      # SETTING: the slab's z-extent (any positive thickness)
NX, NY    = 14, 6         # SETTING: its own mesh — deliberately NOT the partner's
U_INIT    = 5.0e-5        # SETTING: iteration-1 fallback interface displacement
Q_INIT    = 0.0           # SETTING: iteration-1 fallback interface flux (traction)
"""

# Kratos ships a DIRICHLET-side script with no `SIDE` switch, so there is no
# "flip SIDE" edit to make: the Neumann side is a code change, described under
# the traps. SPARTA cannot take the Neumann side at all.
_STEP2_KRATOS = ('''\
The shipped script is the DIRICHLET side and has NO `SIDE` switch, so
   the second participant is NOT this script with one constant flipped. Two
   ways to build the pair, and the first is what was actually run:

   (a) PAIR IT WITH ANOTHER BACKEND. Take the Neumann side from a backend whose
       script has a `SIDE` switch — `write_participant_contract(solver="fenics",
       path=...)` writes the lightest — and edit only its block. Kratos was
       proven against FEniCSx this way, in both roles.
   (b) MAKE A KRATOS NEUMANN SIDE. Copy the script and change the interface
       condition as described under the traps below: do NOT `Fix(TEMPERATURE)`
       on the interface nodes; set `FACE_HEAT_FLUX` from the partner's
       `normal_fluxes` and create the interface `ThermalFace` conditions.
       Nothing else — mesh, material, export — changes.

   The second participant's own config.json states its subdomain (starting
   where the first ends: its x0 = the first side's x1, the same y-extent), its
   own k and its own outer data, and its edit block names the partner in
   `PARTNER`. Each subdomain's outer data must hold one boundary of its own or
   it is singular.''')

_STEP2_SPARTA = ('''\
THERE IS NO SECOND COPY OF THIS SCRIPT. SPARTA is a DIRICHLET-side
   participant only — no surface-collision model accepts a prescribed heat
   flux — so it cannot take the complementary role, and a `SIDE="neumann"`
   edit of this script does not exist.

   The partner is a NEUMANN-side participant in another backend: it imports
   SPARTA's exported `normal_fluxes` as its interface flux and exports the wall
   temperature SPARTA imports. `write_participant_contract(solver="fenics", path=...)`
   writes such a script; set its `SIDE="neumann"`, put its interface at the wall
   SPARTA's surface file describes, and make sure both sides agree on units —
   SPARTA works in SI with energy flux per unit area.

   Read the stochasticity note below BEFORE you size `NRUN`/`NAVE`: a
   Monte-Carlo estimate has a noise floor the residual cannot fall below, so a
   plain `tol` makes `couple` report FAILURE on a coupling whose physics agrees.
   Set `SEED_MODE = "vary"` and pass `noise_replicates=5`.''')


def _launch_py(interp: str = _INTERP_GENERIC, step2: str = "") -> str:
    """The launch section, with steps 2 and 4 written for this backend."""
    for field in ("{INTERP}", "{STEP2}"):             # guard the guard
        if field not in _LAUNCH_PY:
            raise AssertionError(f"_LAUNCH_PY lost its {field} field")
    return (_LAUNCH_PY.replace("{INTERP}", interp)
                      .replace("{STEP2}", step2 or _STEP2_DEFAULT))


def _interp_wrapper(binary: str, const: str, extra: str = "", place: str = "") -> str:
    """Step 4 for a wrapper participant: python in `command`, binary in a const (or at `place`, where the
    contract reads it)."""
    return (f"The `command` runs the WRAPPER, so the interpreter is a plain\n"
            f"   Python with numpy — NOT the {binary} binary. The {binary} BINARY\n"
            f"   path goes into {place or f'`{const}` INSIDE the script'}; that is what\n"
      f"   `discover(query='list')` prints for this backend. If the wrapper\n"
      f"   invokes that binary with `capture_output=True`, write the child\n"
      f"   stdout and stderr back to `sys.stdout` and `sys.stderr` on EVERY\n"
      f"   run, including success. openPASO can preserve only bytes the wrapper\n"
      f"   emits; printing a hand-written success summary is not native solver\n"
      f"   evidence.{extra}")


def coupling_core() -> str:
    return (
        "# Cross-code coupling with openPASO — `couple`\n\n"
        "## 0. WHICH TOOL, IN ONE PARAGRAPH\n\n"
        "`couple(participants, ...)` is THE tool. It is physics-agnostic: you write "
        "one self-contained solver script per subdomain, and openPASO runs the "
        "fixed-point iteration, the relaxation, the convergence-or-fail and the "
        "checks one level allows; couple_levels judges the interface conditions "
        "over the levels. `couple_precice(...)` is the alternative when each side "
        "is a real preCICE participant and you want preCICE's mapping and implicit "
        "schemes. `coupled_solve(...)` is RETIRED — it runs nothing and says so; do not "
        "start there.\n\n"
        + _SELF_CHECK_FIRST + "\n" + _CONTRACT + "\n" + _DRIVER_BEHAVIOUR + "\n" + _SIGNS + "\n"
        + _PROBES + "\n" + _DEALII_BUILD + "\n" + _HISTORY_NAN + "\n" + _RESIDUAL_IS_A_RECORD + "\n" + _NGSOLVE_DOFS + "\n"
        + _SIDES + "\n" + _FAILURES + "\n" + _index(_BACKEND_ORDER)
    )


# ══════════════════════════════════════════════════════════════════════════
# PER-BACKEND — served by knowledge(topic='coupling', solver=...)
# ══════════════════════════════════════════════════════════════════════════

def _fenics() -> str:
    return _payload(
        "FEniCSx (dolfinx)",
        "**Either side.** Both were run as real cross-code couplings against a "
        "second code on this install: FEniCSx as the Dirichlet side against 4C "
        "on Neumann, and FEniCSx as the Neumann side against 4C on Dirichlet. "
        "Both converged with non-matching interface meshes.",
        "fenics", _launch_py(),
        '''\
* `LinearProblem` in dolfinx 0.9+ REQUIRES `petsc_options_prefix`. Omit it and
  the constructor raises before anything is solved.
* An interface Dirichlet BC from partner data is a `fem.Function` whose array
  you fill at the interface DOFs, then `fem.dirichletbc(function, dofs)` — the
  two-argument form. The scalar form `fem.dirichletbc(value, dofs, V)` cannot
  carry a per-node profile.
* For the Neumann side you need `meshtags` + a subdomain `ds` measure. A bare
  `ufl.ds` applies the flux to the WHOLE boundary, including the outer
  Dirichlet edge, which is silently wrong rather than an error.
* `dmesh.meshtags` wants the facet indices SORTED. Unsorted indices are
  accepted and then tag the wrong facets.
* `V.tabulate_dof_coordinates()` gives the DOF coordinates that
  `x.array` is indexed by — use those, not the mesh geometry nodes, or the
  interface values land on the wrong entries for anything above P1.
* The exported flux is the CONSISTENT (reaction) flux, not a projected
  gradient: assemble the residual against the VOLUME load alone,
  `r = A u_h - b_vol` with no boundary condition applied and the constrained
  rows NOT zeroed, and export its density on your interface facets,
  `M q = -r` with M the facet mass matrix (openpaso_density.trace_density; the
  two end rows, which the outer boundary also holds, dropped and their values
  extrapolated). This is ONE expression for both sides — on the Dirichlet
  side there is no interface term so `b == b_vol`, and on the Neumann side the
  same rows carry exactly the interface functional the partner applied.
  MEASURED on dolfinx 0.10 against an ANALYTIC interface flux on the Dirichlet
  side, on 8/16/32/64 meshes — a manufactured `T = 300 + sin(3x) cos(pi y/Ly)`
  (K = 1, X1 = Ly = 1) whose exact flux `-3 K cos(3 X1) cos(pi y/Ly)` is NOT the
  number the participant is handed: second order at every interface node, the
  two ends included (14%, 3.6%, 0.92%, 0.23% max relative; order 1.95, 1.99,
  2.00). The density is what you EXPORT and never what you REPORT: the
  interface file reports your own element flux at the interface points (x, y,
  u, q per point, from an element of your own containing it). The L2 projection of `-K*S*grad(T)[0]` is first order on the same meshes (1.04 away from the ends, 1.00 in rms; its
  max error 0.37, 0.18, 0.087, 0.043 against |q| up to 2.97) — order ~1 is
  simply what a P1 gradient evaluated ON a boundary is worth. The recovery,
  not the physics and not the partner, sets the observed order on a coupled
  task.
* DO NOT VERIFY THE RECOVERY BY HANDING THE NEUMANN SIDE A FLUX AND ASKING FOR
  IT BACK. On that side `A u = b_vol + M_Gamma g`, so the free interface rows
  give `r = A u - b_vol = M_Gamma g` IDENTICALLY and the density solved from
  them is `-g` itself up to its extrapolated ends: "second order" (measured:
  3.6%, 0.94%, 0.24%, 0.060% max relative at h = 1/8 to 1/64) for any correct
  assembly of any equation with any material — a bare NumPy mass matrix
  reproduces the same numbers, to 4e-14, with no PDE in it. That round trip is
  a useful check of your SIGN CONVENTION, your facet tags and your dof
  mapping, and it is worth running for those. It is not evidence of an order.
  Measure the order on the Dirichlet side against a manufactured solution, as
  above.
* And do not finite-difference towards an "adjacent" node either: on an
  unstructured triangle mesh the nearest interior node is not normal to the
  interface.
* Run FEniCSx participants serially (one MPI rank). Under `mpirun` each rank
  would write its own `exports.json` over the others.''')


try:
    from backends.fourc.deck_grammar import FOURC_DECK_GRAMMAR as _FDG
except Exception:                                   # pragma: no cover
    _FDG = ""
# Re-indent the shared grammar as a bullet inside the 4C payload's list, so the
# single copy in backends/fourc/deck_grammar.py serves BOTH this coupling path
# and the single-code path.
_FOURC_GRAMMAR_BULLET = "\n  ".join(_FDG.splitlines())
# What a reply carries in the bullet's place (files_not_code): the grammar's prose is its own section of every
# 4C coupling reply and of the writer's reply, and its two skeletons are files beside the contract.
_FOURC_GRAMMAR_POINTER = (
    "The 4C deck grammar is its own section of this reply, THE 4C DECK GRAMMAR: the measured\n"
    "  ways a deck dies, and where its two deck skeletons are -- files that write_participant_contract\n"
    "  writes beside the contract (fourc_deck_skeleton_scalar_transport.txt,\n"
    "  fourc_deck_skeleton_tsi_slab.txt).")


def _fourc() -> str:
    return _payload(
        "4C Multiphysics",
        "**Either side.** Both were run as real cross-code couplings against "
        "FEniCSx on this install and both converged with non-matching interface "
        "meshes.",
        "fourc",
        _launch_py(_interp_wrapper(
            "4C", "FOURC_BIN",
            extra="\n   That Python needs numpy + meshio (openPASO's own has both). Put\n"
                  "   4C's dependency lib directory in config.json \"fourc_ld\" (env FOURC_LD)\n"
                  "   if the binary does not find its libraries by itself.",
            place="config.json \"fourc_bin\" (env FOURC_BIN where config.json\n"
                  "   states none), where openPASO puts it when it writes config.json\n"
                  "   and the script reads it")),
        '''\
* ''' + _FOURC_GRAMMAR_BULLET + '''

* `PROBLEMTYPE: "Scalar_Transport"` with `TIMEINTEGR: "Stationary"` is the
  conduction problem. Element line is `TRANSP QUAD4 ... MAT 1 TYPE Std` (P1
  triangles: `TRANSP TRI3 <n1> <n2> <n3> MAT <m> TYPE Std`) in a
  `TRANSPORT ELEMENTS` section — `SOLID QUAD4`/`SOLID TRI3` are structural
  elements and will be rejected against `MAT_scatra`.
* A SPATIALLY VARYING boundary datum has an EXACT route: one
  `DESIGN POINT DIRICH` condition PER INTERFACE NODE (each with its own DNODE
  topology entry and the sampled value in VAL). Imported interface samples go
  in node-by-node, no fit, no fit error — this is the route to use for
  coupling imports, verified by execution. The `VAL: [1.0]` x `FUNCT: [1]`
  route (FUNCT1 a `SYMBOLIC_FUNCTION_OF_SPACE_TIME`; 4C multiplies the two)
  exists for data you hold as an EXPRESSION; fitting a polynomial to samples
  just to feed it is a silently wrong boundary condition when the fit is bad,
  so reserve it for closed-form data.
* The same `VAL x FUNCT` rule holds for `DESIGN LINE NEUMANN CONDITIONS`, and
  4C's Neumann `VAL` is exactly the flux quantity the partner exported. Hand it
  over unchanged.
* VTU output lands in `out-vtk-files/scatra-<step>-<rank>.vtu`. THE TRAILING
  NUMBER IS THE MPI RANK, NOT THE STEP. Sorting on the last number returns
  `scatra-00000-0.vtu`, which is the INITIAL CONDITION — an all-zero field that
  looks like a converged solve of a trivial problem. Parse the FIRST number.
* The scalar field is named `phi_1`, never `temperature`.
* THE TWO-SIDED PARTICIPANT SCAFFOLD (config-driven; "side": "dirichlet" |
  "neumann" in ./config.json is the role the task gives 4C's subdomain; both
  roles executed on this binary against a manufactured solution). The handshake, the
  interface role (interface_conditions: the partner's data as 4C conditions on this
  side's own interface nodes), the consistent flux recovery (phi_1's residual on 4C's
  own cells, its density on the interface cells) and the exports schema are served in the
  scaffold; THE 4C DECK AND THE SOLVE ARE ELIDED -- write them from
  `prepare_simulation(solver='fourc', physics='<your physics>')` and drop them
  into the marked region. Measured facts it still encodes: the residual is
  re-assembled on 4C's OWN cells (a re-assembly on a different element is first
  order -- 4C's own consistent flux cut the coarse interface imbalance 20x,
  0.54 -> 0.026, and lifted the jump order from ~0.8 to ~2; delivery proven
  zero-vs-real, field moved 1.38e-1 vs 0, recovered flux -0.75 against applied
  +0.75), and two traps live in the elided deck --
  the GLOBAL DNODE-id rule across condition families, and that this build writes
  scatra VTU with no VTK section.

```python
"""4C as EITHER side of a partitioned coupling (Scalar_Transport).

THE ROLE COMES FROM ./config.json: "side": "neumann" | "dirichlet" -- the role
the task gives the subdomain 4C owns (the Dirichlet side receives the field
VALUES and imposes them; the Neumann side receives the outward FLUX and applies
it as its load). One file, both roles; nothing else changes between them but
what the deck imposes at the interface and what is exported as values.

Reads ./config.json {"level":k,"nx":..,"ny":..,"degree":1|2,"x0":..,"x1":..,"y0":..,"y1":..,
"k":diffusivity,"reaction":<the c of + c u, only where the equation has one>,"iface":"left|right|bottom|top",
"source_expr":"<f(x,y) or 0.0>",
"outer":<the outer data: a number or an expression for every outer edge, or per edge
{"left": .., "bottom": null, ..} with null for a natural edge>,
"fourc_bin":..,"fourc_ld":..}; or "regions" (a union of boxes, k, the source and c per region) for the box.
The problem's data come from config.json alone (this file holds no value of the problem), and a datum it does
not state stops the script before it solves, naming the key. The field is checked against "outer" on the edges
your deck holds, which the equation check cannot see (its test function makes every boundary term vanish;
measured: a side that left two held edges natural converged cleanly to the wrong problem).
Contract: reads ./imports.json (the partner's interface samples at its points),
maps them onto THIS side's interface nodes -- as the Neumann load (side
"neumann", opposite normals) or as the imposed Dirichlet trace (side
"dirichlet") -- runs YOUR 4C deck, and exports its own consistent outward flux
plus, on the Neumann side only, its interface TRACE as values (the Dirichlet
side imposed the trace, it does not own one: values = []).

THE INTERFACE IS DECLARED ONCE, IN config.json ("iface", "interface" or "interface_legs", one whole edge of the
box). NO DECLARATION IS THE n = 1 CASE: one code through this same contract, "side" not needed, no imports.json,
no exports.json and no interface file; field_level<k>.csv and cells_level<k>.json at every level.

SERVED: the handshake (config, imports, sign convention), the interface role (interface_conditions), the flux
recovery, the exports schema.
THE 4C DECK AND THE SOLVE ARE YOURS -- see the banner.
"""
import json
import os
import sys
import numpy as np
from pathlib import Path

# THE LOGS HERE WHEN THIS RUN STARTS (served): 4C's console is echoed below, and read by the finish diagnosis, only from
# a log (*.log, *.txt) this run wrote (one not here at this line, or written since), never from an earlier attempt's
# (measured: a console a hand-written script had left earlier was echoed into a finished level's run log and
# read as 4C's own stop)
_LOGS_AT_START = {_p.name: (_s.st_mtime_ns, _s.st_size) for _p in [*Path(".").glob("*.log"), *Path(".").glob("*.txt")]
                  for _s in (_p.stat(),)}
def _this_runs(name):
    """True for a file this run wrote: not here when the script started, or written since."""
    try:
        _st = os.stat(name)
    except OSError:
        return False
    return _LOGS_AT_START.get(name) != (_st.st_mtime_ns, _st.st_size)
CFG = json.loads(Path("config.json").read_text())
# A multi-level coupling call hands this level's keys in the environment
# (OPENPASO_CONFIG_JSON, a JSON object) instead of writing this file.
CFG.update(json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}"))
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(CFG):
    sys.exit(retired_stop(CFG))
NX, NY = CFG["nx"], CFG["ny"]
# THE PROBLEM'S DATA COME FROM config.json ALONE (served): openpaso_interface.problem_data is the one reader, each
# datum under the problem file's key, in its form; a datum this contract needs that config.json does not state stops it
# here, naming the key. It sets X0, X1, Y0, Y1 (the box) and KV (the diffusivity: one number, the served flux recovery
# takes it); SRC_EXPR is source_expr with '^' (below). THE EQUATION IS -div(k grad u) + c u = f: CV is c, config.json
# "reaction" (0 where it states none, the term absent, as openPASO's checks read it; one that is not a number stops
# here), and the served flux recovery re-assembles c M u with the stiffness. In the deck c is the scalar transport
# material's reaction coefficient, MAT_scatra REACOEFF (the binary's own grammar, `4C -p`: "reaction coefficient",
# default 0), beside DIFFUSIVITY: a MAT_scatra with DIFFUSIVITY KV and REACOEFF CV. A domain stated by "regions" (a
# union of boxes, k, the source and c per region) is read too: X0 .. Y1 are then the box around the union, and KV, CV
# and F_SRC give each region's own value at a point (Regional; openpaso_interface.coefficient_at reads the same: the
# first declared box that holds the point). Your deck then takes them per region -- a material and a source for each
# region's elements -- and the recovery reads each cell's from the region its centroid lies in.
# A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
# EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their shape;
# on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that code's
# functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region by the
# point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(CFG, k_needed=True, need=("box", "k", "source_expr", "outer"), regions=True)
except ValueError as _e:
    sys.exit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
KV, CV, F_SRC = _D["k"], _D["reaction"], _D["source"]
print(_D["said"])
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This side couples on one whole edge of its box (box_edge). NO DECLARATION
#    IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json and writes no
#    exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE in its place;
#    it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check runs as on a
#    coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(CFG)
except ValueError as _e:
    sys.exit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
if COUPLED:                                        # IF: the box edge the interface lies on
    try:
        _ax, _val = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), CFG.get("print_digits"))
    except ValueError as _e:
        sys.exit(f"{_e}. Nothing was solved")
    IF = {(0, X0): "left", (0, X1): "right", (1, Y0): "bottom", (1, Y1): "top"}[(_ax, _val)]
else:
    IF = None                                      # the n = 1 case: no interface edge
SIDE = CFG.get("side")   # "neumann" | "dirichlet": the role the task gives this subdomain (a coupled side's)
# THE ELEMENT IS DECLARED IN config.json ("element", or "degree"), read as openPASO's checks read it, with no default
from openpaso_interface import declared_degree
DEGREE, _why = declared_degree(CFG)  # 1: QUAD4; 2: QUAD9 (4C's order: 4 corners counter-clockwise, 4 edge midpoints, centre)
if DEGREE is None:
    sys.exit(f"ELEMENT: {_why}. Nothing was solved")
if DEGREE not in (1, 2):
    sys.exit(f"degree {DEGREE}: served are 1 (QUAD4) and 2 (QUAD9)")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(CFG)
if COUPLED and SIDE not in ("neumann", "dirichlet"):     # a default here chose the role for the task
    sys.exit('config.json needs "side": "dirichlet" or "neumann" -- the role your task gives this subdomain')

# SRC_EXPR IS THE SOURCE f(x,y) AS A 4C EXPRESSION STRING (not a Python function), made here from config.json's
# source_expr, which states it as the problem does: 4C reads '^' for powers (never '**'), lowercase 'pi' ('PI'
# aborts: "Missing variables PI"), coordinates 'x','y', time 't'; "0.0" means no source. Wire it into YOUR deck
# as FUNCT1 + a DESIGN SURF NEUMANN VAL*FUNCT block; a Python src() that never
# reaches the deck is the classic 4C trap and does nothing.
SRC_EXPR = str(CFG.get("source_expr")).replace("**", "^")
HAS_SRC = SRC_EXPR.strip() not in ("", "0", "0.", "0.0")

# ---- the partner's interface samples, mapped onto THIS side (handshake) ----
imp = {}
if COUPLED and Path("imports.json").is_file():          # the n = 1 case reads no imports
    imp = json.loads(Path("imports.json").read_text())
_ALONG = 1 if IF in ("left", "right") else 0     # the coordinate that runs along the interface
_ON = {"left": X0, "right": X1, "bottom": Y0, "top": Y1}.get(IF)   # the one the interface fixes
def _partner(key, x, y):
    """The partner's data (key "normal_fluxes": Neumann, "values": Dirichlet) at THIS side's interface
    point (x, y): carried onto this side's degree-DEGREE interface nodes by apply_trace (values evaluated,
    fluxes L2-projected), read at (x, y). 0.0 while imports are empty (iteration 1)."""
    from openpaso_interface import coord_tol as _ctol
    if _ON is not None and abs((float(x), float(y))[1 - _ALONG] - _ON) > _ctol(CFG.get("print_digits"),
                                                                              max(X1 - X0, Y1 - Y0),
                                                                              [(X0, Y0), (X1, Y1)]):
        sys.exit(f"partner_flux/partner_value({float(x):g}, {float(y):g}): that point is not on this side's "
                 f"interface, the line {'xy'[1 - _ALONG]} = {_ON:g}; call it with the interface node's own (x, y)")
    t0 = (float(x), float(y))[_ALONG]
    if key not in _OWN:                    # the partner's data on THIS side's interface nodes, once (apply_trace)
        _OWN[key] = None
        for _n, d in imp.items():
            co = d.get("coordinates") or []; q = d.get(key) or []
            if co and q and len(q) == len(co):
                if "degree" not in d or "cells" not in d:
                    sys.exit(f"the partner {_n}'s exports.json states no \\"degree\\" and \\"cells\\": its data are read "
                             f"on its own declared interface cells only")
                from openpaso_interface import apply_trace
                _s = list(np.linspace(*((Y0, Y1) if _ALONG else (X0, X1)), DEGREE * (NY if _ALONG else NX) + 1))
                # this side's interface cells: its own lattice along the interface, VTK order [end, end, mid]
                _c = [[DEGREE * j, DEGREE * j + DEGREE] + list(range(DEGREE * j + 1, DEGREE * j + DEGREE))
                      for j in range((len(_s) - 1) // DEGREE)]
                _OWN[key] = (_s, apply_trace(_s, [c[_ALONG] for c in co], q, DEGREE, d["degree"], key == "values",
                                             _c, d["cells"]), _c)
                break
    if _OWN[key] is None:
        return 0.0
    from openpaso_interface import evaluate_trace
    return evaluate_trace(_OWN[key][0], _OWN[key][1], [t0], DEGREE, _OWN[key][2])[0]
_OWN = {}
def partner_flux(x, y):
    """NEUMANN side: the partner's outward flux at your interface point (x, y) --
    your inward load there. Build your Neumann loads from this in the solve."""
    return _partner("normal_fluxes", x, y)
def partner_value(x, y):
    """DIRICHLET side: the partner's field value at your interface point (x, y) --
    the trace you impose there. Build your interface Dirichlet data from this."""
    return _partner("values", x, y)
# SIGN CONVENTION: the inward load on THIS side is the partner's OUTWARD flux --
# the two interface normals are opposite. Apply the partner's number UNCHANGED
# as your 4C Neumann VAL; there is no extra minus sign anywhere.

# ── THE INTERFACE ROLE (served): the partner's data on THIS side's interface nodes, as 4C conditions ──
#    interface_conditions(sections, mesh) adds them to `sections`, the dict of 4C sections your hole builds for
#    build_deck, on `mesh`, the BoxMesh box_mesh makes of this side's box (X0..X1 x Y0..Y1, NX x NY cells of the
#    declared element). The Dirichlet side: one DESIGN POINT DIRICH entry per interface node, VAL partner_value at
#    that node. The Neumann side: one DESIGN POINT NEUMANN entry per interface node, VAL its consistent nodal load
#    int partner_flux phi_i ds over this side's own interface cells (the Gauss rule of DEGREE + 1 points of each
#    cell; the density itself is not the load). An end of the interface on an outer edge config.json "outer" holds
#    keeps that edge's value and takes no entry. Each entry names the per-node point set IF_LINE#k of the interface
#    side (k = 1, 2, ... along it; added to the mesh where box_mesh made none), and build_deck(sections, mesh=mesh)
#    writes their topology. The n = 1 case has no interface: nothing is added. Every served contract serves its
#    interface role this way (the FEniCSx forms' interface terms, the Kratos interface flux conditions, the DUNE
#    interface trace); the problem itself stays in your sections. Returns sections.
from openpaso_fourc_deck import box_mesh, build_deck   # the deck module: THE DECK ROUTE in the banner below
IF_LINE = {"left": "xmin", "right": "xmax", "bottom": "ymin", "top": "ymax"}.get(IF)   # the interface's side of the box
def interface_conditions(sections, mesh):
    if not COUPLED:                        # the n = 1 case: no interface
        return sections
    from openpaso_fourc_deck import BoxMesh, interface_entries
    from openpaso_interface import box_pieces, coord_tol, outer_data
    if not isinstance(sections, dict):
        sys.exit(f"interface_conditions(sections, mesh): sections is the dict of 4C sections your hole builds for "
                 f"build_deck (section name -> a mapping of keys or a list of mappings), got {type(sections).__name__}")
    if not isinstance(mesh, BoxMesh):
        sys.exit(f"interface_conditions(sections, mesh): mesh is the BoxMesh box_mesh(...) returns for this side's box, "
                 f"got {type(mesh).__name__}")
    _t = coord_tol(CFG.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
    _b = [float(v) for b in mesh.bounds for v in b]
    if mesh.dim != 2 or list(mesh.counts) != [NX, NY] or mesh.degree != DEGREE or max(
            abs(a - b) for a, b in zip(_b, (X0, X1, Y0, Y1))) > _t:
        sys.exit(f"INTERFACE ROLE: the mesh is a {mesh.dim}-D box {mesh.bounds} of {list(mesh.counts)} cells of degree "
                 f"{mesh.degree}, and this side's is [[{X0:g}, {X1:g}], [{Y0:g}, {Y1:g}]] of [{NX}, {NY}] cells of "
                 f"degree {DEGREE} (config.json): make it with box_mesh(x=(X0, X1), y=(Y0, Y1), counts=(NX, NY), "
                 f"element=<your element line, its cell of degree {DEGREE}>)")
    _pcs, _ong = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, CFG.get("print_digits"))
    try:
        _out = outer_data(CFG["outer"], _pcs, key="outer", interface=_ong)
    except ValueError as _e:
        sys.exit(f"{_e}. Nothing was solved")
    _ends = ("bottom", "top") if IF in ("left", "right") else ("left", "right")   # its two ends, in order along it
    _keep = [_k for _k, _e in ((0, _ends[0]), (-1, _ends[1])) if _out is not None and _out.get(_e) is not None]
    for _sec, _en in interface_entries(mesh, IF_LINE, SIDE, partner_value if SIDE == "dirichlet" else partner_flux,
                                       _keep).items():
        if sections.get(_sec) is not None and not isinstance(sections[_sec], list):
            sys.exit(f"interface_conditions: sections['{_sec}'] is {type(sections[_sec]).__name__}; a condition "
                     f"section is a list of entries, and the interface entries are added to it")
        sections[_sec] = list(sections.get(_sec) or []) + _en
    return sections


# ── DID 4C FINISH? (served: when the run leaves no output, name the cause) ─
# An empty out-vtk-files/ means 4C aborted on your deck: this reads the console
# log you captured and lints the deck. It runs below the hole, and AT EXIT when
# the script started 4C on a deck and stops without an exports.json (measured:
# workers that raised "4C FAILED -- see run.log" in their own solve never
# reached the check below); a Python error before 4C started is named as one.
# Every part is guarded: a copy that lost an import still reports 4C's own words.
import atexit, glob, sys
def why_4c_did_not_finish():
    _why = []
    try:                                   # 1. 4C's own message in a console this run wrote, builtins only
        _mine = globals().get("_this_runs") or (lambda _f: True)   # guarded: a copy without the snapshot reads every log
        for _lg in [_f for _f in sorted(glob.glob("*.log")) + sorted(glob.glob("*.txt")) if _mine(_f)]:
            try:
                with open(_lg, errors="ignore") as _fh:
                    _lines = _fh.read().splitlines()
            except OSError:
                continue
            for _i, _ln in enumerate(_lines):
                if "PROC 0 ERROR" in _ln:
                    _said = []
                    for l in _lines[_i + 1:_i + 14]:   # the message, then the offending input block
                        if l.startswith("---") or l.lstrip().startswith(("0#", "1#")) or "MPI_ABORT" in l:
                            break
                        if l.strip():
                            _said.append(l.strip())
                    _why.append(f"4C said ({_lg}): " + " | ".join(_said))
                    break
    except Exception as _e:                # noqa: BLE001
        _why.append(f"(log scan failed: {_e!r})")
    try:                                   # 2. the deck, linted against 4C's own grammar
        import os as _os, re as _re, subprocess as _sp
        _deck = globals().get("DECK") or next(iter(sorted(glob.glob("*.4C.yaml")) or sorted(glob.glob("*.yaml"))), None)
        if _deck and _os.path.isfile(_deck):
            with open(_deck, errors="ignore") as _fh:
                _txt = _fh.read()
            _secs = _re.findall(r"^([A-Z][A-Z0-9 _/.:-]*?):\\s*$", _txt, _re.M)
            _dup = sorted({s for s in _secs if _secs.count(s) > 1})
            if _dup:
                _why.append("section(s) written more than once, 4C reads each once: " + ", ".join(_dup))
            _bin = CFG.get("fourc_bin") or _os.environ.get("FOURC_BIN")
            _valid = set()
            if _bin and _os.path.isfile(str(_bin)):
                _env = dict(_os.environ)
                _ld = CFG.get("fourc_ld") or _os.environ.get("FOURC_LD")
                if _ld:
                    _env["LD_LIBRARY_PATH"] = f"{_ld}:{_env.get('LD_LIBRARY_PATH', '')}"
                _dump = _sp.run([str(_bin), "-p"], capture_output=True, text=True, timeout=120, env=_env).stdout
                _valid = set(_re.findall(r"^    - name: (.+?)\\s*$", _dump, _re.M)) | set(
                    _re.findall(r"^  - ([A-Z][A-Z0-9 _/.:-]*?)\\s*$", _dump.split("legacy_string_sections:", 1)[-1], _re.M))
                _valid |= {"TITLE"}
            if len(_valid) > 100:
                _bad = [s for s in dict.fromkeys(_secs) if s not in _valid and not _re.fullmatch(r"FUNCT\\d+", s)]
                if _bad:
                    import difflib as _dl
                    _why.append("section name(s) the binary's own grammar (`4C -p`) does not know: " + "; ".join(
                        f"'{s}' (closest known: {', '.join(repr(c) for c in _dl.get_close_matches(s, sorted(_valid), n=5, cutoff=0.5))})"
                        for s in _bad))
            if _re.search(r'PROBLEMTYPE:\\s*"?Thermo"?\\s*$', _txt, _re.M):
                _why.append("PROBLEMTYPE Thermo: this contract's recovery reads Scalar_Transport output "
                            "(phi_1 and flux_boundary_phi_1 in out-vtk-files/), which a Thermo problem never "
                            "writes, and Thermo does not know SOLVERTYPE/CALCFLUX_BOUNDARY -- use PROBLEMTYPE "
                            "Scalar_Transport with a SCALAR TRANSPORT DYNAMIC section, MAT_scatra and TRANSP elements")
            if "Scalar_Transport" in _txt and "THERMAL DYNAMIC:" in _txt and "SCALAR TRANSPORT DYNAMIC:" not in _txt:
                _why.append("PROBLEMTYPE Scalar_Transport needs its dynamics under `SCALAR TRANSPORT DYNAMIC`, "
                            "not `THERMAL DYNAMIC` (that is the Thermo problem type)")
            _cfb = _re.search(r"""^\\s*CALCFLUX_BOUNDARY\\s*:\\s*["']?([A-Za-z]+)""", _txt, _re.M)   # its value: "No" asks nothing
            if _cfb and _cfb.group(1) != "No" and "FLUX CALC" not in _txt:
                _why.append("CALCFLUX_BOUNDARY is set but no `SCATRA FLUX CALC LINE CONDITIONS` (SURF in 3-D) entry "
                            "names the interface, and 4C refuses flux output without one")
            _blocks = _re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\\s*$)", _txt, flags=_re.M)
            _topo = set(_re.findall(r"\\b(DNODE|DLINE|DSURFACE|DVOL)\\s+(\\d+)", _txt))
            for _b in _blocks:
                _head = _b.split(":", 1)[0].strip()
                _kw = _re.search(r"\\b(POINT|LINE|SURF|VOL)\\b", _head) if _head.endswith("CONDITIONS") else None
                if not _kw:   # every condition family with a geometry word (SCATRA FLUX CALC LINE CONDITIONS too)
                    continue
                _entries = [e for e in _re.split(r"^\\s*-\\s", _b, flags=_re.M)[1:] if e.strip()]
                _noid = [e for e in _entries if not _re.search(r"\\bE:\\s*\\d+|NODE_SET_NAME", e)]
                if _noid:
                    _why.append(f"{len(_noid)} entr{'y' if len(_noid) == 1 else 'ies'} in {_head} without `E: <id>` (or NODE_SET_NAME)")
                _kind = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[_kw.group(1)]
                _ids = _re.findall(r"\\bE:\\s*(\\d+)", _b)
                _missing = sorted({i for i in _ids if (_kind, i) not in _topo}, key=int)
                if _missing:
                    _why.append(f"{_head} names E id(s) {', '.join(_missing)} that no *-NODE TOPOLOGY section defines")
    except Exception as _e:                # noqa: BLE001
        _why.append(f"(deck lint failed: {_e!r})")
    if not _why:
        _why.append("no VTU under out-vtk-files/ and no 4C error line in any log this run wrote -- run the binary line-buffered "
                    "(stdbuf -oL -eL) with its console captured to a log next to the deck, then read that log from the top")
    return "4C DID NOT FINISH -- " + "; ".join(_why)
_RAN = []   # a process started on a deck file (4C reads .yaml/.yml/.json/.dat): none means 4C never ran
def _started_on_a_deck(e, a, _s=__import__("re").search):
    """Python's audit events that start a process, read with the command they start: subprocess, os.system and
    os.posix_spawn carry it; os.spawn* and pty.spawn fork first, and their frame above the fork holds it. A fork alone
    starts nothing of 4C's (multiprocessing forks too)."""
    if e in ("subprocess.Popen", "os.system", "os.posix_spawn", "os.spawn"):
        _cmd = a[:3] if e == "os.spawn" else a[:2]
    elif e in ("os.fork", "os.forkpty"):
        _f, _cmd = sys._getframe(1), None
        while _f is not None and _cmd is None:
            if _f.f_code.co_name in ("_spawnvef", "spawn") and _f.f_globals.get("__name__") in ("os", "pty"):
                _cmd = [_f.f_locals.get(_k) for _k in ("file", "args", "argv")]
            _f = _f.f_back
    else:
        return
    if _cmd is not None and _s(r"\\.(ya?ml|json|dat)\\b", str(_cmd)):
        _RAN.append(e)
sys.addaudithook(_started_on_a_deck)
_DONE = []   # the script reached its end (the n = 1 case writes no exports.json): marked at its last line
def _is_4c_console(text):
    """A 4C console: the framed banner a 4C run prints once it has its arguments (a line '4C' framed in '*', with its
    version and git SHA1 lines, then 'Trilinos Version:'), or 4C's own error line, 'PROC <n> ERROR in <one of 4C's
    4C_* source files>, line <n>', which a run stopped on its arguments prints without the banner. A log that only
    mentions 4C is none."""
    return "Trilinos Version:" in text or ("git SHA1" in text and any(
        _ln.strip()[:1] == "*" and _ln.strip().strip("*").strip() == "4C" for _ln in text.splitlines())) or bool(
        __import__("re").search(r"PROC \\d+ ERROR in \\S*4C_\\w+\\.[ch]pp, line \\d+", text))
def _consoles_of_this_run():
    """[(log, finished)] for each 4C console this run wrote: finished where it says 'finished normally' and carries no
    4C stop line. The consoles are what 4C itself says about its finish (its initial VTU is written before it solves).
    The verdict is per console: a log holding two runs, one of them stopped, is not finished; a run whose console went
    to no log is not seen, so what is said names the consoles it read."""
    _out, _mine = [], globals().get("_this_runs") or (lambda _f: True)
    for _lg in sorted(glob.glob("*.log")):
        if _lg.startswith("participant_output") or not _mine(_lg):     # the coupling tool's own captures
            continue
        try:
            with open(_lg, errors="ignore") as _fh:
                _t = _fh.read()
        except OSError:
            continue
        if _is_4c_console(_t):
            _out.append((_lg, "finished normally" in _t and not any(
                _w in _t for _w in ("PROC 0 ERROR", "MPI_ABORT", "Process received signal"))))
    return _out
def _diagnose_at_exit():
    if Path("exports.json").is_file() or _DONE:
        return
    if _RAN:
        # 4C DID NOT FINISH is said only where a console this run wrote shows no finish
        _cons, _py = _consoles_of_this_run(), getattr(sys, "last_value", None) is not None
        if _cons and all(_f for _, _f in _cons):
            print(f"4C FINISHED (its console{'s' if len(_cons) > 1 else ''} {', '.join(_n for _n, _ in _cons)} "
                  f"say{'' if len(_cons) > 1 else 's'} 'finished normally'): this script stopped after it, "
                  + ("on the Python error above (the traceback names the line)" if _py else "on the message above"),
                  file=sys.stderr, flush=True)
        elif not _cons:
            print("4C WAS STARTED ON A DECK, AND NO LOG THIS RUN WROTE HOLDS ITS CONSOLE, so nothing here says whether "
                  "it finished: run the binary line-buffered with its console in a log (stdbuf -oL -eL <bin> <deck> "
                  "out > run.log 2>&1)" + ("; this script stopped on the Python error above (the traceback names the "
                                           "line)" if _py else ""), file=sys.stderr, flush=True)
        else:
            print(why_4c_did_not_finish(), file=sys.stderr, flush=True)
    elif getattr(sys, "last_value", None) is not None:
        print("STOPPED ON A PYTHON ERROR before this script started 4C: the traceback above names the line",
              file=sys.stderr, flush=True)
atexit.register(_diagnose_at_exit)

# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────
# HOLE 1 OF 1: THE 4C DECK AND THE SOLVE ITSELF ARE YOURS AND ARE NOT SERVED HERE.
#
# Build the mesh, the material, the elements and the 4C input deck for the problem you were
# given, and run the 4C binary on it: the problem type, the element, the material, the source
# and the outer boundary conditions are yours. openPASO serves the interface role
# (interface_conditions, above) and the recovery below.
# Writing the deck to a .yaml/.yml/.dat file names, in that same reply and before the binary runs,
# what the setup checks see: section and material names and parameters against the grammar, list
# lengths 4C takes from another parameter, condition ids without topology.
# THE DECK'S SECTIONS AND KEYS ARE IN THE FILE fourc_deck_skeleton_scalar_transport.txt BESIDE THIS
# SCRIPT: a Scalar_Transport deck whose sections this binary's input reader accepts, every number in it
# a placeholder. Read it before you write the deck. The grammar in full is `4C -p`; the measured traps
# are in write_participant_contract's reply for this file.
#
# THE DECK ROUTE: box_mesh and build_deck, imported above from the served deck module.
#   mesh = box_mesh(x=(X0, X1), y=(Y0, Y1), counts=(NX, NY), element={"section": "TRANSPORT ELEMENTS",
#                   "type": "TRANSP", "cell": <the cell>, "params": {<the element line's keywords>}})
# makes this side's box in the cell your element line names, in 4C's node order -- DEGREE 1 QUAD4,
# DEGREE 2 QUAD9 -- with its node sets named by the box: xmin, xmax, ymin, ymax (its four sides, each
# holding every node on it, a QUAD9's mid-edge nodes included), xmin_ymin, xmax_ymin, xmin_ymax,
# xmax_ymax (its corners) and domain (the whole box); IF_LINE is the interface's side, the other
# sides are the outer edges (the n = 1 case: all four). mesh.nodes is every node as (x, y), node id = index + 1.
# build_deck(sections, mesh=mesh) takes your sections as a dict,
# section name -> a mapping of keys or a list of mappings, never lines of deck text:
#   {"<SECTION>": {"<KEY>": <value>, ...},
#    "<CONDITION SECTION>": [{"E": "<set name>", "NUMDOF": 1, "ONOFF": [1], "VAL": [<value>], "FUNCT": [<id or 0>]}]}
# writes NODE COORDS, the element lines and the topology of every set a condition names (it numbers
# the design entities itself), checks the deck against this binary's grammar (build_deck runs the
# binary at config.json "fourc_bin"), refuses a section given twice, an unknown key, a value of the
# wrong type and a set the mesh does not have, and returns the deck's text for your deck file (the
# served tool write_fourc_deck takes the same sections and writes the file). Before build_deck,
# interface_conditions(sections, mesh) adds this side's interface conditions.
#
# For THIS coupling your deck must:
#   * be PROBLEMTYPE "Scalar_Transport" with its dynamics in a section named
#     exactly `SCALAR TRANSPORT DYNAMIC` (TIMEINTEGR "Stationary", SOLVERTYPE
#     "linear_full"), a MAT_scatra material
#     with DIFFUSIVITY = KV, and TRANSP QUAD4/TRI3 (DEGREE 2: QUAD9, which needs PROBLEM SIZE DIM: 2) in a TRANSPORT
#     ELEMENTS section (SOLID elements are rejected against MAT_scatra). NOT
#     `THERMAL DYNAMIC`: that is the Thermo problem type, it has no CALCFLUX
#     and writes no scatra VTU, and 4C aborts with "Could not match this
#     input" on the scatra keys (measured);
#   * keep at least one OUTER Dirichlet edge (u given) or the subdomain is singular;
#   * if HAS_SRC, wire SRC_EXPR as FUNCT1 SYMBOLIC_FUNCTION_OF_SPACE_TIME plus a
#     DESIGN SURF NEUMANN VAL*FUNCT block so it enters the assembled RHS -- '^'
#     for powers, never '**';
#   * at every DEGREE the recovery below re-assembles phi_1's residual on your own cells: no
#     CALCFLUX_BOUNDARY and no SCATRA FLUX CALC condition is needed (at DEGREE 2 they abort: 4C's
#     scatra boundary element takes no QUAD9).
#
# This build writes scatra VTU by default with NO
# `VTK` section; adding one is rejected as an invalid section. WRITE NO `IO:`
# SECTION AT ALL -- no VERBOSITY, no RUNTIME VTK OUTPUT, no PREFIX: measured,
# every `IO:` block aborted the read with
# "Could not match this input"; the VTU files appear under out-vtk-files/
# without it.
#
# Run 4C with the binary at config `fourc_bin` (env FOURC_BIN; discover(
# query='list') prints it on THIS install) and its dependency libraries on
# config `fourc_ld` (FOURC_LD / LD_LIBRARY_PATH), line-buffered with its console
# captured to a log next to the deck (stdbuf -oL -eL <bin> <deck> out > run.log
# 2>&1). WHEN THE BINARY EXITS NON-ZERO, DO NOT EXIT OR RAISE YOURSELF: fall
# through -- the served check right below reads that log and the deck and stops
# with the cause spelled out (measured: a wrapper that raised "Solver execution
# failed, check the log" first hid 4C's own "Could not match this input: IO:
# VERBOSITY ..." from the agent). openPASO does not run the solver for you and ships
# no host-specific binary path.
#
# Uses: the box X0..X1 by Y0..Y1, NX, NY, DEGREE, KV, CV, HAS_SRC and SRC_EXPR, IF_LINE, SIDE, config.json's outer
#   data, interface_conditions and THE DECK ROUTE above.
# Leaves:
#   `nodes`  a list of every node of this side's mesh as (x, y), in 4C's node order, node id the index plus one (the
#     nodes of THE DECK ROUTE's mesh): the recovery maps 4C's VTU points onto it one by one.
#   `DECK`  the path of the deck you ran, a string, optional: the finish check reads it with the binary at config.json
#     "fourc_bin" to name a deck defect, and without it reads the newest *.4C.yaml.
# The lines after it stop when a deck puts conditions on entity ids that no topology section defines, when a deck
# element has zero or negative area, when 4C wrote no VTU file, when two points of nodes lie within one step of the
# coordinate identity of the print digits config.json declares, when 4C's VTU has no point at a point of nodes, when
# config.json's outer does not state the data of the box's outer pieces in the problem file's form, when a node is held
# or free otherwise than the data say, or held at another value than the outer data there, when a value of the solved
# field is not finite, when the partner's data are asked at a point off this side's interface line, when the partner's
# export states no degree and cells, when on the Dirichlet role the solved field at an interface node between its ends
# differs from the partner's value by more than the print digits resolve, when an exported value or flux is not finite,
# when on the Neumann role the recovered interface load is zero in floating point at every interface node no outer value
# holds, while the import's own load there is not, when on the Dirichlet role the exported flux is the partner's array
# negated, bit for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────

# ── CONSISTENT OUTWARD FLUX + EXPORTS -- the served recovery route ─────────
# After YOUR deck has run, read 4C's OWN output. Never hand-parse the VTU XML,
# and never recompute the flux from phi_1 differences.
import glob
import meshio
# ── 4C's OWN CONSOLE, ECHOED (served): the coupling tool captures THIS script's stdout as the
#    level's run log, and a run log is credited to 4C only by 4C's own lines (its time-integration
#    output), never by the NDOF line alone (measured: run logs holding only the driver header and the
#    NDOF line carried no evidence that this code ran at all). Only a log this run wrote is 4C's console of this run.
_is4c = globals().get("_is_4c_console") or (lambda _t: "Trilinos Version:" in _t)   # 4C's banner (guarded: a copy)
for _lg in sorted(glob.glob("*.log")):
    if _lg.startswith("participant_output"):                         # the coupling tool's own captures, never re-echoed
        continue
    if not _this_runs(_lg):                                          # as it was when this run started: not this run's
        continue
    try:
        _ltxt = open(_lg, errors="ignore").read()
    except OSError:
        continue
    if "── 4C console" in _ltxt:                                     # an earlier echo, not a deck console
        continue
    if _is4c(_ltxt):
        print(f"── 4C console {_lg} ──")
        print(_ltxt if len(_ltxt) < 60000 else _ltxt[-60000:])
# ── YOUR DECK, CHECKED BEFORE ANYTHING IS READ (served): 4C drops a condition whose E id no
#    topology section defines and RUNS THE WRONG PROBLEM to 'finished normally' (measured on a
#    worker deck: every boundary condition and the source gone, rc 0). A run like that is refused here.
import re as _re
for _dk in sorted(glob.glob("*.4C.yaml")) or sorted(glob.glob("*.yaml")):
    _txt = open(_dk, errors="ignore").read()
    _topo = set(_re.findall(r"\\b(DNODE|DLINE|DSURFACE|DVOL)\\s+(\\d+)", _txt))
    _lost = []
    for _b in _re.split(r"^(?=[A-Z][A-Z0-9 _/.:-]*?:\\s*$)", _txt, flags=_re.M):
        _head = _b.split(":", 1)[0].strip()
        _kw = _re.search(r"\\b(POINT|LINE|SURF|VOL)\\b", _head) if _head.endswith("CONDITIONS") else None
        if _kw:   # every condition family with a geometry word (SCATRA FLUX CALC LINE CONDITIONS too)
            _kind = {"POINT": "DNODE", "LINE": "DLINE", "SURF": "DSURFACE", "VOL": "DVOL"}[_kw.group(1)]
            _lost += [f"{_head} E {x}" for x in _re.findall(r"\\bE:\\s*(\\d+)", _b) if (_kind, x) not in _topo]
    if _lost:
        raise SystemExit(f"DECK CHECK: {_dk} puts conditions on E ids that no *-NODE TOPOLOGY section defines "
                         f"({'; '.join(_lost[:6])}): 4C dropped them silently, so the run solved a different "
                         f"problem. Add the DNODE/DLINE/DSURF/DVOL-NODE TOPOLOGY entries for those ids.")
    # twisted or clockwise 2-D elements (zero/negative area from the deck's own coordinates) solve nothing; an area is
    # zero at the floating-point zero of its computed sum, REL_FLOOR of the sum of its terms' magnitudes (Higham 2002,
    # eq. 3.5)
    from openpaso_interface import REL_FLOOR as _RF
    _cxy = {int(n): (float(x), float(y)) for n, x, y in _re.findall(r'"NODE\\s+(\\d+)\\s+COORD\\s+(\\S+)\\s+(\\S+)\\s+\\S+"', _txt)}
    _twist = []
    for _e, _k, _ids in _re.findall(r'"\\s*(\\d+)\\s+\\w+\\s+(QUAD[49]|TRI3)\\s+((?:\\d+\\s+)+)', _txt):
        _nn = [int(i) for i in _ids.split()][:3 if _k == "TRI3" else 4]   # QUAD9: its 4 corners first
        if len(_nn) >= 3 and all(i in _cxy for i in _nn):
            _p = [_cxy[i] for i in _nn]
            _tm = [(_p[q][0] * _p[(q + 1) % len(_p)][1], _p[(q + 1) % len(_p)][0] * _p[q][1]) for q in range(len(_p))]
            if 0.5 * sum(a - b for a, b in _tm) <= _RF * 0.5 * sum(abs(a) + abs(b) for a, b in _tm):
                _twist.append((_e, _nn))
    if _twist:
        raise SystemExit(f"DECK CHECK: {_dk} has {len(_twist)} element(s) with zero or negative area (first: element {_twist[0][0]} "
                         f"nodes {' '.join(map(str, _twist[0][1]))}). Every element's nodes must run counter-clockwise: for node "
                         f"id = i + 1 + (NX + 1) * j the quad of cell (i, j) is (id, id + 1, id + NX + 2, id + NX + 1).")
# ── DID 4C FINISH? ── the check defined above the hole, run first here ─────
_vtus = sorted(glob.glob("out-vtk-files/*.vtu"))
if not _vtus:
    raise SystemExit(why_4c_did_not_finish())
# The VTU name is out-vtk-files/scatra-<step>-<rank>.vtu -- the TRAILING number
# is the MPI RANK, not the step. Sorting on it returns scatra-00000-0.vtu, the
# all-zero INITIAL CONDITION; take the last real step.
vtu = sorted(glob.glob("out-vtk-files/*.vtu"))[-1]
_m = meshio.read(vtu)
vpts = [(float(p[0]), float(p[1])) for p in _m.points]
phi = [float(x) for x in _m.point_data["phi_1"].ravel()]   # the scalar is 'phi_1'
# a 4C QUAD4 VTU repeats each node once per element; collapse by coordinate or
# n_points comes out four times too large and changes with the mesh. One dict, O(N),
# keyed on the coordinate in steps of THE COORDINATE IDENTITY of the digits config.json declares your deck's numbers
# are printed with (print_digits; openpaso_interface.coord_tol); a lookup also tries the steps around it, so a deck
# that printed NODE COORDS with the digits print_digits declares finds its points, and one printed with fewer stops
# at READ-BACK, which names print_digits (measured: keys rounded to 12 decimals raised KeyError).
from openpaso_interface import coord_rel as _crel, coord_tol as _ctol
_qt = _ctol(CFG.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
_PD = (f"print_digits {CFG.get('print_digits')}" if CFG.get("print_digits") else "no print_digits: full precision")
def _key(x, y):
    return (round(x / _qt), round(y / _qt))
# THE IDENTITY MUST SEPARATE THE MESH'S NODES: no two points of `nodes` within one lookup of each other, or a node
# reads its neighbour's value
_nk = {}
for _n, (_x, _y) in enumerate(nodes):
    _nk.setdefault(_key(_x, _y), []).append(_n)
if any(len(_v) > 1 or any((_k[0] + a, _k[1] + b) in _nk for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
       for _k, _v in _nk.items()):
    raise SystemExit(f"READ-BACK: two points of `nodes` lie within one step of the coordinate identity of the "
                     f"digits config.json declares ({_PD}, a step of {_qt:.3g}): those digits do not resolve this "
                     f"mesh. Declare the digits your deck prints its numbers with")
def _at(m, x, y):                          # the entry of m within one step of (x, y)
    i, j = _key(x, y)
    for _c in [(i + a, j + b) for a in (0, -1, 1) for b in (0, -1, 1)]:
        if _c in m:
            return m[_c]
    raise SystemExit(f"READ-BACK: {vtu} has no point at ({x:g}, {y:g}), a point of `nodes`: `nodes` and "
                     f"the deck's NODE COORDS are not the same mesh at the coordinate identity of the digits "
                     f"config.json declares ({_PD}): declare the digits your deck prints its numbers with")
val = {}
for (x, y), _u in zip(vpts, phi):
    val[_key(x, y)] = _u
u = [_at(val, x, y) for (x, y) in nodes]
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, after 4C ran and before anything is
#   exported or written, from your deck: a node a DIRICH condition reaches (DESIGN POINT or LINE DIRICH CONDITIONS
#   through its DNODE or DLINE topology, its ONOFF not 0) is held, at the value the solved field carries there, and
#   every other is free, at every node of `nodes`. Held values are imposed values: a node held on an outer edge carries
#   that edge's data at its own point, to the identity of the digits config.json declares your deck's numbers are
#   printed with (print_digits). Measured: one deck held its interface line at the constant outer value, another left
#   part of a held outer edge free; both finished normally and coupled on unnoticed. On the Dirichlet side each interior
#   interface node carries partner_value besides (INTERFACE TRACE, below).
_dk = globals().get("DECK") or max(glob.glob("*.4C.yaml") or glob.glob("*.yaml") or [""],
                                   key=lambda _q: os.path.getmtime(_q) if _q else 0)
_dt = open(_dk, errors="ignore").read() if _dk and os.path.isfile(str(_dk)) else ""
from openpaso_interface import fourc_held_nodes    # the deck's own text, as 4C reads it
_dxyz, _dheld = fourc_held_nodes(_dt, ("", "TRANSPORT"))
_hxy = [_dxyz[_n][:2] for _n, _f in _dheld.items() if any(_f) and _n in _dxyz]
from openpaso_interface import box_pieces, held_boundary_reason, outer_data
_pcs, _ong = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, CFG.get("print_digits"))
try:
    _OUT = outer_data(CFG["outer"], _pcs, key="outer", interface=_ong)
except ValueError as _e:
    sys.exit(f"{_e}. Nothing was exported")
_hk = {_key(*p) for p in _hxy}                 # the deck's held nodes, by coordinate at the deck's own digits
_hn = [any((_i + a, _j + b) in _hk for a in (0, -1, 1) for b in (0, -1, 1))
       for _i, _j in (_key(x, y) for (x, y) in nodes)]
_why = held_boundary_reason(nodes, _hn, _OUT, ((X0, X1), (Y0, Y1)), _qt, _GAMMA, SIDE == "dirichlet", values=u,
                            cfg=CFG, rel=_crel(CFG.get("print_digits")))
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held node is one a DIRICH condition of your deck reaches, at the "
                     f"value the solved field carries there: the deck must hold exactly the nodes of the edges "
                     f"config.json's outer data hold, each with VAL its data there, printed with the digits "
                     f"config.json declares ({_PD})"
                     + (", and the interface's nodes (interface_conditions adds them)" if COUPLED and
                        SIDE == "dirichlet" else ", and no node of the interface between its ends (a held node "
                        "takes no load)" if COUPLED else "") + ". Nothing was exported.")
from openpaso_interface import refuse_non_finite
refuse_non_finite(u)   # served: a solved field that is not finite stops every side here, with one code too
_E = {"left": (0, X0), "right": (0, X1), "bottom": (1, Y0), "top": (1, Y1)}
_tl = _qt                                  # the read-back's step: the deck's own digits
def _on(p, e):                             # p on box edge e; _mid: strictly between its two ends
    return abs(p[_E[e][0]] - _E[e][1]) <= _tl
def _mid(p, e):
    _r = (Y0, Y1) if _E[e][0] == 0 else (X0, X1)
    return _on(p, e) and _r[0] + _tl < p[1 - _E[e][0]] < _r[1] - _tl
_iv = [(k, p) for k, p in enumerate(nodes) if _mid(p, IF)] if COUPLED else []
if SIDE == "dirichlet" and _iv and any(isinstance(_d, dict) and _d.get("coordinates") and _d.get("values") and
                                       len(_d["values"]) == len(_d["coordinates"]) for _d in imp.values()):
    _tr = [(k, p, partner_value(p[0], p[1])) for k, p in _iv]
    _sc = max([abs(_t) for _, _, _t in _tr] + [abs(u[k]) for k, _ in _iv])
    _off = [(k, p, _t) for k, p, _t in _tr if abs(u[k] - _t) > _crel(CFG.get("print_digits")) * _sc]
    if _off:
        _k, _p, _t = _off[0]
        raise SystemExit(
            f"INTERFACE TRACE: on this Dirichlet side {len(_off)} of the {len(_iv)} interior nodes of the {IF} "
            f"edge do not hold the imported trace in the solved field (the first at ({_p[0]:g}, {_p[1]:g}): "
            f"{u[_k]:.6g}, partner_value {_t:.6g}, {abs(u[_k] - _t) / _sc:.1e} of the trace's size apart)"
            + (f"; they all hold one value, {u[_iv[0][0]]:.6g}" if len({u[k] for k, _ in _iv}) == 1 else "")
            + ". Give each interior interface node its own DESIGN POINT DIRICH with VAL = partner_value(x, y) "
              f"at its own (x, y), printed with the digits config.json declares ({_PD}). Nothing was exported.")
# CONSISTENT flux (one rule at every degree): the residual r = A u_h - b of the solved field on 4C's own cells (as
# its VTU holds them, VTK order, its repeated points collapsed by coordinate; A the stiffness plus the reaction's
# c M, as a deck with REACOEFF assembles it: at its interior nodes at most 1.5e-14 of the residual's scale, measured
# on QUAD4 and QUAD9 decks; the source as its nodal interpolant) is
# f_i = int q phi_i ds = -r_i at every interface node; the exported flux is the density of this side's own trace
# space with that functional (openpaso_density.trace_density), the ends an outer Dirichlet condition also holds
# dropped from it. Every interface node is exported, with the interface cells.
from openpaso_interface import OwnElements
from openpaso_density import trace_density
_uid, _ux = {}, []                         # the VTU's points, one per coordinate
for (x, y) in vpts:
    _uid.setdefault(_key(x, y), len(_ux))
    if len(_ux) < len(_uid):
        _ux.append((x, y))
_pid = [_uid[_key(x, y)] for (x, y) in vpts]
_uphi = [0.0] * len(_ux)
for _p, _v in zip(_pid, phi):
    _uphi[_p] = _v
_cells = [[_pid[i] for i in c] for b in _m.cells if b.type in ("quad", "quad9", "triangle", "triangle6") for c in b.data]
_own = OwnElements(_ux, _cells, DEGREE)
_ns = {k: getattr(np, k) for k in ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "tanh", "pi")}
_ns.update(fabs=np.abs, atan=np.arctan, asin=np.arcsin, acos=np.arccos, t=0.0, z=0.0)
_f = lambda x, y: float(eval(SRC_EXPR.replace("^", "**"), dict(_ns, x=x, y=y))) if HAS_SRC else 0.0
_fn = F_SRC if CFG.get("regions") is not None else [_f(x, y) for (x, y) in _ux]   # per region: each cell's own
_r = _own.residual(_uphi, KV, _fn, reaction=CV)
if COUPLED:                                # the n = 1 case recovers no interface flux
    _onif = lambda i: abs(_ux[i][1 - _ALONG] - _ON) <= _qt
    _fc = _own.facets(_onif)                   # the interface cells, as node ids of _ux
    _iface = sorted({i for c in _fc for i in c}, key=lambda i: _ux[i][_ALONG])
    _pos = {i: n for n, i in enumerate(_iface)}
    iface_cells = [[_pos[i] for i in c] for c in _fc]
    _hk = {_key(*p) for p in _hxy}
    _held = [n in (0, len(_iface) - 1) and _key(*_ux[i]) in _hk for n, i in enumerate(_iface)]
    q_own = [float(v) for v in trace_density([(_ux[i][_ALONG],) for i in _iface], iface_cells,
                                             [-_r[i] for i in _iface], _held)]
    co = [list(_ux[i]) for i in _iface]
    vals = [_uphi[i] for i in _iface]
else:
    _iface, iface_cells, _held, q_own, co, vals = [], [], [], [], [], []
# exports.json, written LAST (below, after the level's dumps and its interface file): YOUR interface trace as values,
# YOUR consistent outward flux as normal_fluxes.
# ── EXPORT SELF-CHECK ─ keep this block. It stops the three exports that look
#    fine and are worthless: a non-finite field; a Neumann side whose recovered
#    load is zero in floating point where one was imported (the no-load answer,
#    a flux of ~0); and a flux that is the partner's
#    array negated instead of a recovery from THIS side's own system.
# (json, numpy and Path are the imports at the top of this file)
if not COUPLED:                            # the n = 1 case: no interface, so no export to check
    print(NO_INTERFACE)
_chk_vals = np.asarray(vals, float).ravel()
_chk_flux = np.asarray(q_own, float).ravel()
if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                     "the solve did not produce a usable field, so nothing was exported")
_chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
            if Path("imports.json").is_file() else {})
_chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                             for _d in _chk_imp.values()])
            if _chk_imp else np.zeros(0))
# THE IMPORTED LOAD ENTERED THE SYSTEM. A COMPUTED residual is zero when |r_i| <= REL_FLOOR (sum over the cells of
# |A_c||u_c| + |b_c|)_i, the scale of a residual assembled as element sums (openpaso_interface's residual_scale;
# Higham 2002, eq. 3.5; REL_FLOOR openPASO's floating-point zero): its round-off scales with the cells' |A_c||u_c|,
# not with the flux. On the interface nodes no outer value
# holds, r = A u - b_vol (re-assembled above on 4C's own cells) is the load the import made there. Zero at every such
# node, while the import's own load on this side's interface cells, int g phi_i ds, is not zero by the same rule: A u
# equals the volume load there, and the stop says what its vectors show (a deck that holds the condition with VAL 0
# reaches it as a deck without it does). An import whose own load is zero by that rule cannot be told from
# round-off, and nothing is said. It decides only where r is zero in floating point: where the source's load
# re-assembled here (its nodal interpolant) differs from 4C's (its FUNCT at 4C's own Gauss points), or the solve
# is iterative, r carries that difference and this check says nothing.
if SIDE == "neumann" and _chk_qin.size:
    from openpaso_interface import REL_FLOOR
    from openpaso_density import trace_load
    _chk_on = [n for n in range(len(_iface)) if not _held[n]]          # the interface nodes no outer value holds
    _chk_zs = _own.residual_scale(_uphi, KV, _fn, rows=[_iface[n] for n in _chk_on], reaction=CV)
    _chk_zr = [REL_FLOOR * _chk_zs[_iface[n]] for n in _chk_on]
    _chk_ri = [abs(_r[_iface[n]]) for n in _chk_on]
    _chk_gl = trace_load([(_ux[i][_ALONG],) for i in _iface], iface_cells, [partner_flux(*_ux[i]) for i in _iface])
    _chk_fi = [abs(_chk_gl[n]) for n in _chk_on]
    if _chk_on and all(a <= z for a, z in zip(_chk_ri, _chk_zr)) and any(g > z for g, z in zip(_chk_fi, _chk_zr)):
        raise SystemExit(f"EXPORT SELF-CHECK: the recovered interface load r = A u - b_vol is zero in floating "
                         f"point at the {len(_chk_on)} interface nodes no outer value holds (within its floating-"
                         f"point zero, REL_FLOOR times the sum over the cells of |A_c||u_c| + |b_c|: |r_i| at most "
                         f"{max(_chk_ri):.1e}), while the "
                         f"imported flux makes a load int g phi_i ds there of up to {max(_chk_fi):.1e}, above that "
                         f"zero: at those nodes A u equals the volume load b_vol. Do not couple on")
if SIDE == "dirichlet" and _chk_qin.shape == _chk_flux.shape and _chk_flux.size and (
        np.array_equal(_chk_flux, -_chk_qin)):
    raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's array "
                     "negated, bit for bit: a copy, not a recovery from this side's "
                     "own assembled system")
# NEUMANN LOAD CONSISTENCY (served): the recovered outward flux reproduces the applied load with the opposite
# sign (a validated deck: 1.6 % at h = 0.1); a load in the wrong form runs silently 10x off (measured).
if SIDE == "neumann" and q_own:
    _ax = 1 if IF in ("left", "right") else 0
    _q_applied = [partner_flux(float(x), float(y)) for (x, y) in co]
    _scale = max(abs(x) for x in _q_applied) if _q_applied else 0.0
    if _scale > 0:
        _per_node = [abs(a + b) / _scale for a, b in zip(q_own, _q_applied)]
        _mis = max(_per_node)
        _worst = _per_node.index(_mis)
        # REPORTED, NOT JUDGED: it first speaks on real data, after the solve succeeded (measured: exiting here cost
        # dead couple() calls and a commented-out, sign-flipped block), and no declared number bounds it; the interface checks of the coupled result judge it
        print(f"EXPORT SELF-CHECK (reported): the recovered interface flux against the load you applied: "
              f"max|q_own + q_imported| / max|q_imported| = {_mis:.2e}, largest at interface node "
              f"{_worst} ({co[_worst] if _worst < len(co) else '?'}); a correct Neumann side reproduces its "
              f"load to a few percent. If it does not, check the point-load formula above (the end nodes' rule "
              f"included: their edge to the corner carries load too) and the node coordinates. The export CONTINUES; "
              f"the coupling's residual history decides.",
              file=sys.stderr)
# PER-LEVEL PERSISTENCE: each level its OWN files, named by the config level; build what your task
# hands in from THESE, never from a file the next level overwrites (measured: byte-identical levels).
_LVL = CFG.get("level", "X")
from openpaso_interface import number_format       # the digits config.json declares (17 where none)
_num = number_format(CFG.get("print_digits"))
with open(f"field_level{_LVL}.csv", "w") as _fh:
    _fh.write("x,y,u\\n")
    for (_px, _py), _u in zip(_ux, _uphi):
        _fh.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\\n")
# and THE LEVEL'S CELLS beside it: 4C's own cells, VTK order, as rows of the field file
from openpaso_interface import write_cells
write_cells(f"cells_level{_LVL}.json", _cells, DEGREE)
# and THE INTERFACE FILE: its own trace and own-element outward flux at config.json "interface_points" (else
# every node of its interface cells), from its own cells as 4C wrote them -- not what it exports or receives.
from openpaso_interface import write_side_interface
if COUPLED:                                # the n = 1 case writes no interface file
    _leg = {"left": ((X0, Y0), (X0, Y1)), "right": ((X1, Y0), (X1, Y1)), "bottom": ((X0, Y0), (X1, Y0)),
            "top": ((X0, Y1), (X1, Y1))}[IF]
    write_side_interface(f"interface_level{_LVL}.csv", _own, _uphi, [_leg], CFG, k=KV)
# exports.json LAST, after the level's dumps and its interface file: the driver takes its existence as the proof
# of a finished run, so a run that stops in a dump writes none (measured: written before them, it stood beside a run
# that had stopped in the interface writer, and the side was read as having exported)
if COUPLED:                                # the n = 1 case writes no exports.json
    from openpaso_interface import refuse_empty_interface
    json.dump(refuse_empty_interface({"field_name": "u", "coordinates": co, "values": (vals if SIDE == "neumann" else []),
               "normal_fluxes": q_own, "n_points": len(co), "degree": DEGREE,
               "cells": iface_cells, "cell_dim": 1}),   # the interface cells: node index lists into coordinates, VTK order
              open("exports.json", "w"))
# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its own -- the
# audit reads that exact shape (measured: a log whose only NDOF sits inside a
# prose line is not read). The descriptive line follows it.
print(f"NDOF = {len(nodes)}")
print(f"4C {SIDE if COUPLED else 'single-code'} participant: NDOF = {len(nodes)}  "
      f"max|u| = {max(abs(t) for t in (vals if COUPLED else _uphi)) if (vals if COUPLED else _uphi) else 0:.6e}")
_DONE.append(True)                         # the end: the at-exit check has nothing to say

# ── WHAT YOUR SOLVE MUST LEAVE BEHIND ──────────────────────────────────────
# The recovery and export above use these names; the elided deck-and-solve block
# has to define every one, or the rest will not run:
#
#     <the names the holes' Leaves lines state>
#
# Each one is stated in words in the hole's Leaves line. YOUR deck must have produced out-vtk-files/*.vtu
# carrying phi_1 (every interface node is exported, with its cells). openPASO does not serve the solve, but it will
# not make you guess which variables the hole was filling.
```

* THE EXPORTED FLUX IS THE CONSISTENT ONE: the scaffold re-assembles phi_1's
  residual on 4C's own cells and exports the density of its functional on the
  interface cells, as the reaction recovery is derived for every other backend
  in this corpus. 4C's own `CALCFLUX_BOUNDARY` output (with a `SCATRA FLUX CALC
  LINE CONDITIONS` entry, the spelling in the binary's own grammar, `4C -p`) is
  not read.

  `CALCFLUX_DOMAIN: "diffusive"` is a DIFFERENT quantity: the L2 projection of
  `-D grad(phi)` over the whole subdomain, sampled at the interface. The
  gradient of a linear solution is only O(h) accurate ON the boundary — the
  superconvergence points are interior — and the boundary trace is exactly
  what the coupling reads. Measured on a manufactured solution: the projected
  flux converges at order ~1.1 and drags the measured field order to ~1.75
  against a band that ends at 1.6, while the consistent flux gives ~2.05. The projected domain flux sets the order of the answer.

  Computing the flux yourself from `phi_1` differences is worse still.
* A 4C VTU repeats every node once per element (QUAD4 -> 4 copies of each
  node). Collapse duplicates by coordinate before exporting, or `n_points` is
  four times too large and changes with the mesh.
* `DLINE-NODE TOPOLOGY` must list the nodes of every design line you reference.
  A `DESIGN LINE ... CONDITIONS` entry with `E: 2` and no DLINE 2 topology is
  accepted and does nothing.
* The 4C binary needs its dependency libraries on `LD_LIBRARY_PATH`; put that
  directory in `FOURC_LD` if the binary does not find them by itself.''')


def _ngsolve() -> str:
    return _payload(
        "NGSolve",
        "**Either side, in either subdomain.** All four role/position "
        "combinations were run as real couplings on this install — against "
        "FEniCSx and against scikit-fem, with non-matching interface meshes — "
        "and all converged.",
        "ngsolve", _launch_py(),
        '''\
* TWO CONSECUTIVE `gfu.Set(value, definedon=mesh.Boundaries(...))` CALLS CANCEL
  EACH OTHER. The second `Set` zeroes what the first wrote outside its own
  region, so setting the outer Dirichlet value and then the interface value
  loses one of them — and the run finishes with a plausible, WRONG answer, not
  an error. Put every Dirichlet value into ONE `mesh.BoundaryCF({...})`.
* `Integrate(grad(gfu)[0], mesh, definedon=mesh.Boundaries("..."))` RETURNS
  EXACTLY 0.0. An H1 GridFunction's gradient has no boundary trace. Use the
  reaction/residual method — `a.mat * gfu.vec - f.vec` restricted to the
  interface DOFs — which is also the more accurate flux.
* `SplineGeometry.AddRectangle(..., bcs=(...))` names the edges in the order
  bottom, right, top, left. Getting that order wrong silently puts the
  interface condition on the wrong edge.
* Netgen meshing is DETERMINISTIC across separate processes for the same
  geometry and `maxh`, which is what makes "the same number of interface
  points every iteration" hold — each coupling iteration is a fresh process
  that re-meshes from scratch. Do not introduce anything mesh-size-dependent
  that varies with the imported data.
* At `order=1` the H1 DOFs coincide with the mesh vertices, so
  `NodeId(VERTEX, i)` gives you a stable interface indexing. At higher order
  you must locate the interface DOFs properly instead.
* Solve with `a.mat.Inverse(fes.FreeDofs(), inverse="sparsecholesky")` applied
  to the residual after setting the Dirichlet data — the direct
  `gfu.vec.data = a.mat.Inverse() * f.vec` form ignores your BCs.''')


def _skfem() -> str:
    return _payload(
        "scikit-fem",
        "**Either side, in either subdomain.** All four role/position "
        "combinations were run as real couplings on this install — against "
        "FEniCSx and against NGSolve, with non-matching interface meshes — and "
        "all converged.",
        "skfem", _launch_py(),
        '''\
* This is the lightest participant of the set: pure Python, numpy + scipy, no
  compilation and no JIT. If you are prototyping a coupling and do not care
  which code solves a side, start here.
* `MeshTri.init_tensor(x, y)` (P1) or `MeshQuad.init_tensor(x, y)` with
  `ElementQuad2` (Q2) builds the structured subdomain mesh directly from your
  NX/NY, so the interface node set is exactly predictable.
* `facets_satisfying(...)` defaults to `boundaries_only=False` in current
  scikit-fem, so it can return INTERIOR facets that happen to satisfy your
  predicate. That is harmless when the interface is a domain edge (as here) and
  wrong the moment it is not — pass `boundaries_only=True` when in doubt.
* Applying the imported value: put it into the solution vector at the interface
  DOFs and pass those DOFs as `D` to `condense`. Applying an imported flux: a
  `LinearForm` assembled on a `FacetBasis` restricted to the interface facets.
* Getting the outgoing flux: the residual `K @ x - f` at the CONSTRAINED
  interface DOFs is the consistent nodal flux and needs no differentiation.
  Its density solves M q = -r with the interface trace mass matrix, at P1 and
  Q2 alike (openpaso_density.trace_density, the rows an outer Dirichlet
  condition also holds dropped); keep the convention consistent with the
  partner.
* scikit-fem gives you the assembled matrices, so it is the easiest backend in
  which to check a coupling by hand: assemble the two subdomains and the
  monolithic problem and compare. That is the strongest verification available
  for a partitioned coupling and it costs a few lines here.''')



def _fsi() -> str:
    """knowledge(topic='coupling', solver='fsi') — the FSI pattern.

    Not a backend. It is served through the same dispatch because an agent with
    an FSI problem asks for FSI, not for "the FEniCSx participant plus the
    scikit-fem participant plus the three things nobody wrote down".
    """
    return (
        "# Partitioned fluid-structure interaction with `couple`\n\n"
        "## What FSI needs that a scalar coupling does not\n\n"
        "Everything in `knowledge(topic='coupling')` still applies — the "
        "participant contract, the JSON shapes, the relaxation. FSI adds four "
        "things, and the two scripts below are one worked pair that has all "
        "four.\n\n"
        "1. **The exchange is VECTOR-valued.** `values` is an (N, 2) or (N, 3) "
        "list: a traction one way, a displacement the other. The driver relaxes "
        "the flattened vector; its stop test is one norm per physical field "
        "the partner receives, each relative to its own norm, so a traction and a "
        "displacement many orders apart are each converged on their own scale "
        "(each field's change is in `block_residuals`).\n"
        "2. **The two participants exchange DIFFERENT quantities.** A "
        "Dirichlet-Neumann heat coupling passes temperature one way and flux "
        "the other; FSI passes traction one way and displacement the other, and "
        "the fluid consumes the displacement by MOVING ITS MESH (ALE), not by "
        "setting a boundary value. That mesh motion is the entire "
        "structure-to-fluid direction. If it is missing you have a rigid-wall "
        "flow solve dressed as FSI, and every force-side check will pass.\n"
        "3. **The traction sign has to be decided once, in writing.** See the "
        "section below; getting it wrong in both places is silent.\n"
        "4. **The iteration can be unstable for physical reasons.** Added mass: "
        "with an incompressible fluid and a light structure the unrelaxed "
        "iteration diverges, and a smaller time step makes it worse. "
        "`knowledge(topic='pitfalls', solver='coupling', physics='fsi')` has "
        "the criterion and what to do.\n\n"
        "## THE SIGN, ONCE\n\n"
        "```\n"
        "  fluid exports  values = t = sigma_f . n_s = -sigma_f . n_f\n"
        "                        = THE LOAD ON THE STRUCTURE\n"
        "  structure applies it DIRECTLY as a Neumann traction, no sign change\n"
        "```\n"
        "`n_f` is the fluid's outward normal on the interface and `n_s = -n_f` "
        "the structure's. Cauchy's `t(n) = sigma.n` is the traction exerted BY "
        "the material `n` points INTO, so `sigma_f . n_f` is what the structure "
        "does to the fluid and the load on the structure is its negative. Check "
        "against hydrostatics before you trust an implementation: `sigma_f = "
        "-p I` with `p > 0` gives `t = +p n_f`, the fluid pushing the wall away "
        "from itself.\n\n"
        "Both participants ALSO export `normal_fluxes`, each with respect to "
        "ITS OWN outward normal, so the two must sum to zero; compare them "
        "yourself, because couple()'s verdict judges only that they are finite. "
        "Be clear about what that comparison buys: it "
        "measures the FORCE TRANSFER across two non-matching interface "
        "discretisations. It cannot see a convention flipped on both sides.\n\n"
        "## Interface parametrisation\n\n"
        "Both sides send `coordinates` in the UNDEFORMED positions of their own "
        "interface nodes, and the displacement carries the motion. The "
        "interface is a material surface, so that parametrisation is fixed; "
        "sending deformed coordinates makes each side interpolate against "
        "something that moves with the answer.\n\n"
        "## THE FLUID PARTICIPANT (FEniCSx) — contract, solve elided; edit the marked block and write the solve\n\n"
        "write_participant_contract(solver='fenics', variant='fsi_fluid', path=...) writes it.\n\n"
        + _file_fence("python", _script('fsi_fluid_fenics'), "fenics", "fsi_fluid") + "\n\n"
        "## THE STRUCTURE PARTICIPANT (scikit-fem) — contract, solve elided; edit the marked block and write the solve\n\n"
        "write_participant_contract(solver='skfem', variant='fsi', path=...) writes it.\n\n"
        + _file_fence("python", _script('fsi_solid_skfem'), "skfem", "fsi_solid") + "\n\n"
        "TWO MORE STRUCTURE PARTICIPANTS ship with the same contract, and both "
        "have been run as real coupled FSI on this install: "
        "`participant_fsi_solid_fenics.py` (FEniCSx, same interpreter as the "
        "fluid; write_participant_contract(solver='fenics', variant='fsi_solid', ...)) "
        "and `participant_fsi_solid_fourc.py` (write_participant_contract(solver='fourc', "
        "variant='fsi', ...); 4C — a plain-Python "
        "WRAPPER that writes an inline-mesh 4C deck, runs the binary and reads "
        "the VTU back, so it runs under an ordinary python with numpy and "
        "meshio, not under 4C). Running the pair once with each is how you find "
        "out whether an answer depends on one structure code. Two things worth "
        "knowing before you use the 4C one: its WALL QUAD4 is bilinear and "
        "shear-locks in bending, so a plate a few elements thick comes out too "
        "stiff and the mesh has to be refined until that bias is below whatever "
        "you are asserting; and a spatially varying surface traction goes in as "
        "VAL x FUNCT with FUNCT a symbolic expression, where a POLYNOMIAL FIT "
        "is a silently wrong boundary condition rather than an error — the "
        "shipped participant emits the piecewise-linear interpolant exactly, "
        "using `heaviside`, and reports the deviation every iteration.\n\n"
        "## Wiring them\n\n"
        "```python\ncouple(participants=[\n"
        '  {"name":"fluid","command":["<fenicsx python>","participant_fluid.py"],\n'
        '   "work_dir":"/abs/fluid","imports_from":["solid"]},\n'
        '  {"name":"solid","command":["<python>","participant_solid.py"],\n'
        '   "work_dir":"/abs/solid","imports_from":["fluid"]}],\n'
        "  tol=<the coupling_tol your sides' config.json declare>, window=5, theta=0.5,\n"
        "  monolithic={...}, probe=True)\n```\n\n"
        "`probe=True` is not optional for FSI. The interface-sensitivity probe "
        "is the ONLY check that separates a real two-way coupling from a fluid "
        "that never moves its mesh.\n\n"
        "## Checking it, in the order the checks are worth anything\n\n"
        "1. **Run each participant by hand first**, with no `imports.json`, and "
        "check the fluid's net interface force against a configuration you can "
        "compute. For a straight channel with the wall held rigid that is plane "
        "Poiseuille: pressure drop `12*mu*U_mean*L/H^2`, so the net normal "
        "force on the wall is `dp*L/2` and the net tangential force is "
        "`6*mu*U_mean/H*L`. This is the check that catches a wrong sign or a "
        "wrong unit, and it is the only one here that does not share code with "
        "the coupling.\n"
        "2. **Both directions, by suppression.** Re-run with the fluid's mesh "
        "motion switched off. If the converged deflection does not change, the "
        "coupling is one-way, whatever it is called. Report the size of the "
        "change; it is the only quantitative evidence that the reverse "
        "direction carries physics.\n"
        "3. **Interface equilibrium and kinematic continuity, COMPONENTWISE.** "
        "Net force out of the fluid against net force into the structure, and "
        "the displacement the fluid imposed against the structure's own. A "
        "coupling that drops the tangential component passes every check that "
        "only looks at totals.\n"
        "4. **A reference solve.** `fsi_reference_newtonkrylov.py` in the same "
        "directory re-solves the coupled interface equation by Newton-Krylov "
        "and writes `monolithic.json`, so it plugs straight into "
        "`couple(monolithic=...)`. It establishes that the ITERATION found the "
        "root — read its docstring for what it cannot establish, which is "
        "anything wrong INSIDE a participant, because it drives the same "
        "scripts.\n"
        "5. **An independent code.** For FSI that means a native monolithic FSI "
        "solver on the same geometry. 4C has one "
        "(`PROBLEMTYPE: Fluid_Structure_Interaction` with a monolithic "
        "`COUPALGO`). Nothing above substitutes for it.\n\n"
        "## Traps\n\n"
        "`knowledge(topic='pitfalls', solver='coupling', physics='fsi')` — the "
        "traction sign, added mass, the one-way FSI that passes everything, the "
        "whole-convention flip that even a reference re-solve agrees with, the "
        "inverted ALE mesh that hangs instead of failing, and why the traction "
        "recovered from the structure's own stress field is not an equilibrium "
        "check.\n")


# ══════════════════════════════════════════════════════════════════════════
# DISPATCH
# ══════════════════════════════════════════════════════════════════════════

_BACKENDS = {
    "fenics": _fenics, "fenicsx": _fenics, "dolfinx": _fenics,
    "fourc": _fourc, "4c": _fourc,
    "fsi": _fsi, "fluid-structure": _fsi, "fluid_structure": _fsi,
    "ngsolve": _ngsolve,
    "skfem": _skfem, "scikit-fem": _skfem, "scikitfem": _skfem,
}

_ALIAS_CANON = {"fenics": "fenics", "fenicsx": "fenics", "dolfinx": "fenics",
                "fsi": "fsi", "fluid-structure": "fsi",
                "fluid_structure": "fsi",
                "fourc": "fourc", "4c": "fourc", "ngsolve": "ngsolve",
                "skfem": "skfem", "scikit-fem": "skfem", "scikitfem": "skfem",
                "dune": "dune", "dune-fem": "dune", "dunefem": "dune",
                "dealii": "dealii", "deal.ii": "dealii",
                "febio": "febio", "kratos": "kratos", "sparta": "sparta"}


def _participant_chunks(text: str, limit: int = 9000) -> list[str]:
  """Split source at line boundaries while preserving it exactly."""
  chunks: list[str] = []
  lines: list[str] = []
  size = 0
  for line in text.splitlines(keepends=True):
    if lines and size + len(line) > limit:
      chunks.append("".join(lines))
      lines, size = [], 0
    lines.append(line)
    size += len(line)
  if lines:
    chunks.append("".join(lines))
  return chunks


_PARTICIPANT_LABELS = {
  "thermoelastic": "thermo-elastic",     # before "elastic": it contains that word
  "neumann": "Neumann-side",
  "elastic": "vector elasticity",
  "transient": "transient",
  "3d": "3-D",
  # THE FLUID-STRUCTURE CONTRACTS ARE NAMED THE OTHER WAY ROUND, participant_fsi_<role>_<code>.py,
  # and this resolver could not see them. Measured on a fluid-structure round: every orchestrator
  # passed physics='fsi', four of five wrote variant='fsi', and the writer put the SCALAR heat
  # contract on disk in all five cells, its reply calling it "the base contract" (5-8 minutes a
  # cell; one fluid side was built on it, and a restore step overwrote a cell's fluid file with it).
  "fsi_fluid": "fluid-structure FLUID-side",
  "fsi_solid": "fluid-structure STRUCTURE-side",
  # THE WHOLE-BODY THERMO-STRUCTURAL CONTRACTS are named the same way, participant_tsi_<role>_<code>.py: both
  # sides occupy the whole body and exchange volume fields (a field coupling, not a domain decomposition). Before
  # they were served, the coupling gate judged each of them against the code's nearest served contract and refused
  # all six.
  "tsi_thermal": "whole-body thermo-structural THERMAL-side",
  "tsi_mech": "whole-body thermo-structural MECHANICAL-side",
}
# Words a request may carry that choose no variant: the parts door's own words, words that name no
# physics, and the Dirichlet role, which no code ships a file of its own for (the base contract is
# that side, or both).
_REQUEST_FILLER = __import__("re").compile(
  r"participants?|contract|script|program|part\d*|base|default|dirichlet|side|file|code|whole|full"
  r"|the|for|of|a|my|this|")


def _request_word(request: str) -> tuple:
  """(the variant word a request names, '' for the base; the words in it that name nothing).

  A request is a variant word (the writer's `variant`) or a parts signal, 'participant[:<word>]
  :part<k>', with the knowledge door's physics word appended. A word that holds a label
  ('elasticity' holds 'elastic') names that label, the first in _PARTICIPANT_LABELS order; any
  spelling of fluid-structure names 'fsi', its role 'fsi_fluid' or 'fsi_solid' when it says one.
  A word that names none of them is returned as unknown -- never read as the base contract."""
  found, unknown = [], []
  # the brackets of the notation 'participant[:<variant>]:part<k>', which the writer's description
  # shows, are not part of a word
  for tok in (request or "").strip().lower().replace("_", "-").replace("[", "").replace("]", "").split(":"):
    tok = " ".join(tok.split())
    fsi = tok.replace("fluid-structure", "fsi").replace("fluid structure", "fsi")
    if "fsi" in fsi.replace("-", " ").split() or fsi.startswith("fsi"):
      rest = fsi.replace("fsi", "", 1)
      found.append("fsi_fluid" if "fluid" in rest else
                   "fsi_solid" if ("solid" in rest or "structur" in rest) else "fsi")
      continue
    if tok in ("tsi-thermal", "tsi-mech"):
      found.append(tok.replace("-", "_"))
      continue
    hit = next((c for c in _PARTICIPANT_LABELS if not c.startswith(("fsi", "tsi")) and c in tok), None)
    if hit is not None:
      found.append(hit)
    elif not all(_REQUEST_FILLER.fullmatch(w) for w in tok.replace("-", " ").split()):
      unknown.append(tok)
  order = (["fsi_fluid", "fsi_solid", "fsi", "tsi_thermal", "tsi_mech"]
           + [c for c in _PARTICIPANT_LABELS if not c.startswith(("fsi", "tsi"))])
  word = min(found, key=order.index) if found else ""
  return word, unknown


def _fsi_paths(key: str) -> dict:
  """{'fsi_fluid' | 'fsi_solid': path} of the fluid-structure contracts `key` ships."""
  return {f"fsi_{role}": p for role in ("fluid", "solid")
          for p in [_PARTICIPANT_DIR / f"participant_fsi_{role}_{key}.py"] if p.is_file()}


def _variant_listing(key: str) -> str:
  """The variant words `key` has, as the refusals name them."""
  words = [w for w in _PARTICIPANT_LABELS if _variant_path(key, w) is not None]
  return ("'' (the base contract: single-field, steady, 2-D)"
          + "".join(f", '{w}'" for w in words)
          + (" -- 'fsi' names the fluid-structure one" if len(_fsi_paths(key)) == 1 else ""))


def _variant_path(key: str, word: str):
  """The contract file of `key` a resolved variant word names, or None."""
  if word.startswith("fsi_"):
    return _fsi_paths(key).get(word)
  if word.startswith("tsi_"):
    path = _PARTICIPANT_DIR / f"participant_tsi_{word[4:]}_{key}.py"
    return path if path.is_file() else None
  path = _PARTICIPANT_DIR / f"participant_{key}{'_' + word if word else ''}.py"
  return path if path.is_file() else None


def _resolved_word(key: str, request: str) -> tuple:
  """(the label key the request resolves to for `key`, '' for the base; refusal text or '')."""
  word, unknown = _request_word(request)
  if unknown:
    return "", (f"# No contract for variant {unknown[0]!r} of solver={key!r}\n\n"
                f"{unknown[0]!r} names none of this install's {key} contracts, so nothing was "
                f"served or written. The variant words it has: {_variant_listing(key)}.")
  if word == "fsi":
    fsi = _fsi_paths(key)
    if len(fsi) == 1:
      return next(iter(fsi)), ""
    if len(fsi) == 2:
      return "", (f"# {key} ships TWO fluid-structure contracts: name the side\n\n"
                  f"variant='fsi_fluid' is the fluid side ({fsi['fsi_fluid'].name}) and "
                  f"variant='fsi_solid' the structure side ({fsi['fsi_solid'].name}); take the one "
                  f"your task gives this code. Nothing was served or written for 'fsi'.")
    return "", (f"# No fluid-structure participant for solver={key!r}\n\n"
                f"The fluid-structure contracts ship for "
                + ", ".join(sorted({p.stem.rsplit("_", 1)[1]
                                    for p in _PARTICIPANT_DIR.glob("participant_fsi_*_*.py")}))
                + f". The variant words {key} has: {_variant_listing(key)}.")
  return word, ""


def resolve_participant(solver: str, request: str = "") -> tuple:
  """(path, label, error) for the participant contract a request names.

  One resolver for every door that hands out a participant, so the file the
  knowledge reply serves in parts and the file the writer puts on disk can
  never be two different files. `error` is the served refusal text when there
  is no such contract; then `path` is None. A request whose word names no
  contract is refused with the words that do: it is never served the base."""
  key = _ALIAS_CANON.get((solver or "").strip().lower())
  if not key or key not in _BACKEND_ORDER:
    return None, "", (f"# No coupling participant for solver={solver!r}\n\n"
                      f"Choose one of: {', '.join(_BACKEND_ORDER)}.")
  word, refusal = _resolved_word(key, request)
  if refusal:
    return None, "", refusal
  path = _variant_path(key, word)
  if path is None:
    # THE BASE CONTRACT TAKES BOTH ROLES where it carries a SIDE switch: a request for
    # its Neumann side is answered with it, said, rather than with a bare "none".
    both = word == "neumann" and _base_takes_both_sides(key)
    return None, "", (f"# No {_PARTICIPANT_LABELS.get(word, word or 'base')} "
                      f"participant for solver={solver!r}\n\n"
                      + (f"The base contract (variant='') serves BOTH sides: set SIDE = \"neumann\" "
                         f"in it, or \"side\": \"neumann\" in config.json where it reads config. "
                         if both else "")
                      + f"The variant words {key} has: {_variant_listing(key)}.")
  return path, _PARTICIPANT_LABELS.get(word, "base"), ""


# THE MODEL A SERVED CONTRACT'S CODE SOLVES, where it is not the small-strain default (decision D6, 7 Nov 2026; the
# third review's T5, 12 Nov 2026): contract file -> the "kinematics" its config.json declares. FEBio's solid elements
# solve at finite strain (the deck's `isotropic elastic` is St. Venant-Kirchhoff), so the prepared config.json of the
# FEBio solid contract declares it: the model is fixed by the deck openPASO serves, not by the task, and leaving its
# declaration to the agent left a correct FB2 result through openPASO's own path NOT VERIFIED (the residual's rate 1.03
# against 1.60, SPEC 10.9). The scalar FEBio contract solves a scalar equation, whose checks read no kinematics.
CONTRACT_KINEMATICS = {"participant_febio_elastic.py": "finite_strain"}


def contract_kinematics(solver: str, request: str = "") -> str | None:
  """The "kinematics" the served contract a request names declares (CONTRACT_KINEMATICS); None for the default
  (small strain) or when no contract is named."""
  path, _label, _err = resolve_participant(solver, request)
  return CONTRACT_KINEMATICS.get(path.name) if path is not None else None


def _base_takes_both_sides(key: str) -> bool:
  """True when the base contract of `key` carries a SIDE switch that names the Neumann side."""
  import re
  base = _PARTICIPANT_DIR / f"participant_{key}.py"
  return bool(base.is_file() and re.search(r'^SIDE\s*=.*"neumann"', base.read_text(), re.M))


def participant_variants() -> dict:
  """{solver: the variant words resolve_participant finds a contract for on this install}, the
  base contract ('') first. Read through the resolver, so the writer's docstring cannot list a
  variant the resolver refuses (measured: 'neumann' was listed for every solver, three FEniCSx
  workers asked for it first, and FEniCSx has none)."""
  return {key: [w for w in [""] + list(_PARTICIPANT_LABELS) if resolve_participant(key, w)[0] is not None]
          for key in _BACKEND_ORDER}


def participant_variants_text() -> str:
  """What each solver's contract writer accepts as `variant`, in plain words, from
  participant_variants(), and which base contracts serve both sides."""
  table = participant_variants()
  words = "; ".join(f"{key} " + (", ".join(f"'{w}'" for w in ws if w) or "none")
                    for key, ws in table.items())
  both = [key for key, ws in table.items() if "neumann" not in ws and _base_takes_both_sides(key)]
  own = [key for key, ws in table.items() if "neumann" in ws]
  two = [key for key, ws in table.items() if "fsi_fluid" in ws and "fsi_solid" in ws]
  return (f"`variant` is '' for the base contract, or one of the words this install's contracts "
          f"carry: {words}. The base contract serves both the Dirichlet and the Neumann side for "
          f"{', '.join(both)} (SIDE in its edit block, or \"side\" in config.json where it reads "
          f"config)" + (f"; {', '.join(own)} {'has' if len(own) == 1 else 'have'} a 'neumann' variant "
                        f"for that side" if own else "")
          + f". 'fsi' writes a code's one fluid-structure contract"
          + (f" ({', '.join(two)} {'ships' if len(two) == 1 else 'ship'} two, the fluid and the "
             f"structure side: name 'fsi_fluid' or 'fsi_solid')" if two else "")
          + "; a word that names no contract of the code is refused with the words it has.")


def _participant_key_suffix(solver: str, request: str = "") -> tuple:
  """(canonical solver key, file suffix) the resolver used; ('', '') when unknown."""
  key = _ALIAS_CANON.get((solver or "").strip().lower()) or ""
  if not key:
    return "", ""
  word, _refusal = _resolved_word(key, request)
  return key, (f"_{word}" if word else "")


def _door_scaffold(key: str) -> str:
  """The config-driven participant the door shows for 4C or DUNE-fem (base role),
  as code; '' if the door shows none."""
  door = {"fourc": _fourc, "dune": _dune}.get(key)
  if door is None:
    return ""
  payload = door()
  i = payload.find("## PARTICIPANT CONTRACT")
  j = payload.find("```python", i if i >= 0 else 0)
  k = payload.find("```", j + 9) if j >= 0 else -1
  if j < 0 or k < 0:
    return ""
  block = payload[j + len("```python"):k].lstrip("\n")
  return block if ("config.json" in block and "exports.json" in block) else ""


def participant_companions(solver: str, request: str = "") -> tuple:
  """([(file name, text), ...], error): the files served BESIDE a participant
  contract -- for the deal.II wrapper, its program scaffold (holes elided) and
  the six-line CMakeLists.txt that builds it. The knowledge door shows these
  texts and write_participant_contract writes them next to the wrapper; both
  come from here, so they cannot differ."""
  path, _label, err = resolve_participant(solver, request)
  if path is None:
    return [], ""
  name = _PROGRAM_OF.get(path.name)
  if name is None:
    return [], ""
  text, err = served_program(name)
  if err:
    return [], f"[openPASO WITHHOLDS {name}] {err}; refusing rather than serving it."
  return [(name, text), ("CMakeLists.txt", _dealii_cmake(name))], ""


# THE REFERENCE TEXTS A CODE'S CONTRACTS CARRY AS FILES (decision D4: code is delivered as files): the deck
# skeletons of a code run from a deck, written beside every contract of that code. Only 4C serves skeletons.
_REFERENCE_FILES = {"fourc": ("backends.fourc.deck_grammar", "FOURC_DECK_SKELETON_FILES")}


def participant_references(solver: str, request: str = "") -> list:
  """[(file name, text), ...]: the reference texts write_participant_contract writes beside the contract a
  request names (they hold no hole and are never filled); [] when the code serves none."""
  path, _label, _err = resolve_participant(solver, request)
  key = _ALIAS_CANON.get((solver or "").strip().lower(), "")
  where = _REFERENCE_FILES.get(key)
  if path is None or where is None:
    return []
  try:
    files = getattr(__import__(where[0], fromlist=[where[1]]), where[1])
  except Exception:                                   # noqa: BLE001
    return []
  return [(name, text) for name, text in files if isinstance(text, str) and text.strip()]


def participant_contract_text(solver: str, request: str = "") -> tuple:
  """(text, error): the WHOLE served contract for one participant, solve
  elided, exactly the concatenation of the parts the knowledge door serves --
  it is produced by the same `_serve_participant` call, which fails closed.

  4C AND DUNE-fem SHOW A CONFIG-DRIVEN SCAFFOLD, AND THIS IS IT. Their doors
  lead with a scaffold that reads the level's mesh from config and writes the
  per-level dumps, and said the writer puts "this same text, byte for byte" on
  disk -- while the writer put the older file contract there, which hard-codes
  the mesh and dumps nothing (measured: all five cells of a coupled round got
  it, and a ladder ran three levels on one mesh)."""
  path, _label, err = resolve_participant(solver, request)
  if path is None:
    return "", err
  key, suffix = _participant_key_suffix(solver, request)
  if not suffix:
    scaffold = _door_scaffold(key)
    if scaffold:
      return scaffold, ""
  return _serve_participant(path), ""


def coupling_participant(solver: str, request: str = "") -> str:
  """Return one bounded chunk of a participant CONTRACT (solve elided).

  Every door that hands out a participant passes through `_serve_participant`,
  this one included: the chunks are cut from the ELIDED text, so no part and
  no concatenation of parts ever contains a marked SOLVE region."""
  import hashlib
  import re

  path, label, err = resolve_participant(solver, request)
  if path is None:
    return err
  key, suffix = _participant_key_suffix(solver, request)
  requested = (request or "").strip().lower().replace("_", "-")
  match = re.search(r"(?:^|:)part(\d+)(?:$|:)", requested)
  part = int(match.group(1)) if match else 1
  companions, cerr = participant_companions(solver, request)
  # A VARIANT'S PROGRAM PARTS NAME THEIR VARIANT: the NEXT signal of the transient
  # program named 'participant:program:part2', which is the steady program's part 2.
  prog_role = f"{suffix.lstrip('_')}:" if suffix else ""
  if "program" in requested.split(":") and (companions or cerr):
    return cerr or _program_part(key, companions, part, prog_role)
  source, _ = participant_contract_text(solver, request)   # the writer's text, part by part
  chunks = _participant_chunks(source)
  if not 1 <= part <= len(chunks):
    return (f"# Invalid participant part {part}\n\n"
            f"{path.name} has {len(chunks)} parts; request part1 through "
            f"part{len(chunks)}.")
  next_call = ""
  if part < len(chunks):
    role = f":{suffix.lstrip('_')}" if suffix else ""
    next_call = (
      "\nNEXT: request "
      f"`signal='participant{role}:part{part + 1}'`. ")
  elif companions:
    digest = hashlib.sha256(source.encode()).hexdigest()
    next_call = (f"\nFINAL PART. SHA-256 of the served wrapper text: `{digest}`. The wrapper has "
                 f"no hole: its solve is the program {companions[0][0]} beside it, whose holes "
                 f"are yours. write_participant_contract writes both files and its "
                 f"CMakeLists.txt; the program is also `signal='participant:{prog_role}program:part1'`. ")
  else:
    digest = hashlib.sha256(source.encode()).hexdigest()
    next_call = (f"\nFINAL PART. SHA-256 of the served contract text: `{digest}`. "
                 "It is the contract with the solve elided, not a complete "
                 "program: write the solve where the elision banner sits. ")
  # THE HEADER NAMES THE ONE CALL THAT WRITES THE FILE, AND WHERE THE FACTS ARE. Measured: two
  # workers whose briefs dropped the writer fetched their contracts as parts and retyped them
  # (74k characters, about seven minutes), then hit API errors the served facts for their codes
  # name -- facts neither fetched. The header said only "Concatenate only the fenced code".
  variant = f"variant='{suffix.lstrip('_')}', " if suffix else ""
  # A FLUID-STRUCTURE SIDE'S FACTS COME WITH THE FLUID-STRUCTURE DOOR: the plain door serves the
  # code's single-field facts, and a structure or fluid side needs its own.
  facts_door = (f"knowledge(topic='coupling', solver='{key}', physics='fsi')" if suffix.startswith("_fsi")
                else f"knowledge(topic='coupling', solver='{key}')")
  return (
    f"# {key} {label} participant CONTRACT (solve elided): part {part} of {len(chunks)}\n\n"
    f"ONE CALL WRITES THIS WHOLE FILE, byte for byte: write_participant_contract(solver='{key}', "
    f"{variant}path='<absolute path of the .py file in your working directory>'); use it rather "
    f"than retyping the parts. The API facts measured for {key} on this install -- the calls that "
    f"work and what a wrong one prints -- come with {facts_door}; "
    "read them before you fill a hole. Assembling the parts instead: concatenate only the fenced "
    "code contents in part order, without the headings. Then edit `EDIT THIS BLOCK` and "
    + (f"fill the holes of the program {companions[0][0]} beside it.\n\n" if companions else
       "write the solve where the elision banner sits.\n\n")
    + f"```python\n{chunks[part - 1]}```\n{next_call}\n")


def _program_part(key: str, companions: list, part: int, role: str = "") -> str:
  """One bounded chunk of a wrapper's program scaffold (holes elided); the last
  part carries the CMakeLists.txt that builds it. `role` is the variant's word and a
  colon ('transient:', 'elastic:'), '' for the base contract."""
  import hashlib
  (name, text), extra = companions[0], companions[1:]
  chunks = _participant_chunks(text)
  if not 1 <= part <= len(chunks):
    return (f"# Invalid program part {part}\n\n{name} has {len(chunks)} parts; request "
            f"participant:{role}program:part1 through participant:{role}program:part{len(chunks)}.")
  tail = (f"\nNEXT: request `signal='participant:{role}program:part{part + 1}'`. " if part < len(chunks) else
          f"\nFINAL PART. SHA-256 of the served {name}: `{hashlib.sha256(text.encode()).hexdigest()}`. "
          f"Its holes are yours; it does not compile until each is filled."
          + "".join(f"\n\n{nm}, beside it:\n\n```cmake\n{tx}```" for nm, tx in extra) + "\n")
  return (f"# {key} program scaffold {name} (holes elided): part {part} of {len(chunks)}\n\n"
          f"write_participant_contract(solver='{key}', path='<absolute path of the wrapper .py>') "
          f"writes this same text beside its wrapper, byte for byte, with its CMakeLists.txt. The "
          f"API facts measured for {key} on this install come with knowledge(topic='coupling', "
          f"solver='{key}'). Assembling the parts instead: concatenate only the fenced code "
          "contents in part order into one file.\n\n"
          f"```cpp\n{chunks[part - 1]}```\n{tail}\n")


def _symbol_in_contracts(key: str, needles: list) -> str:
    """Where the first needle that a contract of `key` (or a file written beside it) carries sits: the file, the
    call that writes it and the lines, as a reply; '' when none carries one. A `def` needle spans its function."""
    texts = []
    for word in participant_variants().get(key, []):
        text, err = participant_contract_text(key, word)
        if text and not err:
            path, label, _e = resolve_participant(key, word)
            texts.append((word, path.name if path is not None else "", label, text))
            companions, _cerr = participant_companions(key, word)
            texts.extend((word, nm, f"{label} contract's program", tx) for nm, tx in companions
                         if nm.endswith(".cc"))
    for needle in needles:
        for word, fname, label, text in texts:
            lines = text.splitlines()
            at = next((i for i, ln in enumerate(lines) if needle in ln), None)
            if at is None:
                continue
            end = at
            if needle.startswith("def "):
                indent = len(lines[at]) - len(lines[at].lstrip())
                for j in range(at + 1, len(lines)):
                    ln = lines[j]
                    if ln.strip() and not ln.lstrip().startswith("#") and len(ln) - len(ln.lstrip()) <= indent:
                        break
                    if ln.strip():
                        end = j
            symbol = needle.removeprefix("def ")
            variant = f", variant='{word}'" if word else ""
            where = (f"lines {at + 1}-{end + 1}" if end > at else f"line {at + 1}")
            beside = "" if fname.startswith("participant_") else " beside the wrapper"
            return (f"# `{symbol}` is in {key}'s {label}\n\n"
                    f"{fname}, {where} of the file as write_participant_contract writes it{beside}. The file "
                    f"is not printed in this reply: write_participant_contract(solver='{key}', path=<the side's "
                    f"folder>/participant_<side>.py{variant}) writes it whole, comments kept, and prepare_coupling "
                    f"writes it for each side it is served for; read {where} there. That call's reply maps each hole and "
                    f"carries {key}'s measured facts and traps.\n")
    return ""


def coupling_knowledge(solver: str = "", signal: str = "") -> str:
    """knowledge(topic='coupling', solver=..., signal=...) — the core payload,
    one backend's participant script, or the failure entries matching a symptom.

    `signal` is checked FIRST and on its own: someone arriving with a broken run
    wants the two entries that explain it, not 40 kB with them somewhere inside.
    """
    sig = (signal or "").strip()
    if sig.lower().startswith("participant"):
        return coupling_participant(solver, sig)
    if sig and solver:
      import re

      key = _ALIAS_CANON.get(solver.strip().lower())
      symbols = re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", sig)
      needles = [f"def {symbol}" for symbol in symbols] + symbols
      # A SYMBOL OF A CONTRACT IS ANSWERED WITH ITS FILE AND ITS LINES (decision D4: code is delivered as files).
      # Searched in the texts the writer puts on disk, so the lines are the file's and an elided solve is never
      # searched.
      found = _symbol_in_contracts(key, needles) if key in _BACKEND_ORDER else None
      if found:
        return found
    if sig:
        hits = coupling_signal_search(sig)
        if hits:
            body = "\n\n".join(f"* {h}" for h in hits)
            return (f"# Coupling failure entries matching {sig!r}\n\n{body}\n\n"
                    f"---\nThese are the coupling failure modes whose symptom "
                    f"matches what you described. The full contract, the "
                    f"relaxation guidance and the whole failure table are in "
                    f"`knowledge(topic='coupling')`; a backend's participant "
                    f"contract is the file write_participant_contract(solver='<name>', "
                    f"path=...) writes, and `knowledge(topic='coupling', "
                    f"solver='<name>')` names it with that backend's traps.")
        # Deliberately NOT followed by the whole core payload. Returning 40 kB
        # on a miss makes a failed search indistinguishable from a hit for
        # anything that only checks whether some word came back — which is
        # exactly how a fixture asserting on this went green against a mutant
        # that searched for nonsense.
        return (f"# No coupling failure entry matches {sig!r}\n\n"
                f"Nothing in the coupling failure table matches that symptom. "
                f"Try describing it differently — what the RESULT looked like "
                f"rather than what you think caused it. The whole table is "
                f"section 7 of `knowledge(topic='coupling')`.")
    key = (solver or "").strip().lower()
    if not key:
        return coupling_core()
    fn = _BACKENDS.get(key)
    if fn is None:
        known = ", ".join(sorted(set(_ALIAS_CANON.get(k, k)
                                      for k in _BACKENDS)))
        return (f"# No coupling participant pattern for solver='{solver}'\n\n"
                f"That name is not one openPASO ships a participant script for. "
                f"The ones it does: {known}.\n"
                f"The general contract below applies to EVERY backend, so you "
                f"can still write a participant for '{solver}' from it — the "
                f"driver needs only a command that reads imports.json and "
                f"writes exports.json.\n\n" + coupling_core())
    return fn()


# ══════════════════════════════════════════════════════════════════════════
# preCICE — served by knowledge(topic='precice', solver=...)
# ══════════════════════════════════════════════════════════════════════════

_PRECICE_CORE = '''\
# preCICE coupling with openPASO — `couple_precice`

## 0. WHEN TO USE IT INSTEAD OF `couple`

`couple` is a file handshake: openPASO starts your solver once per iteration and
moves JSON between the runs. It needs nothing from the solver but a script.

`couple_precice` is the library path: both codes run CONCURRENTLY, stay alive
for the whole simulation, and exchange data through preCICE at every time
window. Use it when you need
  * a transient coupling where restarting the solver each iteration is absurd,
  * implicit sub-iteration inside each time window (true Gauss-Seidel), or
  * preCICE's mesh mapping between genuinely non-matching surfaces.
It costs: every participant must be able to `import precice` (or link
libprecice) IN ITS OWN INTERPRETER. That is the gate — a backend whose
interpreter cannot import precice cannot use this path at all, no matter what
physics it solves.

## 1. WHAT YOU SUPPLY vs WHAT openPASO GENERATES

You supply, as JSON strings:

    participants = [{"name":  "Left",              # preCICE participant name
                     "mesh":  "Left-Mesh",         # the mesh IT provides
                     "writes":["Temperature"],     # data names it writes
                     "reads": ["Heat-Flux"],       # data names it reads
                     "command":["<interpreter>","participant_left.py"]}, ...]
    data      = [{"name":"Temperature","type":"scalar"},
                 {"name":"Heat-Flux","type":"scalar"}]      # or "vector"
    exchanges = [{"data":"Temperature","from":"Left","to":"Right"},
                 {"data":"Heat-Flux",  "from":"Right","to":"Left"}]
    work_dir  = "/abs/path"        scheme = "serial-explicit" | "serial-implicit"
                                            | "parallel-explicit" | "parallel-implicit"
    dimensions = 2                 max_time = 10.0        time_window = 1.0

openPASO writes `work_dir/precice-config.xml` for you, containing:
  * one `<data:scalar|vector>` per entry in `data`;
  * one `<mesh>` per participant, listing every data name it writes or reads;
  * one `<participant>` per participant, with `<provide-mesh>`, a
    `<receive-mesh from=...>` for every partner whose data it reads,
    `<write-data>` / `<read-data>`, and a **`nearest-neighbor` read mapping**;
  * `<m2n:sockets>` for each exchanging pair, `exchange-directory="."`;
  * the `<coupling-scheme:...>` with `<time-window-size>`, `<max-time>`,
    `<participants first=... second=...>` and one `<exchange>` per entry.

For an IMPLICIT scheme it additionally emits:
  * `<max-iterations value="20" />`        — argument `max_iterations`
  * `<relative-convergence-measure limit="1e-6" />` on the exchanged data
                                           — argument `convergence_tol`
  * `<acceleration:IQN-ILS>` (preCICE's interface quasi-Newton, the Anderson
    family couple() runs) with `<initial-relaxation value="0.5" />`
                                           — argument `relaxation`
    and `<max-used-iterations value="5" />` — argument `window`; written out
    with it: `<time-windows-reused value="0" />`, `<filter type="QR2"
    limit="1e-2" />` and `<preconditioner type="residual-sum" />`
and the read mapping takes `mapping` (`nearest-neighbor` |
`nearest-projection`). Those five ARE forwarded. Checked by generating a config with non-default values and reading them
back out of the XML.

What is still NOT reachable through the tool: a different acceleration TYPE and
an `rbf` mapping. `generate_precice_config` takes both — `acceleration={"type":
"aitken"|"IQN-ILS", "data": ..., "mesh": ...}` and `mapping="rbf"` — and
`couple_precice` passes neither. For those, or for anything
`<coupling-scheme:multi>` needs, call `generate_precice_config` yourself and
launch the participants yourself.

HARD LIMITS OF THE GENERATED CONFIG, know them before you design the coupling:
  * EXACTLY TWO PARTICIPANTS. `<participants first= second= >` names only the
    first two. A third participant is emitted into the XML and then REJECTED by
    preCICE — every process dies with `Participant "X" is not configured for
    coupling scheme`. A real N-way coupling needs `<coupling-scheme:multi>`,
    which this tool does not generate.
  * FOR `serial-implicit`, `exchanges[0]` MUST BE THE FIELD WRITTEN BY THE
    SECOND PARTICIPANT. openPASO silently makes `exchanges[0]` both the
    convergence measure and the acceleration datum, and preCICE only allows
    second-to-first data there: get the order wrong and both sides abort with
    `only data exchanged from the second to the first participant can be used
    for acceleration`.
  * NO EXCHANGE IS MARKED `initialize="true"`, so `requires_initial_data()`
    always returns False and the first participant READS ZERO in the first time
    window. Make your first window one your solver can survive with a zero
    incoming field, or ramp it.
  * MAPPING IS READ-DIRECTION, `consistent`, nearest-neighbor only. There is no
    conservative mapping, so a FLUX or FORCE exchanged across non-matching
    meshes is NOT conserved by the mapping. Exchange intensive quantities where
    you can.
  * every participant runs with `cwd = work_dir` — the SAME directory. Two
    scripts writing the same output filename overwrite each other, and two
    couplings sharing a work_dir clash on the socket files and on
    `precice-config.xml`. One work_dir per coupling run.
  * `converged` in the returned JSON is EXIT CODES plus preCICE's own
    per-window verdict read back from `precice-<name>-iterations.log`. It is
    still not a check on the VALUES: the orchestrator never sees the exchanged
    fields. Read the participant logs, and have each participant print and
    check its own numbers.

## 2. THE PARTICIPANT LOOP — the same skeleton in every code

```python
import precice, numpy as np

p = precice.Participant("<NAME>", "precice-config.xml", 0, 1)   # rank 0 of 1
coords = np.array([[x0, y0], [x1, y1], ...])      # YOUR interface points
vid = p.set_mesh_vertices("<MESH_NAME>", coords)  # same mesh name as in the spec

if p.requires_initial_data():                     # only for *-implicit / initialize
    p.write_data("<MESH_NAME>", "<WRITE_DATA>", vid, initial_outgoing)
p.initialize()

while p.is_coupling_ongoing():
    if p.requires_writing_checkpoint():           # IMPLICIT: save state
        saved = solver.save_state()
    dt = p.get_max_time_step_size()
    incoming = p.read_data("<MESH_NAME>", "<READ_DATA>", vid, dt)
    outgoing = solver.advance(dt, incoming)       # YOUR solve, using `incoming` as a BC
    p.write_data("<MESH_NAME>", "<WRITE_DATA>", vid, outgoing)
    p.advance(dt)
    if p.requires_reading_checkpoint():           # IMPLICIT: redo this window
        solver.restore_state(saved)
p.finalize()
```

CHECKPOINTS ARE MANDATORY FOR IMPLICIT SCHEMES. `serial-implicit` and
`parallel-implicit` sub-iterate each time window. A participant that ignores
`requires_writing_checkpoint()` / `requires_reading_checkpoint()` does NOT hang
— it ABORTS with `The required actions write-iteration-checkpoint are not
fulfilled`, exit code 255, on both sides. For `*-explicit` both calls always
return False, so the same loop is correct there too: write it once, with the
checkpoint calls, always.

## 3. LAUNCH TRAPS — these are what actually goes wrong

  * BOTH PARTICIPANTS MUST RUN AT THE SAME TIME. Each blocks inside
    `initialize()` until the other connects. Starting them one after the other,
    or under a single `mpirun` over both files, hangs until the timeout.
    `couple_precice` starts them concurrently for you; if you launch by hand,
    background the first one.
  * `libprecice` must be loadable, and `LD_LIBRARY_PATH` is NOT optional:
    without it `import precice` fails with
    `libprecice.so.3: cannot open shared object file`. openPASO reads
    `$PRECICE_LIB_DIR` (it has a built-in default) and prepends it for the
    participant processes it launches; set that variable if the library lives
    elsewhere, and use `extra_env` for anything else a participant needs.
  * `pyprecice` must match `libprecice`'s major version. A mismatch shows up as
    an ImportError or an immediate segfault, not as a helpful message.
  * The participant NAME, the MESH name and the DATA names in your script must
    match the spec EXACTLY, character for character. preCICE aborts on a
    mismatch, but only after both sides have connected.
  * A stale `precice-run/` directory in `work_dir` from a killed run makes the
    next run hang on connect. Delete it before re-running.
  * A PARTICIPANT THAT NEVER STARTS MAKES THE OTHER BLOCK FOREVER. preCICE has
    no connect timeout. If one `command` is wrong — bad interpreter, missing
    module — the partner sits in `initialize()` until openPASO's `timeout` fires,
    and because the orchestrator waits on the participants one after another
    the real wall-clock cost is N x timeout. Run each participant's command by
    hand once (it will block at initialize; that is the correct symptom) before
    coupling.
  * `mapping="rbf"` generates INVALID XML — preCICE v3 needs a
    `<basis-function:*>` child that the generator does not emit. And
    `nearest-projection` needs `set_mesh_edges` / `set_mesh_triangles` calls in
    the participant, which the pattern below does not make. Stay on
    nearest-neighbor unless you write the config yourself.
  * preCICE writes its own INFO log to each participant's stdout and openPASO
    returns only a short tail, so your solver's own prints are usually NOT in
    the returned `logs`. Write your diagnostics to a file in `work_dir`.
  * `set_mesh_vertices` expects an (N, dimensions) array. Passing 3-column
    coordinates to a `dimensions=2` config is a shape error at initialize time.

## 4. WHAT preCICE DOES THAT `couple` DOES NOT

  * mesh mapping between non-matching interfaces (nearest-neighbor here;
    nearest-projection and RBF exist in preCICE but the tool does not expose
    them), whereas with `couple` each participant interpolates for itself;
  * implicit sub-iteration WITHIN a time window with Aitken or IQN acceleration
    — genuine Gauss-Seidel, which the `couple` driver's Jacobi loop cannot do;
  * transient couplings without restarting a solver per iteration.
And what `couple` does that preCICE does not: it works with a code that has no
preCICE adapter at all, which on this install is most of them.

## 5. ADAPTER REALITY CHECK

preCICE's own adapter ecosystem (OpenFOAM, CalculiX, SU2, FEniCS via
`fenicsprecice`, deal.II via a community adapter) is separate from whether a
backend can be driven as a plain participant here. What matters for
`couple_precice` is only whether `import precice` works in that backend's
interpreter and whether you can drive that backend's time loop from Python.
Per-backend verdicts: `knowledge(topic='precice', solver='<name>')`.
'''


def precice_knowledge(solver: str = "") -> str:
    """knowledge(topic='precice', solver=...) — core payload, or one backend.

    The `solver` argument used to be accepted and dropped, so every backend got
    byte-identical output while `couple_precice`'s docstring promised
    "Each backend's preCICE participant pattern is available via
    knowledge(topic='precice', solver=...)".
    """
    key = (solver or "").strip().lower()
    canon = _ALIAS_CANON.get(key, key)
    if not canon:
        return _PRECICE_CORE
    entry = _PRECICE_BY_BACKEND.get(canon)
    if entry is None:
        known = ", ".join(_BACKEND_ORDER)
        return (f"# preCICE on solver='{solver}'\n\nNo per-backend preCICE note "
                f"for that name. Backends covered: {known}.\n\n" + _PRECICE_CORE)
    return (f"# preCICE participant: {entry['title']}\n\n"
            f"**Verdict on this install: {entry['verdict']}**\n\n"
            f"{entry['body']}\n\n---\n\n{_PRECICE_CORE}")


# Per-backend preCICE verdicts, and WHICH FIXTURE ESTABLISHES EACH ONE.
#
# This comment used to say "Every CAN was established by running a real
# two-participant coupling through openPASO's own preCICE orchestrator on this
# install" while only TWO of the seven CANs had one. The other five were
# written from an import check or from nothing: the strong fixture's own
# docstring downgrades NGSolve and DUNE to the import GATE, and deal.II, Kratos
# and SPARTA had no preCICE fixture at all — the shipped deal.II participant is
# a `couple` file-handshake wrapper and neither it nor its CMakeLists mentioned
# preCICE, so a reader greping for a preCICE-linked participant found nothing
# and the boldest sentence in the file was the false one.
#
# Every verdict below now NAMES the fixture that establishes it, so the claim
# is checkable rather than merely asserted:
#
#   scikit-fem, FEniCSx
#       scripts/tier2_fixtures/coupling/precice_can_verdicts_proven_by_a_real_run
#   NGSolve, DUNE-fem, deal.II, Kratos
#       scripts/tier2_fixtures/coupling/precice_can_verdicts_for_the_other_four
#   SPARTA
#       scripts/tier2_fixtures/coupling/sparta_precice_load_order_and_coupled_run
#
# Each of those runs a REAL two-participant coupling through the registered
# `couple_precice` tool and checks the EXCHANGED FIELDS — against a closed form
# for the seven FEM pairs, against SPARTA run standalone at the same wall
# temperature for the DSMC one. None of them accepts `converged` as evidence.
#
# Every CANNOT (4C, FEBio) was established by looking for a preCICE entry point
# in the installed code and not finding one — that is a weaker kind of evidence
# than a run, and it is labelled as such in those two entries.
_PRECICE_BY_BACKEND = {
    "fenics": {
        "title": "FEniCSx (dolfinx)",
        "verdict": ("CAN — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_proven_by_a_real_run)"),
        "body": '''\
`import precice` works in the same interpreter as `dolfinx`, and a FEniCSx
participant was coupled to a second code through `couple_precice` end to end:
FEniCSx on the Neumann side against a scikit-fem Dirichlet side, non-matching
interface meshes, serial-implicit, interface temperature and flux checked
against a closed form.

  * You do NOT need `fenicsprecice`. The raw `precice` bindings are enough and
    are what was proven here; the adapter is a convenience layer, not a
    requirement.
  * `LD_LIBRARY_PATH` must include the preCICE lib directory for THIS
    interpreter too — pass it through `extra_env` if you launch by hand.
  * Interface vertices: use `V.tabulate_dof_coordinates()` rows on the
    interface, take the first `dimensions` columns, and keep that order fixed
    for the whole run — preCICE indexes by the vertex ids `set_mesh_vertices`
    returned.
  * Applying the incoming field: fill a `fem.Function` at the interface DOFs
    and use the two-argument `fem.dirichletbc(function, dofs)`; for a Neumann
    datum use `meshtags` plus a subdomain `ds` measure, never bare `ufl.ds`.
  * Getting the outgoing flux: L2-project `-K*grad(T)[n]` and read it at the
    interface DOFs, or use the residual/reaction of the constrained system.
    Do not finite-difference toward a "neighbouring" node on a triangle mesh.
  * Run one MPI rank per participant unless you have configured preCICE for
    parallel participants.''',
    },
    "ngsolve": {
        "title": "NGSolve",
        "verdict": ("CAN — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_for_the_other_four)"),
        "body": '''\
`import precice` works in the interpreter that carries NGSolve, and an NGSolve
participant was coupled to a second code end to end: NGSolve on the Neumann
side against a scikit-fem Dirichlet side, non-matching interface meshes,
serial-implicit, interface temperature and flux checked against a closed form.
NGSolve shares the openPASO venv with scikit-fem here, so that pair is one
interpreter — the coupling is real, but it is not what proves preCICE spans
separate environments; the FEniCSx, DUNE and Kratos pairs are.

TWO NGSolve-SPECIFIC SILENT-WRONG TRAPS, both found by running, and both
avoided in the participant that fixture couples:
  * TWO CONSECUTIVE `gfu.Set(value, definedon=mesh.Boundaries(...))` CALLS
    CANCEL EACH OTHER. The second `Set` zeroes what the first wrote outside its
    own region, so a participant that sets an outer Dirichlet value and then an
    interface value ends up with one of them gone — and the run completes with
    a plausible, wrong answer. Put every Dirichlet value into ONE
    `mesh.BoundaryCF({...})` and `Set` once.
  * `Integrate(grad(gfu)[0], mesh, definedon=mesh.Boundaries("..."))` RETURNS
    EXACTLY 0.0. An H1 GridFunction's gradient has no boundary trace, so this
    silently reports zero flux. Use the reaction/residual method instead: form
    `a.mat * gfu.vec - f.vec` and sum it over the boundary DOFs.
  * Applying an incoming flux is a `LinearForm` term `g * v * ds("interface")`,
    with `g` a `CoefficientFunction`; build it by fitting or interpolating the
    incoming samples, since preCICE hands you values at YOUR vertices.
    "interface" must be a boundary name your mesh carries: a `ds()` over a
    name it does not carry integrates over nothing, with no error.''',
    },
    "skfem": {
        "title": "scikit-fem",
        "verdict": ("CAN — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_proven_by_a_real_run, and "
                    "as the partner in precice_can_verdicts_for_the_other_four)"),
        "body": '''\
`import precice` works in the interpreter that carries scikit-fem, and a
scikit-fem participant was coupled to a second code end to end — in BOTH roles,
Dirichlet and Neumann, and against four different partner codes. It is the
lightest participant of all of them: pure Python, no compilation, no JIT, which
is why it is the standing partner the other backends' couplings are checked
against.

  * Interface vertices come straight out of `mesh.p` — plain numpy, so keeping
    a fixed order is trivial. Slice to the first `dimensions` columns.
  * Applying the incoming value: `skfem.condense(K, f, x=x, D=dirichlet_dofs)`
    with the incoming values written into `x` at those DOFs.
  * Applying an incoming flux: assemble a `LinearForm` over the interface
    `FacetBasis` with the incoming density as the load.
  * Getting the outgoing flux: the residual `K @ x - f` restricted to the
    constrained interface DOFs is the consistent nodal flux, which is both
    easier and more accurate than differentiating the solution.''',
    },
    "dune": {
        "title": "DUNE-fem",
        "verdict": ("CAN — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_for_the_other_four)"),
        "body": '''\
A DUNE-fem participant was coupled end to end: DUNE on the Neumann side, in its
own conda environment, against a scikit-fem Dirichlet side in the openPASO venv,
non-matching interface meshes, serial-implicit, interface temperature and flux
checked against a closed form. Two install-level facts decide whether it works
at all:

  * `precice` and `dune.fem` must be importable in ONE interpreter. If DUNE
    lives in its own conda environment without `pyprecice`, you do not have to
    install anything into it: put the site-packages of the interpreter that HAS
    `pyprecice` on `PYTHONPATH` and the preCICE lib on `LD_LIBRARY_PATH`, and
    the DUNE interpreter imports both. Verify with a one-line
    `python -c "import precice, dune.fem"` BEFORE coupling — a failed import
    leaves the partner blocking in `initialize()` with no error.
    That whole-site-packages form needs THE SAME PYTHON VERSION (major.minor) in
    both interpreters: pyprecice's compiled module, cyprecice, loads only in the
    Python it was built for. Measured on this host: the openPASO
    venv's pyprecice is built for Python 3.12; the DUNE interpreter openPASO
    resolves runs 3.13 and stops on "No module named 'cyprecice'", while a DUNE
    environment on 3.12 imports both. Where the versions match it works because
    the DUNE environment has no package the openPASO venv would shadow badly. It is
    not universal: see the Kratos entry, where the same recipe shadows the good
    install and has to be narrowed to a directory of symlinks.
  * DUNE-fem JIT-COMPILES EACH DISTINCT SCHEME. Measured on a cold cache here
    that is MINUTES, not about a minute — the two
    schemes of a Dirichlet-Neumann heat participant took about seven. Build and
    COMPILE the scheme ONCE, BEFORE `precice.Participant(...)` — a throw-away
    `scheme.solve(...)` is what actually triggers the compile, so constructing
    the scheme is not enough — or the partner blocks on connect while you wait.
    Make the coupled boundary datum a `dune.ufl.Constant` (or a discrete
    function) and MUTATE it each window instead of rebuilding the scheme, or
    you pay that compile on every coupling iteration.''',
    },
    "dealii": {
        "title": "deal.II",
        "verdict": ("CAN, as a C++ participant — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_for_the_other_four)"),
        "body": '''\
deal.II has no Python API, so the participant is a compiled C++ executable that
links `libprecice` directly. Such a program was built here and coupled to a
scikit-fem Python participant end to end, non-matching interface meshes,
serial-implicit, interface temperature and flux checked against a closed form.
No solver is served for it: the program is yours to write. Its finite element
part can start from the `couple` participant's served program scaffold
(write_participant_contract(solver='dealii', path=...) writes it beside its wrapper:
the mesh, assembly, boundary data and solve are holes you fill; the consistent flux
recovery is served),
with the file exchange replaced by the preCICE calls below.

  * Build through CMake with `DEAL_II_SETUP_TARGET` and add
    `target_include_directories(<target> PRIVATE <precice>/include)` plus
    `target_link_libraries(<target> <path-to>/libprecice.so)`. A hand-rolled
    `g++ -I<dealii>/include` does NOT work — it fails on deal.II's own bundled
    headers — and the preCICE flags must go ON TOP of `deal_ii_setup_target`,
    not instead of it.
  * Guard the target on `find_library(precice)`. A hard `find_package` breaks
    the `couple` participant's build on an install with no preCICE, which is
    most of them.
  * `ldd <exe> | grep libprecice` is the one-line check that the thing you
    built is actually a preCICE participant. Nothing else in the tree tells you
    — a deal.II wrapper driven by the file-handshake `couple` driver looks
    identical from the outside and links no preCICE at all.
  * `DEAL_II_DIR` must point at the BUILD/INSTALL tree that contains
    `lib/cmake/deal.II/deal.IIConfig.cmake`. Pointing it at the source
    checkout silently falls back to whatever system deal.II exists, which is
    usually a different, older version.
  * At run time the executable needs the preCICE lib directory on
    `LD_LIBRARY_PATH`; pass it via `extra_env`.
  * The C++ API mirrors the Python one: `precice::Participant`,
    `setMeshVertices`, `readData`, `writeData`, `advance`,
    `requiresWritingCheckpoint` / `requiresReadingCheckpoint`.
  * Community deal.II preCICE adapters exist upstream, but none is needed for
    this: linking the library directly is what was proven here.''',
    },
    "kratos": {
        "title": "Kratos Multiphysics",
        "verdict": ("CAN — proven by a real coupled run "
                    "(fixture: precice_can_verdicts_for_the_other_four), with "
                    "a caveat about WHICH Kratos"),
        "body": '''\
A Kratos participant was coupled to a second code end to end: Kratos on the
Neumann side, in its own interpreter, against a scikit-fem Dirichlet side in
the openPASO venv, non-matching interface meshes, serial-implicit, interface
temperature and flux checked against a closed form. The install is the hard
part, and it is harder than for any other backend here:

  * A Kratos wheel can import cleanly on one host and be unusable on another —
    one on this class of host fails at import with a `GLIBC` version error from
    its bundled shared objects. If that happens, use a Kratos built from source
    and set BOTH `PYTHONPATH` to the install root and `LD_LIBRARY_PATH` to its
    `libs` directory, via `extra_env`.
  * THE PYTHONPATH RECIPE THAT WORKS FOR DUNE DOES NOT WORK HERE, and it fails
    in two different ways at once. Pointing `PYTHONPATH` at the WHOLE
    site-packages of the interpreter that has `pyprecice`:
      - shadows the good Kratos, because `PYTHONPATH` is searched BEFORE the
        target interpreter's own site-packages, so a broken `KratosMultiphysics`
        sitting in the preCICE interpreter wins and dies at import; and
      - breaks `cyprecice`, which is a compiled extension built against ONE
        numpy ABI — import it next to a different numpy and it fails with
        `numpy.core.multiarray failed to import`.
    What works is a NARROW shim: a directory of symlinks to exactly `precice`,
    `cyprecice` (package and `.so`), `numpy`, `numpy.libs` and `mpi4py`, and
    that directory on `PYTHONPATH`. preCICE then gets the numpy it was built
    against and Kratos keeps everything else of its own.
  * PROBE THE WHOLE GATE, not half of it. `import KratosMultiphysics` alone
    picks the wrong interpreter: this host has a system Python that imports
    Kratos fine and is 3.8, so it cannot load a cp312 `pyprecice` at all — it
    passes a Kratos-only probe and then dies inside the coupling on a numpy
    C-extension error. Probe
    `import precice, KratosMultiphysics, KratosMultiphysics.<App>` in ONE
    command, with the shim already on `PYTHONPATH`.
  * A core-only Kratos has NO `ConvectionDiffusionApplication` and therefore no
    thermal element at all. Check `import KratosMultiphysics.<App>` for every
    application your participant needs BEFORE coupling.
  * On the NEUMANN side the incoming flux density goes on as `FACE_HEAT_FLUX`
    on `ThermalFace2D2N` conditions built along the interface — that is
    ConvectionDiffusion's surface-source route, declared with
    `settings.SetSurfaceSourceVariable(KM.FACE_HEAT_FLUX)`. Setting the nodal
    variable WITHOUT creating the conditions does nothing at all: there is then
    no boundary integral to carry it, and the participant silently solves an
    insulated problem.
  * Kratos drives its own time loop, so the preCICE loop wraps
    `InitializeSolutionStep()` / `SolveSolutionStep()` /
    `FinalizeSolutionStep()`, and the checkpoint save/restore is a copy of the
    solution-step variables on the interface nodes.
  * Kratos also has its own CoSimulation application. That is a different,
    Kratos-internal coupling path; it is not what `couple_precice` drives.''',
    },
    "sparta": {
        "title": "SPARTA (DSMC)",
        "verdict": ("CAN — proven by a real coupled run (fixture: "
                    "sparta_precice_load_order_and_coupled_run); IN-PROCESS "
                    "only with RTLD_DEEPBIND"),
        "body": '''\
A SPARTA DSMC participant was coupled to a solid conduction participant end to
end: rarefied argon past a cylinder against a lumped thermal shell, ten time
windows, serial-explicit, and the coupled wall temperature checked against
SPARTA run STANDALONE at uniform wall temperatures bracketing it.

RUN SPARTA AS A SUBPROCESS. That is what the coupled run does and what the
shipped participant does: one `spa_serial -in <deck>` invocation per time
window, with the wall temperature written into the deck's
`custom surf ... file` and the flux read back out of a surf dump. Two separate
reasons, and neither goes away:

  * the SPARTA Python library exposes `command` / `extract_global` /
    `extract_compute` / `extract_variable` and NO per-surf scatter, so an
    in-process participant can exchange a SCALAR and nothing more, while the
    deck carries a per-element field;
  * in-process, SPARTA and preCICE fight over MPI symbols — see below.

IF YOU DRIVE IT IN PROCESS ANYWAY, there is exactly one load order that works.
All four were run:

  * `import precice` first, then the stock `sparta.py` wrapper — SEGFAULT.
    `libsparta.so` DEFINES ITS OWN `MPI_*` STUB SYMBOLS and links no real MPI;
    `import precice` pulls a real MPI into the global symbol namespace, SPARTA's
    stub calls are interposed by it, and SPARTA dies inside `PMPI_Type_size`
    with MPI never initialised.
  * `from mpi4py import MPI` first, then preCICE, then SPARTA — SEGFAULT, same
    frame. It does not help.
  * SPARTA first through the stock wrapper (which uses `RTLD_GLOBAL`) — fails
    the other way: `import precice` then dies with
    `ImportError: libmpi.so.12: cannot open shared object file`.
  * THE ONE THAT WORKS: load SPARTA's library yourself with deep binding and
    LOCAL visibility, so its own symbols win inside it and preCICE's inside
    preCICE:

```python
import ctypes, os
mode = os.RTLD_NOW | os.RTLD_LOCAL | os.RTLD_DEEPBIND
lib = ctypes.CDLL("<path to>/libsparta.so", mode=mode)
import precice                       # only now
```

  * SPARTA is a Monte-Carlo code. Its interface output carries statistical
    noise, so an IMPLICIT scheme's convergence measure may never be met even
    though the physics is fine. An explicit scheme with enough sampling per
    window is the honest choice; if you use implicit, set the tolerance above
    the sampling noise and say so. `couple_precice` reports an explicit scheme
    as UNMEASURED rather than converged, which is the right verdict here — so
    judge a DSMC coupling on its fixed point against standalone runs at the
    same wall temperature, not on anything the orchestrator returns.
  * USE A NEW SEED EACH WINDOW. With a fixed seed the run is bit-reproducible
    and a fixed-point iteration can look converged when only the RNG is
    repeating.
  * A SPARTA surface can take a prescribed TEMPERATURE
    (`surf_collide ... diffuse`) but there is NO surface-collision style that
    accepts a prescribed heat flux, so treat SPARTA as a Dirichlet-side
    participant. A flux can only be imposed indirectly, by converting it to a
    radiating-equilibrium temperature through `fix surf/temp` — see
    `knowledge(topic='coupling', solver='sparta')` for the route and its
    caveats.''',
    },
    "fourc": {
        "title": "4C Multiphysics",
        "verdict": ("CANNOT — 4C has no preCICE entry point (established by "
                    "ABSENCE, not by a run: fixture "
                    "precice_absent_in_fourc_and_febio)"),
        "body": '''\
There is no preCICE support in 4C. Searching the installed 4C source tree for
`precice` returns nothing, the built binary contains no preCICE symbols, and it
links no preCICE library. This is not a configuration problem you can fix from
the outside: adding preCICE to 4C means writing and building an adapter into
4C's own source.

Note what kind of evidence that is. A CAN here is backed by a coupling that
RAN; this CANNOT is backed by not finding an entry point, which is weaker and
is why it is worded as absence.

USE `couple` INSTEAD. 4C works well as a participant in openPASO's file-handshake
driver — it has been run there on BOTH the Dirichlet and the Neumann side of a
cross-code coupling. write_participant_contract(solver='fourc', path=...) writes
its participant contract, and `knowledge(topic='coupling', solver='fourc')` names it
with 4C's traps.''',
    },
    "febio": {
        "title": "FEBio",
        "verdict": ("CANNOT (as installed) — no preCICE in the binary, no "
                    "Python API (established by ABSENCE, not by a run: "
                    "fixture precice_absent_in_fourc_and_febio)"),
        "body": '''\
The installed FEBio binary contains no preCICE symbols and FEBio ships no
Python module, so there is nothing to call `precice` from. FEBio runs an XML
deck to completion and exits; it does not expose a time loop.

A preCICE-enabled FEBio would have to be a compiled FEBio plugin using FEBio's
own callback interface. That is a real route, but nothing of the kind is built
here, so this is UNVERIFIED, not supported.

USE `couple` INSTEAD. FEBio participates fine in openPASO's file-handshake driver
as an XML-writing / log-parsing wrapper. Call
`knowledge(topic='coupling', solver='febio')`.''',
    },
}


def _febio() -> str:
    return _payload(
        "FEBio",
        "**Either side — but NOT for heat.** FEBio 4 has no heat module "
        "(FEBioHeat was removed upstream and survives only as a plugin), so a "
        "conduction participant is impossible here. The shipped script solves "
        "the exact linear analogue instead: a uniaxial-strain elastic bar, "
        "where displacement plays the role of temperature and the P-wave "
        "modulus the role of conductivity. Both roles were run as a real "
        "FEBio-to-FEBio coupling on this install, with non-matching meshes, "
        "and converged.",
        "febio", _launch_py(_interp_wrapper("FEBio", "FEBIO"),
                            _step2_block(_RIGHT_BLOCK_FEBIO,
                                         "the shipped settings of the ELASTIC bar")),
        '''\
* NO SCRIPTING API. FEBio is XML-in, plot/log-out. A participant is therefore a
  wrapper: write a complete `.feb` deck with the imported data baked in, run
  `febio4 -i deck.feb`, parse the ASCII logfile, write exports.json.
* AN UNKNOWN `<Module type>` SEGFAULTS — it does not produce an error message.
  FEBio 4's registered modules are solid, biphasic, solute, multiphasic, fluid,
  fluid-FSI, fluid-solutes, multiphasic-FSI, thermo-fluid and polar fluid. A
  deck asking for a heat module dies with SIGSEGV while reading the file, which
  looks exactly like a corrupted deck.
* PER-POINT interface data is possible and is the whole reason this works:
  - a prescribed field is `<MeshData><NodeData name="..." node_set="...">` plus
    `<bc type="prescribed displacement" node_set="..."><dof>x</dof><value lc="1"
    type="map">...</value><relative>0</relative></bc>`, ONE bc per dof (`<x_dof>`
    belongs to `zero displacement` only; measured on 4.12);
  - a prescribed traction is `<MeshData><SurfaceData data_type="vec3">` plus
    `<surface_load type="traction"><traction type="map">...`.
  In BOTH, `lid` is the 1-based index INTO THAT SET, not the node or face id.
  Getting that wrong silently applies the right numbers to the wrong places.
* Do not build XML numbers with `repr()` or an f-string `!r`: a numpy 2 scalar
  stringifies as `np.float64(0.0)` and FEBio rejects the deck.
* `febio4` has NO `-h`/`--help` flag; passing one is a fatal error. The real
  options are `-i -o -r -s -d -p -g1 -g2 -config -noconfig -import -noappend
  -nosplash -silent`.
* Check for `N O R M A L   T E R M I N A T I O N` in stdout before trusting the
  logfile — FEBio can exit 0 after writing a partial log.
* The elastic analogue of the flux convention: export
  `q_out = -(sigma . n_own)_x`, so the two sides carry opposite signs, and the
  Neumann side applies the partner's number unchanged as a traction.''')


def _sparta() -> str:
    return _payload(
        "SPARTA (DSMC)",
        "**DIRICHLET-TYPE IN PRACTICE.** SPARTA imports a wall TEMPERATURE and "
        "exports the energy flux "
        "the gas deposits, which is exactly the Dirichlet role. There is NO "
        "native flux boundary condition: of the nine `surf_collide` styles "
        "(`adiabatic`, `cll`, `diffuse`, `impulsive`, `piston`, `specular`, "
        "`td`, `transparent`, `vanish`) the four that take a thermal datum — "
        "`diffuse`, `cll`, `td`, `impulsive` — all take a TEMPERATURE, and none "
        "accepts a prescribed heat flux.\n\n"
        "A flux CAN still be imposed INDIRECTLY, and it is worth knowing the "
        "route exists before you conclude the coupling is impossible. "
        "`fix surf/temp` converts a per-surface energy flux into a per-surface "
        "temperature through the gray-body Stefan-Boltzmann law "
        "`q = sigma*emisurf*T^4`, i.e. `T = (q/(sigma*emisurf))^(1/4)`, and it "
        "takes that flux from ANY per-surf compute or fix — SPARTA's own doc "
        "says \"SPARTA does not check that the specified compute/fix calculates "
        "an energy flux\". So an IMPORTED flux reaches it: write the partner's "
        "flux to a file, load it with `custom surf ... file` into a custom "
        "per-surf vector, wrap that vector in `fix ave/surf s_<name>` (which "
        "sets `per_surf_flag`), and hand that fix to `fix surf/temp`.\n\n"
        "READ THE CAVEAT BEFORE USING IT. That is NOT a Neumann condition. It "
        "prescribes the temperature that would RADIATE the imported flux, so it "
        "constrains the wall temperature, not the gas-side flux, and it drags in "
        "an emissivity that has nothing to do with your coupling. The flux "
        "SPARTA then reports is free to differ from the one you imposed; making "
        "the two agree is a feedback loop you have to close yourself, and it is "
        "NOT what the shipped script does. This route was established by reading "
        "the SPARTA source and docs on this install and has NOT been run here — "
        "treat it as available, not as proven. The shipped script and everything "
        "below are the Dirichlet role.\n\n"
        "A full coupling to a thermal "
        "shell was run on this install: the physics agreed across the interface "
        "and the interface energy balance closed. With a plain `tol` it still "
        "reported FAILURE, because the residual cannot fall below the "
        "Monte-Carlo sampling noise; with `noise_replicates` set it converges "
        "against the measured floor and reports that floor. Read the "
        "stochasticity note below before using it.",
        "sparta", _launch_py(_interp_wrapper(
            "SPARTA", "SPARTA",
            extra="\n   List the surf / species / vss files in the participant's\n"
                  "   `data_files` (absolute paths). `couple` stages them into\n"
                  "   `work_dir` before the first iteration and fails loudly on a\n"
                  "   missing one, instead of SPARTA dying on 'Cannot open ...'."),
            _STEP2_SPARTA),
        '''\
* STOCHASTICITY IS THE HEADLINE, AND `couple` HAS A SWITCH FOR IT. DSMC output
  is a Monte-Carlo estimate. Its sampling noise does NOT shrink as the coupling
  iterates, so the driver's relative residual has a FLOOR at the noise level and
  a `tol` below that floor can never be met — the run ends as "did not
  converge", which is honest and useless.
  PASS `noise_replicates=5` (a setting of yours, 2 or more: the floor is the
  largest of the replicate residuals, and the more replicates, the less often an
  iterate's noise exceeds it). The driver then runs each participant that many
  times on the same imports, MEASURES the residual across independent
  replicates, and judges convergence against max(tol, that floor)
  over a block mean. It returns `noise_floor`; every tolerance you or anyone
  else later applies to the result must be at least that. Do NOT guess a `tol`
  "above the noise" instead — a guessed threshold is a number you cannot defend
  and it is the same act as tuning until it passes. Section 4a of
  `knowledge(topic='coupling')` has the details and the limits.
  SET `SEED_MODE = "vary"` FIRST. With a FIXED seed the runs are
  bit-reproducible, the measured floor comes out exactly zero, and an apparently
  converging residual is possible even when the physics has not settled — that
  is more dangerous than the noise, not less. `noise_notes` in the result says
  so when the floor measures zero.
* THE DATA FILES MUST BE IN `work_dir`, where SPARTA opens them. `couple` copies
  every file listed in a participant's `data_files` (absolute paths) into its
  `work_dir` before the first iteration, and stops before any iteration when one
  is missing; it does not read the deck for file names. A file in neither place
  dies inside SPARTA with `Cannot open species file ...`.
* PER-ELEMENT interface data goes in through a custom surf attribute:
  `custom surf create tsurf float 0 file tsurf.in 1 tsurf` and then
  `surf_collide 1 diffuse s_tsurf 1.0`. That is the only route to a spatially
  varying wall temperature.
* Reading the flux back: `compute ... surf all all etot` +
  `fix ... ave/surf ...` + a surf `dump`. THE DUMP MUST REFERENCE `f_1`, NOT
  `f_1[1]` — a `fix ave/surf` with a single input column is a per-surf VECTOR
  and the bracketed form aborts with `Dump surf fix does not compute per-surf
  array`.
* `read_surf` and `read_grid` files of the same name are DIFFERENT geometries.
  Staging the wrong one is accepted and gives a wrong answer.
* If you also want SPARTA under preCICE, its shared library needs
  `RTLD_DEEPBIND` or it segfaults against preCICE's MPI — see
  `knowledge(topic='precice', solver='sparta')`.''')


def _kratos() -> str:
    return _payload(
        "Kratos Multiphysics",
        "**Either side — but NOT in openPASO's own interpreter on this install.** "
        "Kratos is not importable where openPASO runs here, so its participant was "
        "proven in a separate Kratos install: both the Dirichlet and the "
        "Neumann role were run against FEniCSx and both converged with "
        "non-matching interface meshes. The contract below is the DIRICHLET side; "
        "the NEUMANN-side contract follows further down under THE "
        "NEUMANN-SIDE PARTICIPANT, and the trap that decides that role is "
        "listed under the traps.",
        "kratos", _launch_py(step2=_STEP2_KRATOS),
        '''\
* CHECK THE INSTALL FIRST, IT IS THE USUAL FAILURE. `import KratosMultiphysics`
  can fail at import with a GLIBC version error from the bundled shared
  objects even though the package installed cleanly. If that happens, use a
  Kratos built from source and point `PYTHONPATH` at its install root and
  `LD_LIBRARY_PATH` at its `libs` directory.
* A CORE-ONLY KRATOS HAS NO THERMAL ELEMENT.
  `import KratosMultiphysics.ConvectionDiffusionApplication` must succeed
  before a conduction participant can work at all. Test that one line by hand
  before writing anything else.
* The thermal problem is configured through a `ConvectionDiffusionSettings`
  object placed in `mp.ProcessInfo[CONVECTION_DIFFUSION_SETTINGS]`, with
  `SetUnknownVariable(TEMPERATURE)`, `SetDiffusionVariable(CONDUCTIVITY)`,
  `SetVolumeSourceVariable(HEAT_FLUX)` and
  `SetSurfaceSourceVariable(FACE_HEAT_FLUX)`. Every one of those variables must
  also be added with `AddNodalSolutionStepVariable` BEFORE the nodes are
  created, or they silently do not exist on the nodes.
* DIRICHLET SIDE (this script): write the imported temperature into each
  interface node and `node.Fix(TEMPERATURE)`.
  NEUMANN SIDE: do NOT fix the interface nodes; instead set `FACE_HEAT_FLUX` on
  them from the partner's exported `normal_fluxes` AND create one interface
  flux condition per interface edge, corners included (`FluxCondition2D2N`,
  or `ThermalFace2D2N`, through `mp.CreateNewCondition(name, id, [n1, n2],
  props)`; a Q2 edge: `FluxCondition2D3N` on [n1, n2, midpoint] -- by NAME
  through the factory, never as a Python attribute). A
  nodal FACE_HEAT_FLUX is only ever integrated BY a condition: with none,
  Kratos runs, converges, exits 0 and returns exactly the no-flux field
  (measured on one mesh: with the flux on the nodes and no condition the
  field is identical to the zero-flux run's; with the conditions it is not). Check it in one step: solve once with the imported flux
  zeroed and once with it real; if the two fields match, the load never
  arrived. Everything else, the mesh, the material and the export, is
  unchanged.
* Kratos also ships a CoSimulation application. That is Kratos's own internal
  multi-physics coupling, unrelated to `couple`; do not mix the two.
* If a participant needs a `params.json` or any other file, stage it into
  `work_dir` yourself — `couple` copies nothing.''')


# Registered after their definitions (the dispatch table is declared earlier so
# that it sits next to the alias map it mirrors).
_BACKENDS.update({"febio": _febio, "sparta": _sparta, "kratos": _kratos})


def _dune() -> str:
    return _payload(
        "DUNE-fem",
        "**Either side, in either subdomain.** All four role/position "
        "combinations were run as real couplings on this install — against "
        "FEniCSx and against deal.II, with non-matching interface meshes — and "
        "all converged.",
        "dune", _launch_py(),
        '''\
* JIT COMPILATION IS THE THING THAT WILL BITE YOU. DUNE-fem compiles each
  distinct UFL form on first use, and a cold cache can take a minute or more
  per form. The participant runs as a FRESH PROCESS every coupling iteration,
  so if the FORM TEXT changes with the imported data you pay that compile on
  every iteration and the coupling appears to hang.
  THE RULE: keep the form structurally CONSTANT. Put the imported interface
  data into a discrete function's dof vector (`gfun.as_numpy[...] = ...`) or a
  `dune.ufl.Constant`, never into the form's text. Then only the first
  iteration is slow.
* `0 * v * dx` FOLDS TO A DOMAINLESS UFL ZERO and fails with "integral is
  missing an integration domain". Wrap a zero source in
  `dune.ufl.Constant(0.0)` rather than writing the literal.
* THERE IS NO `tabulate_dof_coordinates`. Get the dof-to-coordinate map by
  interpolating the coordinate functions into the same space and reading
  `.as_numpy` — `space.interpolate(x[0]).as_numpy` gives the x of every dof, in
  dof order.
* `structuredGrid` CARRIES NO BOUNDARY IDS. Select the outer and interface
  boundaries with a coordinate predicate,
  `conditional(lt(abs(x[0] - X_IFACE), 1e-8), 1, 0)`, and use the same
  indicator both for the Dirichlet BC and to MASK the Neumann `ds` term. An
  unmasked `ds` puts the interface flux on the whole boundary.
* The default `galerkin(..., solver="cg")` projection used to recover the
  interface flux runs at a loose linear tolerance, so the exported flux carries
  small solver noise. It is far below a 1e-8 coupling tolerance but it is not
  machine precision; tighten the scheme's linear-solver parameters before
  asking for a much tighter coupling tolerance.
* DUNE usually lives in its own conda environment. Use the interpreter
  `discover(query='list')` reports for it, not openPASO's own.

* THE DUNE-fem DIRICHLET-SIDE PARTICIPANT SCAFFOLD (config-driven; the element
  config.json declares, degree 1 or 2: P1/P2 triangles or Q1/Q2 quadrilaterals).
  The handshake mapped onto your dofs, the mesh access through the space's own
  dof map, the consistent flux density of that degree and the exports schema
  are served in the scaffold. THE MESH, THE WEAK FORM AND THE SOLVE ARE ELIDED,
  as TWO marked holes: (1) the grid and the Lagrange space of the declared
  degree, leaving `gridView`, `space`, `x`; (2) the form, material, source,
  boundary conditions and solve, leaving `uh` and `F_SRC`. Write them from
  `prepare_simulation(solver='dune', physics='<your physics>')` and the measured
  facts above, and drop them into the marked regions; everything between and
  after the holes is served and measured working (a manufactured solution
  with a reaction term: the exported flux density's largest error 6.6e-2,
  9.4e-3, 1.2e-3 on 3 x 5, 6 x 10, 12 x 20 Q2 quadrilaterals, order 2.8, 2.9;
  on P1 triangles 0.87, 0.14, 0.036, order 2.6, 2.0; a field the Q2 space
  holds, to round-off). Traps the served part encodes: each dof's position
  comes from interpolated coordinate fields and each cell's dofs from the
  space's mapper (never assume dof order equals vertex order), and the two
  interface ENDPOINTS keep the outer Dirichlet value (corner rule; their rows are
  dropped from the flux density, their values the degree-k polynomial through
  the next k + 1 nodes).

```python
"""DUNE-fem as the DIRICHLET side of a partitioned coupling (CG of degree 1 or 2: P1/P2, Q1/Q2).

Reads ./config.json {"level":..,"nx":..,"ny":..,"x0":..,"x1":..,"y0":..,"y1":..,
"k":<one number or the 2 x 2 matrix>,"reaction":<only where the equation has one>,"outer":<the outer data: a number
or an expression for every outer edge, or per edge {"left": .., "bottom": null, ..} with null for a natural edge
-- openPASO checks the delivered field against them, and the equation check cannot:
its test function makes every boundary term vanish>,
"source_expr":"<f(x, y) as a Python expression, e.g.
'-10*x**3*y**3/3 + 16*x**2*y/5 - 2'; '0.0' when there is none>","iface":"left|right|bottom|top",
"element":<the element, e.g. Q2_quad, or "degree": 1|2>}; or "regions" (a union of boxes, k, the source and c per
region) for the box.
The problem's data come from config.json alone: this file holds no value of the problem.
Contract: reads ./imports.json (partner's interface FIELD values at its points),
imposes them as the interface Dirichlet trace, solves -div(k grad u) + c*u = f,
and exports values: [] (the trace is imposed, not owned) plus its OWN consistent
outward flux density at every interface node, with the interface cells it declares.
THE INTERFACE IS DECLARED ONCE, IN config.json ("iface", "interface" or "interface_legs", one whole edge of the
box). NO DECLARATION IS THE n = 1 CASE: one code through this same contract, no imports.json, no exports.json and
no interface file, the outer condition on the whole boundary; field_level<k>.csv and cells_level<k>.json at every
level.

WHAT IS SERVED HERE is the handshake (config + imports + trace mapping), the
consistent flux-recovery FORMULA of the declared degree, and the exports schema.
THE MESH, THE WEAK FORM AND THE SOLVE ARE YOURS to write -- see the banner. Get
the DUNE-fem API and a runnable pattern from prepare_simulation(solver='dune',
physics='<your physics>').
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CFG = json.loads(Path("config.json").read_text())
# A multi-level coupling call hands this level's keys in the environment
# (OPENPASO_CONFIG_JSON, a JSON object) instead of writing this file.
CFG.update(json.loads(os.environ.get("OPENPASO_CONFIG_JSON") or "{}"))
from openpaso_interface import retired_stop      # one name per datum: a datum under a retired key stops the script
if retired_stop(CFG):
    sys.exit(retired_stop(CFG))
NX, NY = CFG["nx"], CFG["ny"]
# THE PROBLEM'S DATA COME FROM config.json ALONE (served): openpaso_interface.problem_data is the one reader, each
# datum under the problem file's key, in its form; a datum this contract needs that config.json does not state stops it
# here, naming the key. It sets X0, X1, Y0, Y1 (the box), KV (k: one number or the 2 x 2 matrix, the served recovery
# takes either), CV (the reaction: 0 where config.json states no "reaction", the equation's term absent, as openPASO's
# checks read it; a coefficient under another key, "c" say, is read by nothing, and the audit names it) and SRC_EXPR
# (source_expr, below). A domain stated by "regions" (a union of boxes, k, the source and c per region) is read too:
# X0 .. Y1 are then the box around the union, KV, CV and F_SRC give each region's own value at a point (Regional;
# openpaso_interface.coefficient_at reads the same: the first declared box that holds the point), K_UFL and C_UFL
# below take each region's value by its box, and the load of your form takes each region's own source_expr.
# A DATUM'S FUNCTION MADE FROM AN EXPRESSION OF config.json (the source, a coefficient, an outer piece's datum)
# EVALUATES ON THE COORDINATES IT IS GIVEN: on numbers and NumPy arrays with NumPy's functions, returning their shape;
# on a code's own symbolic coordinates (NGSolve's x, y; the components of UFL's SpatialCoordinate) with that code's
# functions, returning the datum in that code's symbolic type. A datum stated per region chooses its region by the
# point and takes numbers and arrays only.
from openpaso_interface import problem_data
try:
    _D = problem_data(CFG, k_forms=("number", "matrix"), k_needed=True, need=("box", "k", "source_expr", "outer"),
                      regions=True)
except ValueError as _e:
    sys.exit(f"PROBLEM DATA: config.json {_e}. Nothing was solved")
(X0, X1), (Y0, Y1) = _D["box"]
KV, CV, FV = _D["k"], _D["reaction"], 0.0     # FV: the source where source_expr states none ("0")
print(_D["said"] + ("" if CFG.get("reaction") is not None else
                    "; no \\"reaction\\": the equation's c u term is absent (its coefficient goes under \\"reaction\\")"))
# THE ELEMENT IS DECLARED IN config.json ("element", or "degree"), read as openPASO's checks read it, with no default;
# this contract's served recovery is that of the Lagrange elements of degree 1 and 2 (P1/P2 triangles, Q1/Q2
# quadrilaterals: the cells openpaso_interface.OwnElements reads), and your hole 1 builds the space of that degree
from openpaso_interface import declared_degree
DEGREE, _why = declared_degree(CFG)
if DEGREE is None:
    sys.exit(f"ELEMENT: {_why}. Nothing was solved")
if DEGREE not in (1, 2):
    sys.exit(f"ELEMENT: config.json declares degree {DEGREE}; this contract's served flux recovery is that of "
             f"degrees 1 and 2 (P1/P2 triangles, Q1/Q2 quadrilaterals), and a degree-{DEGREE} element is not "
             f"served by it. Nothing was solved")
from openpaso_interface import refuse_unserved_element
refuse_unserved_element(CFG)
# ── THE INTERFACE IS DECLARED ONCE, IN config.json (served) ─ keep this block. "interface" (a chain of vertices
#    [x, y], the format of "boundary"), "interface_legs" ([axis, position, from, to]) or "iface" (a face of the box
#    config.json states) names it, and openPASO's checks judge the same declaration (openpaso_interface.
#    interface_geometry, the one reader). This side couples on one whole edge of its box (box_edge). NO DECLARATION
#    IS THE n = 1 CASE: a single-code result run through this same contract. It reads no imports.json and writes no
#    exports.json and no interface file; its export self-check does not apply and prints NO_INTERFACE in its place;
#    it writes field_level<k>.csv and cells_level<k>.json at every level, and every other self-check runs as on a
#    coupled side.
from openpaso_interface import NO_INTERFACE, box_edge, interface_geometry
try:
    _GAMMA = interface_geometry(CFG)
except ValueError as _e:
    sys.exit(f"INTERFACE: config.json declares an interface that cannot be read: {_e}. Nothing was solved")
COUPLED = _GAMMA is not None
if COUPLED:                                        # IF: the box edge the interface lies on
    try:
        _bax, _bval = box_edge(_GAMMA, ((X0, X1), (Y0, Y1)), CFG.get("print_digits"))
    except ValueError as _e:
        sys.exit(f"{_e}. Nothing was solved")
    IF = {(0, X0): "left", (0, X1): "right", (1, Y0): "bottom", (1, Y1): "top"}[(_bax, _bval)]
else:
    IF = None                                      # the n = 1 case: no interface edge
# ── THE OUTER DATA (served) ─ keep this block. config.json "outer" in the problem file's form: a number or an
#    expression in x and y holds every outer edge of this side, its box's edges less the interface; per edge
#    {"left": .., "bottom": null, ..}, null a natural edge (zero flux). openpaso_interface.outer_data is the one
#    reader: OUTER maps each outer edge (left, right, bottom, top; FACE_OF gives its axis and end) to a function of
#    (x, y), or to None where the edge is natural; no outer data, or an edge the per-edge data do not name, stops this
#    script: it is never guessed. Your solve holds exactly the edges OUTER holds, each at its data OUTER[edge](x, y).
#    END_HELD says whether the outer data hold each end of the interface (the edges it ends on, in order along it).
from openpaso_interface import FACE_OF, box_pieces, outer_data
OUTER_PIECES, _ON_GAMMA = box_pieces(((X0, X1), (Y0, Y1)), _GAMMA, CFG.get("print_digits"))
try:
    OUTER = outer_data(CFG.get("outer"), OUTER_PIECES, key="outer", interface=_ON_GAMMA)
except ValueError as _e:
    sys.exit(f"{_e}. Nothing was solved")
print("OUTER DATA IN USE: " + "; ".join(f"{_p} " + ("natural" if _g is None else "held") for _p, _g in OUTER.items()))
END_HELD = (tuple(OUTER.get(_p) is not None for _p in (("bottom", "top") if IF in ("left", "right")
                                                         else ("left", "right"))) if COUPLED else (False, False))
HX, HY = (X1 - X0) / NX, (Y1 - Y0) / NY
# THE SOURCE STRING COMES FROM config source_expr (the task's f(x, y) as a Python
# expression in x, y: '**' for powers, sin/cos/exp/sqrt/pi allowed). It is
# evaluated here ONLY for the consistent load of the served flux recovery
# (F_SRC below); the source term of YOUR form is yours to write in UFL, from the
# same expression. Measured: a source carried nowhere (a zero source in config.json,
# the same zero in the form) converges at every level to a smooth field that is not
# the problem's; the check after the recovery reports a form that disagrees with this
# string (on stderr; the export continues).
# source_expr is required ("0" when there is none; a number is an expression).
SRC_EXPR = str(CFG.get("source_expr", "")).strip().replace("^", "**")
import math as _math
_SRC_CODE = compile(SRC_EXPR, "<source_expr>", "eval") if SRC_EXPR and SRC_EXPR not in ("0", "0.0") else None
def F_SRC(px, py):
    """The task's source f at a point, from config (a plain Python function used by the served recovery)."""
    if _SRC_CODE is None:
        return float(FV)
    return float(eval(_SRC_CODE, {"__builtins__": {}}, {"x": float(px), "y": float(py), "sin": _math.sin, "cos": _math.cos,
                                                       "exp": _math.exp, "sqrt": _math.sqrt, "pi": _math.pi, "abs": abs}))
if CFG.get("regions") is not None:                 # per region: each region's own source_expr at a point (Regional)
    F_SRC = _D["source"]

# ---- the partner's interface samples, mapped onto THIS side (handshake) ----
imp = {}
if COUPLED and Path("imports.json").is_file():          # the n = 1 case reads no imports
    imp = json.loads(Path("imports.json").read_text())
ax = 1 if IF in ("left", "right") else 0
_PARTNER = next(((_n, d) for _n, d in imp.items() if d.get("coordinates") and d.get("values")
                 and len(d["values"]) == len(d["coordinates"])), None)
if _PARTNER is not None and ("degree" not in _PARTNER[1] or "cells" not in _PARTNER[1]):
    sys.exit(f"the partner {_PARTNER[0]}'s exports.json states no \\"degree\\" and \\"cells\\": its data are read "
             f"on its own declared interface cells only")
def trace(ts):
    """The partner's field at THIS side's interface points `ts` (positions along the interface, in order): the
    partner's own field on its declared interface cells, evaluated there (openpaso_interface.apply_trace; the driver
    does NOT interpolate between meshes, and nothing is interpolated linearly or extrapolated). 0.0 on iteration 1.
    Impose it on the interface edge in the solve below."""
    if _PARTNER is None:
        return [0.0] * len(ts)
    from openpaso_interface import apply_trace
    d = _PARTNER[1]
    return apply_trace(list(ts), [c[ax] for c in d["coordinates"]], [float(v) for v in d["values"]], DEGREE,
                       d["degree"], True, [[j, j + 1] for j in range(len(ts) - 1)], d["cells"])
# SIGN CONVENTION: this is the DIRICHLET side -- it IMPORTS the partner's field
# VALUE, imposes it as the interface trace, and exports its OWN outward flux. The
# two sides' fluxes carry OPPOSITE normals; export yours w.r.t. THIS side's
# outward normal and never write the partner's negated number.

# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────
# HOLE 1 OF 2: THE MESH AND THE LAGRANGE SPACE OF DEGREE `DEGREE` ARE YOURS AND ARE NOT SERVED HERE.
# Build them from the DUNE-fem API and the measured gotchas in prepare_simulation(solver='dune', physics='<your
# physics>') and write_participant_contract's reply for this file.
# Uses: the box X0..X1 by Y0..Y1, NX, NY and DEGREE.
# Leaves:
#   `gridView`  the grid view of this subdomain, the box with NX by NY cells (with "regions", their union), its cells
#     the element config.json declares: triangles for P1 and P2 (a simplex grid), quadrilaterals for Q1 and Q2 (a
#     structuredGrid makes quadrilaterals). The served lines read its elements.
#   `space`  the Lagrange space of order DEGREE on gridView: the served lines interpolate into it and read each
#     cell's dofs through its mapper.
#   `x`  the SpatialCoordinate of space: the served lines take every dof's coordinates and the edges' predicates
#     from its two components.
# The lines after it make no stop.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────

# ── HANDSHAKE MAPPED ONTO YOUR SPACE (served: the partner's samples on THIS
#    side's interface dofs -- not the solve) ────────────────────────────────
# A discrete function carries the imposed interface datum: its dofs are run-time
# data, so the form text never changes between iterations (no re-JIT). An
# interface ENDPOINT on an edge the outer data hold (END_HELD) keeps the outer value
# (corner rule: it lies on the outer Dirichlet boundary; imposing the partner trace
# there is O(h)-wrong and caps the whole side at order 1). gtrace holds 0 there: give
# such an endpoint dof its outer value, so both conditions agree at the corner
# (measured: with both on the corner vertices, DUNE-fem took one corner from gtrace).
_xd = np.array(space.interpolate(x[0], name="_xc").as_numpy)     # every dof's x, in dof order
_yd = np.array(space.interpolate(x[1], name="_yc").as_numpy)
# THE COORDINATE IDENTITY of the digits config.json declares (print_digits; openpaso_interface.coord_tol): a dof on
# the interface or an edge within it
from openpaso_interface import coord_tol as _ctol
_EPS = _ctol(CFG.get("print_digits"), max(X1 - X0, Y1 - Y0), [(X0, Y0), (X1, Y1)])
_PD = (f"print_digits {CFG.get('print_digits')}" if CFG.get("print_digits") else "no print_digits: full precision")
IF_COORD, IF_VAL = ({"left": (0, X0), "right": (0, X1), "bottom": (1, Y0), "top": (1, Y1)}[IF] if COUPLED
                    else (0, None))                                 # n = 1: no interface edge
_along = _yd if IF_COORD == 0 else _xd                              # the coordinate that runs along the interface
_across = _xd if IF_COORD == 0 else _yd
_lo, _hi = (Y0, Y1) if IF_COORD == 0 else (X0, X1)
on_iface = (np.abs(_across - IF_VAL) < _EPS if COUPLED            # dof mask of the interface edge
            else np.zeros(len(_across), bool))
_endpoint = (((np.abs(_along - _lo) < _EPS) & END_HELD[0])
             | ((np.abs(_along - _hi) < _EPS) & END_HELD[1]))   # the interface's ends the outer data hold
gtrace = space.interpolate(0, name="gtrace")                        # the imposed interface datum
_gd = gtrace.as_numpy
_gd[:] = 0.0
_ifd = np.where(on_iface & ~_endpoint)[0]
_ifd = _ifd[np.argsort(_along[_ifd])]
_gd[_ifd] = trace([float(_along[_i]) for _i in _ifd])
# THE COEFFICIENTS AS UFL CONSTANTS (served: API plumbing, not the form). A bare
# Python float in a form is folded by UFL: `0.0 * u * v * dx` for a zero reaction
# becomes a domainless Zero and dies with "This integral is missing an
# integration domain" (measured in worker trials). Use these in your
# form, never KV / CV themselves.
from dune.ufl import Constant as _Constant
def _by_region(_R, _make):                 # per region: each region's constant where x lies in its box, the first
    import ufl as _u                       # declared box first (the regions' rule; quadrature points lie inside cells)
    _out = _make(_R.values[-1], len(_R.values) - 1)
    for _i in range(len(_R.values) - 2, -1, -1):
        (_a0, _a1), (_b0, _b1) = _R.boxes[_i]
        _out = _u.conditional(_u.And(_u.And(_u.ge(x[0], _a0), _u.le(x[0], _a1)), _u.And(_u.ge(x[1], _b0),
                                                                                       _u.le(x[1], _b1))),
                              _make(_R.values[_i], _i), _out)
    return _out
if getattr(KV, "regional", False):
    _kc = lambda _a, _b: (lambda _v, _i: _Constant(_v[_a][_b], name=f"k{_a}{_b}_{_i}"))   # one entry, per region
    K_UFL = (_by_region(KV, lambda _v, _i: _Constant(_v, name=f"k_{_i}")) if np.ndim(KV.values[0]) == 0 else
             __import__("ufl").as_matrix([[_by_region(KV, _kc(_a, _b)) for _b in range(2)] for _a in range(2)]))
else:
    K_UFL = (_Constant(KV, name="k") if np.ndim(KV) == 0 else       # k a 2 x 2 matrix: a matrix of constants (K_UFL *
             __import__("ufl").as_matrix([[_Constant(KV[_i][_j], name=f"k{_i}{_j}") for _j in range(2)]  # grad(u))
                                          for _i in range(2)]))
C_UFL = (_by_region(CV, lambda _v, _i: _Constant(_v, name=f"c_{_i}")) if getattr(CV, "regional", False)
         else _Constant(CV, name="c"))
# In your solve below: impose gtrace on the interface edge and the outer data
# OUTER on the outer edges they hold, each at OUTER[edge](x, y); an edge OUTER maps
# to None is natural. The interface edge as a UFL predicate:
#     conditional(lt(abs(x[IF_COORD] - IF_VAL), _EPS), 1, 0)
# (conditional, lt from ufl; abs is the Python built-in), an outer edge e the same
# with its own axis and coordinate. FACE_OF[e] = (axis, end): `end` is an INDEX, 0
# the lower and 1 the upper end of the box along `axis`, and the edge lies at the
# coordinate ((X0, X1), (Y0, Y1))[axis][end]:
#     conditional(lt(abs(x[axis] - ((X0, X1), (Y0, Y1))[axis][end]), _EPS), 1, 0)
# The index is not the coordinate (measured: a predicate at x[axis] = end holds no
# node of an edge that does not lie there, and every node of that edge is then
# free). Such a predicate is the third argument of a DirichletBC, after the space
# and the value, and it is a UFL expression: a Python function in its place stops
# with AttributeError: 'function' object has no attribute 'ufl_shape' (measured). The
# n = 1 case (COUPLED False) has no interface edge: every edge of the box is an
# outer edge, held or natural as OUTER says.

# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────
# HOLE 2 OF 2: THE WEAK FORM, THE MATERIAL, THE SOURCE, THE BOUNDARY CONDITIONS
# AND THE LINEAR SOLVE ARE YOURS AND ARE NOT SERVED HERE. Write them for the
# problem you were given (-div(k grad u) + c*u = f on this subdomain, with the
# served UFL constants K_UFL and C_UFL as k and c -- never the bare floats; K_UFL is
# a 2 x 2 matrix where config.json's k is one: inner(K_UFL * grad(u), grad(v)); with
# "regions" each region's own, and your load each region's own source_expr),
# impose gtrace on the interface edge and the outer data OUTER on the outer edges
# they hold, and solve.
# Uses: space, x and gridView from hole 1, K_UFL and C_UFL, gtrace (the interface's datum), OUTER and FACE_OF,
#   IF_COORD and IF_VAL (the interface's line), _EPS, and F_SRC (the source as a Python function of (x, y), from
#   config source_expr: the recovery integrates it and reports a field whose interior residual against it is not
#   small, so the form's load is the same f).
# Leaves:
#   `uh`  the solved discrete function of space, its dofs in space's order: the served lines read its values at
#     every dof.
#   `scheme`  the scheme you solved with: the served lines read which dofs its DirichletBCs hold, its
#     dirichletBlocks.
# The lines after it stop when a node is held or free otherwise than the data say, or held at another value than the
# outer data there, when a value of the solved field is not finite, when a cell holds another count of dofs of space
# than the Lagrange element of degree DEGREE on its shape, when uh holds another count of values than space has dofs,
# when two dofs lie within one step of the coordinate identity of the print digits config.json declares, when an
# exported value or flux is not finite, when on the Dirichlet role the exported flux is the partner's array negated, bit
# for bit, or when the export's coordinates are empty.
# ── SOLVE ─ openPASO DOES NOT SERVE THIS ─────────────────────────────────────

# WHAT THESE LINES READ IS A CONTINUOUS SPACE (served): what the solve holds from the dofs its DirichletBCs hold, a
#   cell's dofs as the Lagrange element's, and one node per point. A space none of whose dofs is shared between cells
#   is a discontinuous one. Measured on dune-fem with dglagrange and an interior-penalty form, whose outer data stand in
#   the form: scheme.dirichletBlocks is None, a DirichletBC on such a space does not compile, a cell holds as many dofs
#   as the Lagrange element, and the dofs of neighbouring cells lie on the same points. Each of the three stops below
#   that such a space can meet (the held boundary, a cell's count of dofs, two dofs on one point) then says so and
#   names the route that remains; for another space it adds nothing.
def _discontinuous_space(_after=""):
    _n = sum(len(list(space.mapper()(_e))) for _e in gridView.elements)
    if gridView.size(0) < 2 or space.size != _n:
        return ""
    return (f"{_after} `space` holds {space.size} dofs, as many as its {gridView.size(0)} cells hold one by one: no "
            f"dof is shared between cells, a discontinuous space. This contract's served lines read a continuous "
            f"Lagrange space, the dofs its DirichletBCs hold and one node per point, so they do not serve a "
            f"discontinuous one: write this side from the code's own template, as a side no served contract solves "
            f"(prepare_simulation gives it).")
# WHAT THE SOLVE HOLDS IS WHAT THE DATA SAY (openpaso_interface.held_boundary_reason, one rule for every field held on
#   outer data config.json states): a node is held when it lies on a piece that is held, and free otherwise. An outer
#   piece the outer data hold is held, with its corners and with an end of the interface on it; the interface is held on
#   the Dirichlet role and free on the Neumann role; a node that lies only on pieces the outer data state natural, or
#   inside the domain, is free. Every component of a vector field follows its node's piece. With no interface declared
#   (the n = 1 case) every piece of the boundary is an outer piece. Read here, after the hole that builds the scheme and
#   solves, and before anything is recovered, exported or written, from the scheme itself: DUNE-fem keeps the dofs a
#   scheme's DirichletBCs hold in scheme.dirichletBlocks, one block per node with one entry per component, above 0 where
#   held (measured on dune-fem 2.12.0: there from the scheme's construction on, the same after the solve; a scheme with
#   no DirichletBC has none), and a held dof carries the value the solved field has there. Held values are imposed
#   values: a dof held on an outer edge carries that edge's data at its own point, to the floating-point zero.
from openpaso_interface import held_boundary_reason
_blk = getattr(scheme, "dirichletBlocks", None)
_why = held_boundary_reason(np.column_stack([_xd, _yd]), [[_c > 0 for _c in _b] for _b in _blk] if _blk is not None
                            else [[False]] * len(_xd), OUTER, ((X0, X1), (Y0, Y1)), _EPS, _GAMMA, COUPLED,
                            values=np.asarray(uh.as_numpy, float), cfg=CFG)
if _why:
    raise SystemExit(f"OUTER BOUNDARY: {_why}. A held dof is one a DirichletBC of your scheme holds "
                     f"(scheme.dirichletBlocks): its DirichletBCs must hold exactly the edges the outer data hold"
                     + (", and the interface" if COUPLED else "") + "." + _discontinuous_space()
                     + " Nothing was exported or written.")
from openpaso_interface import refuse_non_finite
refuse_non_finite(uh.as_numpy)   # served: a solved field that is not finite stops every side here, with one code too

# ── THE CELLS AND THE NODES FROM YOUR SPACE (served: mesh access, not the solve) ──
# Each cell's dofs in VTK order: DUNE-fem's Lagrange space numbers an element's dofs at the lattice points (i/k, j/k)
# of its reference element -- the square [0, 1]^2, or the triangle (0, 0), (1, 0), (0, 1) (i + j <= k) --
# lexicographically, x fastest (dune/fem/space/lagrange/genericlagrangepoints.hh), and vtk_permutation puts that order
# into VTK's. Every dof is a node, at its interpolated coordinates (_xd, _yd above), in dof order: no vertex map.
from openpaso_interface import OwnElements, vtk_permutation
_lex = {_s: vtk_permutation([(_i / DEGREE, _j / DEGREE) for _j in range(DEGREE + 1) for _i in range(DEGREE + 1)
                             if not _s or _i + _j <= DEGREE]) for _s in (False, True)}   # a square, a triangle
_map = space.mapper()
elements = []
for _e in gridView.elements:
    _m = [int(_d) for _d in _map(_e)]
    if len(_m) != len(_lex[_e.type.isSimplex]):
        _shape = "triangle" if _e.type.isSimplex else "quadrilateral"
        raise SystemExit(f"ELEMENT: a cell of this grid holds {len(_m)} dofs of `space`, and the Lagrange element of "
                         f"degree {DEGREE} (config.json's element) on a {_shape} holds {len(_lex[_e.type.isSimplex])}: "
                         f"build space = lagrange(gridView, order=DEGREE)" + _discontinuous_space("."))
    elements.append([_m[_a] for _a in _lex[_e.type.isSimplex]])
node_coords = np.column_stack([_xd, _yd])                            # every dof's (x, y), in dof order
if len(np.asarray(uh.as_numpy)) != len(node_coords):
    raise SystemExit(f"uh holds {len(np.asarray(uh.as_numpy))} values and `space` {len(node_coords)} dofs: uh must "
                     f"be the solved function of `space` (uh = space.interpolate(0, name='uh'))")
# THE IDENTITY MUST SEPARATE THE DOFS: no two within one step of the coordinate identity of the digits config.json
# declares (keys in steps of _EPS, the steps around each tried), or two nodes print as one in the field file
_kk = lambda _px, _py: (round(float(_px) / _EPS), round(float(_py) / _EPS))      # noqa: E731
_key = {_kk(_xd[_i], _yd[_i]): _i for _i in range(len(_xd))}
if len(_key) < len(_xd) or any((_c[0] + a, _c[1] + b) in _key for _c in _key
                               for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b):
    raise SystemExit(f"two dofs lie within one step of the coordinate identity of the digits config.json declares "
                     f"({_PD}, a step of {_EPS:.3g}): those digits do not resolve this mesh. Declare the digits your "
                     f"files print their numbers with" + _discontinuous_space("."))
u_vert = np.array(uh.as_numpy, float)                               # the solution at the nodes, in dof order
_own = OwnElements(node_coords.tolist(), elements, DEGREE)
f_vals = (F_SRC if getattr(F_SRC, "regional", False)                # per region: each cell's own (its centroid)
          else np.array([F_SRC(float(_px), float(_py)) for _px, _py in node_coords], float))
_if_nodes = ([_n for _n in range(len(node_coords)) if abs(node_coords[_n][IF_COORD] - IF_VAL) < _EPS]
             if COUPLED else [])                                     # the n = 1 case has no interface nodes
_if_nodes.sort(key=lambda _n: node_coords[_n][1 - IF_COORD])
_ifpos = {_n: _j for _j, _n in enumerate(_if_nodes)}
iface_cells = [[_ifpos[_i] for _i in _f] for _f in _own.facets(lambda _i: _i in _ifpos)]   # VTK order [end, end, mid]

# ── CONSISTENT OUTWARD FLUX + EXPORTS -- the served recovery FORMULA ────────
# ONE formula, every backend, both sides. Your solve leaves an assembled operator
# K (the stiffness KV*grad(u).grad(v) plus any reaction CV*u*v) and a VOLUME load
# b_vol -- the CONSISTENT element load (the source in the load as M @ f_el,
# NOT a lumped nodal f), reaction and source in the load, with NO Dirichlet
# lifting and the constrained rows NOT zeroed. On the interface rows the
# residual r = K u - b_vol then equals the interface functional, so
#
#     int_Gamma q phi_i ds = -r_i,   solved with the trace mass matrix (M q = -r)
#
# gives the consistent outward flux density q at every interface node
# (openpaso_density.trace_density); the two endpoints, which the outer condition
# also holds, are dropped from it, their values the degree-k polynomial through the
# next k + 1 nodes. It is mesh- and material-agnostic -- the same rule the Dirichlet
# and Neumann sides of every code use; keep the consistent load or the recovery
# loses an order (a projected -k grad(u) on the boundary is only order ~1 there).
#
# Formed here over YOUR mesh's own cells (openpaso_interface.OwnElements: the Lagrange element of the declared
# degree on each cell, triangle or quadrilateral; f_h the source's nodal interpolant; with "regions", each cell's k, c
# and source those of the region its centroid lies in): K u + c M u and M f_h, apart, for the check below.
_zero = [0.0] * len(node_coords)
_ku = _own.residual(u_vert.tolist(), KV, _zero, reaction=CV)          # K u + c M u
_mf = _own.residual(_zero, KV, f_vals if callable(f_vals) else f_vals.tolist(), reaction=CV)   # - M f_h
_ku_part = np.array([_ku.get(_n, 0.0) for _n in range(len(node_coords))])   # the operator side K u + c M u
_bv_part = -np.array([_mf.get(_n, 0.0) for _n in range(len(node_coords))])  # the served consistent load M f
resid = _ku_part - _bv_part
# THE FORM AND THE SERVED LOAD MUST AGREE (served check). On the free interior
# vertices r = K u - b_vol is only the quadrature difference between DUNE's
# integration of the source and the P1-consistent load, a few percent of the
# interface functional at most; a source or coefficient that is in config but
# not in your form (or the reverse) leaves an O(1) interior residual.
_ifset = set(_if_nodes)
_outer_set = {_n for _n in _own.boundary_nodes() if _n not in _ifset}   # the mesh's boundary less the interface
_free = [_n for _n in range(len(node_coords)) if _n not in _ifset and _n not in _outer_set]
_r_in = max((abs(float(resid[_n])) for _n in _free), default=0.0)
_scale_in = max(max((abs(float(_ku_part[_n])) for _n in _free), default=0.0),
                max((abs(float(_bv_part[_n])) for _n in _free), default=0.0))
if _scale_in > 0:
    # IT REPORTS, IT DOES NOT EXIT, AND NO NUMBER OF ITS OWN DECIDES WHETHER IT SPEAKS. The ratio below is a function of the
    # COUPLING ITERATE, not of the form: the same file, untouched, passed this
    # check on 79 consecutive solves and converged two levels to ~9e-7, then
    # tripped it at level 3 iteration 13 -- and the message named the form.
    # Exiting discarded a field that was already written to disk. The defect it
    # is built for is real (a source in the config but not in the form leaves an
    # O(1) interior residual), so it still speaks, on stderr, in the console the
    # driver keeps.
    print(f"EXPORT SELF-CHECK (reported): on the interior vertices your solution's operator side K u + c M u and the "
          f"served consistent load M f differ by {_r_in:.3e}, {_r_in / _scale_in:.2f} of their size (a form "
          f"that integrates the same f, k and c leaves a few percent). IF IT STAYS LARGE ON EVERY ITERATION "
          f"your form and config disagree on k ({KV}), the reaction ({CV}) or source_expr ({SRC_EXPR!r}), "
          f"and the load of your form must integrate the same source with the same numbers. If it is large only "
          f"at some iterates, it is measuring the partner's current trace and not your form -- read the "
          f"coupling's residual history instead. The export CONTINUES so this level is not lost.",
          file=sys.stderr)
from openpaso_density import trace_density
q_own = [float(_q) for _q in trace_density([(float(node_coords[n][1 - IF_COORD]),) for n in _if_nodes], iface_cells,
                                           [-float(resid[n]) for n in _if_nodes],
                                           [(_j == 0 and END_HELD[0]) or (_j == len(_if_nodes) - 1 and END_HELD[1])
                                            for _j in range(len(_if_nodes))])]
co_out = [[float(node_coords[n][0]), float(node_coords[n][1])] for n in _if_nodes]
# exports.json, written LAST (below, after the level's dumps and its interface file): values: [] -- the DIRICHLET
# side does not OWN a value, it IMPOSED one, so it exports only its flux.
# ── EXPORT SELF-CHECK ─ keep this block. It stops the exports that look fine
#    and are worthless: a non-finite field; a flux that is the partner's array
#    negated instead of a recovery from THIS side's own system; and, on a
#    Neumann side (not this one: see below), a recovered load that is zero in
#    floating point where one was imported (the no-load answer, a flux of ~0).
# (json, numpy and Path are the imports at the top of this file)
if not COUPLED:                            # the n = 1 case: no interface, so no export to check
    print(NO_INTERFACE)
_chk_vals = np.asarray([], float).ravel()
_chk_flux = np.asarray(q_own, float).ravel()
if not (np.isfinite(_chk_vals).all() and np.isfinite(_chk_flux).all()):
    raise SystemExit("EXPORT SELF-CHECK: non-finite interface values or fluxes; "
                     "the solve did not produce a usable field, so nothing was exported")
_chk_imp = (json.loads(Path("imports.json").read_text() or "{}")
            if Path("imports.json").is_file() else {})
_chk_qin = (np.concatenate([np.asarray(_d.get("normal_fluxes") or [], float).ravel()
                             for _d in _chk_imp.values()])
            if _chk_imp else np.zeros(0))
# (A NEUMANN side's check that its imported load entered its system -- the recovered load r = A u - b_vol zero in
#  floating point at its interface nodes, |r_i| <= REL_FLOOR (sum over the cells of |A_c||u_c| + |b_c|)_i
#  (openpaso_interface's residual_scale; Higham 2002, eq. 3.5), while the import's own load int g phi_i ds is above
#  that zero -- does not apply here:
#  this side imposes its partner's trace and integrates no imported load.)
if True and _chk_qin.shape == _chk_flux.shape and _chk_flux.size and (
        np.array_equal(_chk_flux, -_chk_qin)):
    raise SystemExit("EXPORT SELF-CHECK: the exported flux is the partner's array "
                     "negated, bit for bit: a copy, not a recovery from this side's "
                     "own assembled system")
# PER-LEVEL PERSISTENCE. Each level writes its own field file (named by the
# config level) so the coarse levels are not overwritten by the finest. Assemble
# the per-level field file for each side, named as your task prescribes, from
# THESE per-level files (interpolated to the task's probe points), never from
# one output the next level overwrites.
_LVL = CFG.get("level", "X")
from openpaso_interface import number_format       # the digits config.json declares (17 where none)
_num = number_format(CFG.get("print_digits"))
with open(f"field_level{_LVL}.csv", "w") as _f:
    _f.write("x,y,u\\n")
    for (_px, _py), _u in zip(node_coords, u_vert):
        _f.write(f"{_num(_px)},{_num(_py)},{_num(_u)}\\n")
# and THE LEVEL'S CELLS beside it: the cells as rows of the field file (VTK order, above)
from openpaso_interface import write_cells, write_side_interface
write_cells(f"cells_level{_LVL}.json", elements, DEGREE)
# and THE INTERFACE FILE: its own trace and own-element outward flux at config.json "interface_points" (else every
# node of its interface cells), from its own cells -- not what it exports (exports.json is overwritten by the next
# level).
if COUPLED:                                # the n = 1 case writes no interface file
    _leg = {"left": ((X0, Y0), (X0, Y1)), "right": ((X1, Y0), (X1, Y1)), "bottom": ((X0, Y0), (X1, Y0)),
            "top": ((X0, Y1), (X1, Y1))}[IF]
    write_side_interface(f"interface_level{_LVL}.csv", _own, u_vert.tolist(), [_leg], CFG, k=KV)
# exports.json LAST, after the level's dumps and its interface file: the driver takes its existence as the proof of a
# finished run, so a run that stops in a dump writes none (measured on the 4C scaffold, the same order)
if COUPLED:                                # the n = 1 case writes no exports.json
    from openpaso_interface import refuse_empty_interface
    json.dump(refuse_empty_interface({"field_name": "u", "coordinates": co_out, "values": [],
               "normal_fluxes": q_own, "n_points": len(co_out),
               "cells": iface_cells, "degree": DEGREE, "cell_dim": 1}),   # the interface cells: rows of coordinates
              open("exports.json", "w"))
# THE RUN-LOG CONTRACT LINE: `NDOF = <integer>` on a line of its own (the
# audit reads that exact shape); the descriptive line follows.
print(f"NDOF = {len(u_vert)}")
print(f"DUNE {'Dirichlet' if COUPLED else 'single-code'} participant: NDOF = {len(u_vert)}  "
      f"max|u| = {float(np.abs(u_vert).max()) if len(u_vert) else 0:.6e}")

# ── WHAT YOUR TWO HOLES MUST LEAVE BEHIND ──────────────────────────────────
# The served code above uses these names; the elided blocks have to define
# every one, or the rest will not run:
#
#     <the names the holes' Leaves lines state>
#
# Each one is stated in words in the Leaves line of the hole that leaves it.
# openPASO does not serve the solve, but it will not make you guess which names
# the holes were filling.
```''')


def _dealii_sources() -> str:
    """What is served in the deal.II program and what is the agent's.

    This function once inlined the complete solvers -- heat_iface_dealii.cc and
    its siblings -- under "save these to disk, then build": a 103 kB payload
    that handed over a working finite element program. Then it served nothing
    of the program at all, and the model wrote the whole thing: measured on two
    coupled rounds, one of eight deal.II sides ever wrote exports.json. The
    program is now served as a scaffold whose holes are elided, the way every
    Python contract is served; this says what the served part does for you.
    """
    return (
        "\n## THE PROGRAM: WHAT IS SERVED AND WHAT IS YOURS\n\n"
        "Yours, in dealii_side.cc's five holes: the mesh and its boundary ids, the "
        "coefficient and the source, the assembly, the boundary data, the solve. "
        "The transient program, dealii_side_transient.cc, has the same five, its "
        "last three run once per time step (the step's system, the boundary data at "
        "the new time, the step's solve); its loop over the steps with the last "
        "step's field kept, the partner's data for each step, the recovery of each "
        "step's theta-averaged flux and the per-step output are served. "
        "The elastic program, dealii_side_elastic.cc (physics='elasticity', a "
        "displacement with two components), has five of its own: the mesh and its "
        "boundary ids, the material law and the body force, the assembly of the "
        "stiffness and load, the boundary data per component, the solve; its "
        "two-component element and each dof's component, the interface nodes per "
        "component, the traction recovery per component and checks of the law (three "
        "unit strains) and of the stiffness (zero on the rigid motions, the energy "
        "of the uniform strains) are served. "
        "Served, and running as it stands once the holes are filled: reading the "
        "wrapper's input; `NDOF = <n>` and `VOLUME_SOURCE on` on the console; the "
        "interface nodes in order along the interface; the CONSISTENT outward flux "
        "functional q_i = -(A u - b_volume)_i = int q phi_i ds, from the matrix and volume "
        "load your holes assembled with no boundary condition in them, whose density the "
        "wrapper solves with the trace mass matrix (an interface end that the outer "
        "condition also holds drops its row, its value the degree-k polynomial through the "
        "next k + 1 nodes), the same recovery every served contract uses; and the output "
        "files the wrapper turns into "
        "exports.json and the per-level dumps. Between the holes the program checks "
        "your fills and stops with the reason: interface boundary ids that are not "
        "exactly the interface line; a `source` that is not the source the wrapper "
        "passed; a volume load with no source in it; held edges that are not the "
        "ones the input names; an interface that is free on the Dirichlet role or "
        "held on the Neumann role; a Neumann load that is missing, or entered with "
        "the opposite sign; boundary values applied to system_matrix itself (the "
        "recovery reads it); and a solution that does not solve the system.\n")


def _dealii_program_head(program: str = "dealii_side.cc") -> str:
    """The heading and paragraph served above a wrapper's program, for that program."""
    if program == "dealii_side.cc":
        return _DEALII_PROGRAM_HEAD
    variant, word = (("transient", "transient") if "transient" in program else ("elasticity", "elastic"))
    return (_DEALII_PROGRAM_HEAD.replace("dealii_side.cc", program, 1)
            .replace("The same write_participant_contract call",
                     f"The same write_participant_contract(..., variant='{variant}') call", 1)
            .replace("signal='participant:program:part1'", f"signal='participant:{word}:program:part1'", 1))


_DEALII_PROGRAM_HEAD = (
    "## THE PROGRAM THE WRAPPER RUNS: dealii_side.cc and its CMakeLists.txt\n\n"
    "The same write_participant_contract call writes both beside the wrapper "
    "(for a client that cannot read files they "
    "are also `signal='participant:program:part1'` and on). The wrapper builds "
    "the program into ./build on its first run and whenever the .cc is newer "
    "than the binary, and prints the first compiler errors when the build fails. "
    "AS SERVED IT DOES NOT COMPILE: fill its five holes. The comment above each "
    "is its contract -- the names it may use, what it must leave set, and what "
    "the lines after it check -- and the deal.II calls are the facts in this "
    "reply (WHAT DECIDES THIS RUN), one call each. Everything else in it is "
    "served and runs as it stands.\n\n")


def _dealii() -> str:
    text = _payload(
        "deal.II",
        "**Either side, in either subdomain.** The served program, its holes "
        "filled for a manufactured problem, was run through `couple` in both "
        "roles against the served NGSolve contract with non-matching interface "
        "meshes, and converged; standalone, its consistent interface flux (the "
        "Dirichlet role) and its interface trace (the Neumann role) converge at "
        "second order in h. Earlier deal.II programs were coupled against "
        "FEniCSx and DUNE-fem in all four role/position combinations.\n\n"
        "THE PARTICIPANT IS TWO FILES AND ONE BUILD, steady, transient or elastic. "
        "The Python wrapper below has no hole: it writes the program's input, "
        "builds the program, runs it and exports. The program is the solve, and its "
        "five holes are YOURS TO WRITE; everything around them is served. The "
        "steady program is dealii_side.cc (mesh, coefficient and source, assembly, "
        "boundary data, solve); a time-dependent problem has "
        "dealii_side_transient.cc, which marches the whole window per run through "
        "the same five; a displacement field has dealii_side_elastic.cc (mesh, "
        "material law and body force, assembly, boundary data, solve), served with "
        "physics='elasticity'.",
        "dealii", _launch_py(_interp_wrapper(
            "deal.II", "DEALII_EXE",
            extra="\n   The wrapper BUILDS the program itself (cmake + make into ./build)\n"
                  "   from dealii_side.cc and CMakeLists.txt beside it; set DEAL_II_DIR in\n"
                  "   its edit block to the deal.II tree discover(query='list') names.")),
        '''\
* A deal.II INTERFACE INTEGRAL CAN EVALUATE TO EXACTLY 0.0 ON A NON-HYPERCUBE
  MESH, with nothing raised and the solve reporting success. Two independent
  causes, both measured on 9.8.0-pre Release.
  (a) `ReferenceCell::get_gauss_type_quadrature` returns an EMPTY rule above the
  order its underlying formula implements: QGaussSimplex and QGaussWedge stop at
  n_points_1D = 4, QGaussPyramid at 2. The only guard is a debug-only Assert, so
  a Release build accepts a rule with zero points, `FEValues::reinit` succeeds,
  and every integral over that cell is exactly zero -- a transmitted flux of 0.0
  that reads as a legitimately quiet boundary.
  (b) `MappingQ1` is correct ONLY on hypercubes; on simplex, wedge or pyramid
  cells its Jacobians are silently wrong, measured as the reference triangle
  integrating to 1/6 instead of 1/2, the wedge to 0.052778 instead of 1/2, and
  the pyramid to 4.0 instead of 4/3 -- so the flux is off by a constant factor
  while the coupling still converges. Use `MappingFE<dim>(FE_SimplexP<dim>(1))`,
  `MappingFE<dim>(FE_WedgeP<dim>(1))` or `MappingFE<dim>(FE_PyramidP<dim>(1))`
  to match the cell.
  Signal: assert `quadrature.size() > 0` before assembling, and compare the sum
  of `FEValues::JxW` over a cell against `cell->measure()` or
  `reference_cell().volume()` -- they agree to roundoff when the rule and the
  mapping are both right, and disagree by a constant factor, or give exactly
  0.0, when either is wrong. Neither bites a hypercube mesh built with
  `subdivided_hyper_rectangle` and plain `QGauss`, which is what the served
  program uses; both become live the moment a participant is written on
  simplices.
* `DEAL_II_DIR` MUST BE THE BUILD OR INSTALL TREE that discover(query='list')
  names for deal.II (it contains `lib/cmake/deal.II/deal.IIConfig.cmake`). A
  COMPILE THAT READS /usr/include/deal.II IS BUILDING AGAINST A SYSTEM PACKAGE,
  whatever cmake's "Using the deal.II-..." line said: measured, a find_package
  without HINTS ignores -DDEAL_II_DIR and takes the /usr package, and a
  CMakeLists that links dealii::dealii in place of deal_ii_setup_target, with
  no build type, dies there on "mpi.h". The served six lines do neither, and
  the program's version check stops an older deal.II at its first line.
* DO NOT try to compile with a bare `g++ -I<dealii>/include`. deal.II's bundled
  headers (Kokkos and friends) are only found through CMake's
  `DEAL_II_SETUP_TARGET`, which the served CMakeLists.txt calls.
* THE RECOVERY READS system_matrix AS YOUR ASSEMBLY LEFT IT. deal.II's own
  tutorials apply the boundary values to the system matrix in place
  (`MatrixTools::apply_boundary_values(boundary_values, system_matrix, ...)`),
  which empties every held row but its diagonal; the reaction those rows carry
  is then gone. Keep system_matrix as assembled and apply them to a copy: a
  SparseMatrix<double> built on `sparsity` (or given reinit(sparsity)), then
  filled by copy_from(system_matrix). A SparseMatrix copy-constructed from
  system_matrix does not copy it: deal.II leaves it empty, and the library
  call that uses it (apply_boundary_values, condense, a direct solver's
  initialize) crashes with no message, with DEBUG on or off (measured). The
  program stops if a held row of system_matrix has lost its off-diagonal
  entries.
* Neumann side: the partner's flux is `+ integral(g * phi_i) ds` over the
  interface FACES only, the ones with boundary id INTERFACE_ID. deal.II will
  integrate over every boundary face if the loop does not select them.''',
        extra=_dealii_sources())
    # "write the solve where the banner sits" is the Python contracts' step; this
    # wrapper has no banner, its program has the holes. Stale text raises here.
    step = "Then edit the marked block IN PLACE and write the solve where the banner sits."
    assert step in text, "the deal.II door lost the contract heading it rewrites"
    text = text.replace(step, "Then edit the marked block IN PLACE, and fill the five holes of the "
                              "program the same call writes beside it, dealii_side.cc.", 1)
    # THE PROGRAM RIGHT BEHIND THE WRAPPER, so the reply that carries the one
    # carries the other.
    files, err = participant_companions("dealii")
    i = text.find("## PARTICIPANT CONTRACT")
    j = text.find("```python", i)
    k = text.find("```", j + 9) + 3
    block = (_file_fence("cpp", files[0][1], "dealii", "", files[0][0]) + "\n\n"
             + _file_fence("cmake", files[1][1], "dealii", "", files[1][0]) + "\n" if files and not err
             else f"[{err or 'the program scaffold is missing from the install'}]\n")
    return text[:k] + "\n\n" + _dealii_program_head() + block + text[k:]


_BACKENDS.update({"dune": _dune, "dune-fem": _dune, "dunefem": _dune,
                  "dealii": _dealii, "deal.ii": _dealii})
