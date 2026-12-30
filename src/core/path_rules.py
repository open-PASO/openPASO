"""EVERY PATH A TOOL TAKES FROM THE MODEL LIES UNDER THE ROOTS THAT TOOL MAY USE (security rule 3).

A tool argument that names a file or folder is the model's text, and the model can be steered by what it reads. Until
1.4.0 such arguments were joined and opened as given: job_name="../../.bashrc" left the output folder, a work_dir
could name any folder, a test-file name could climb out of the test tree. A read outside the user's project hands the
model ~/.ssh; a write outside (~/.bashrc, a site-packages module) runs code later, outside any sandbox.

So every such path is resolved here -- made absolute against the tool's own base, every symbolic link followed, the
last component too -- and must lie under the roots the tool may use:

  writes   under the output roots: openPASO's output folders (OPENPASO_OUTPUT_DIR, OPENPASO_COUPLING_DIR,
           OPENPASO_MESH_DIR, OPENPASO_BENCHMARK_DIR, each defaulting to its place in the install) and the session's
           working directory when the operator declares one (OPENPASO_CELL_WORKDIR);
  reads    there, in openPASO's own package and data, in its state folder (session journals), and in the solver source
           and test trees openPASO knows (tools.knowledge.discover_test_dirs, the *_ROOT trees the operator set).

Anything else is refused with PathRefused, which names the path, where it resolves to and the roots. The roots come
from the server's environment, which the model does not reach.
"""
from __future__ import annotations

import os
from pathlib import Path


class PathRefused(ValueError):
    """A path from the model that lies outside the roots its tool may use; the message says which and why."""


def _real(p) -> str:
    return os.path.realpath(os.fspath(p))


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def output_roots() -> list:
    """The folders a tool may write in, as real paths, without duplicates (see the module text)."""
    from core.output_paths import _DIRS, output_dir
    out = []
    for kind in _DIRS:
        r = _real(output_dir(kind))
        if r not in out:
            out.append(r)
    cell = os.environ.get("OPENPASO_CELL_WORKDIR")
    if cell:
        r = _real(cell)
        if r not in out and r != os.sep:
            out.append(r)
    return out


def known_trees() -> list:
    """The solver source and test trees openPASO knows: the test and demo folders it searches for examples, and the
    source trees the operator named (*_ROOT)."""
    out = []
    try:
        from tools.knowledge import discover_test_dirs
        out += [str(p) for p in discover_test_dirs().values() if p]
    except Exception:                                          # noqa: BLE001 -- no trees known: none allowed
        pass
    for var in ("FOURC_ROOT", "DEALII_ROOT", "KRATOS_ROOT", "SPARTA_ROOT", "NGSOLVE_ROOT", "FEBIO_ROOT",
                "DUNE_ROOT", "FENICS_ROOT"):
        v = os.environ.get(var)
        if v and os.path.isdir(v):
            out.append(v)
    return [_real(p) for p in dict.fromkeys(out)]


def read_roots() -> list:
    """The folders a tool may read from, as real paths (see the module text)."""
    out = list(output_roots())
    pkg = Path(__file__).resolve().parents[1]
    extra = [str(pkg)]
    try:
        from core.paths import data_dir
        extra.append(str(data_dir()))
    except Exception:                                          # noqa: BLE001
        pass
    try:
        from core.session_journal import state_dir
        extra.append(str(state_dir("sessions").parent))
    except Exception:                                          # noqa: BLE001
        pass
    for p in extra + known_trees():
        r = _real(p)
        if r not in out and r != os.sep:
            out.append(r)
    return out


def confine(path, *, write: bool = False, what: str = "path", base=None, roots=None) -> Path:
    """`path` (the model's), absolute against `base` (default: the first output root), every link followed, when it
    lies under `roots` (default: output_roots() for a write, read_roots() for a read); else PathRefused."""
    text = "" if path is None else os.fspath(path) if isinstance(path, os.PathLike) else str(path)
    if not text.strip():
        raise PathRefused(f"{what}: no path given")
    if "\x00" in text:
        raise PathRefused(f"{what}: a path holds no NUL character")
    allowed = [os.fspath(r) for r in roots] if roots is not None else (output_roots() if write else read_roots())
    p = Path(text)
    if not p.is_absolute():
        p = Path(base if base is not None else (output_roots()[0])) / p
    real = _real(p)
    for r in allowed:
        if _within(real, _real(r)):
            return Path(real)
    raise PathRefused(
        f"{what} {text!r} resolves to {real}, which is outside the folders this tool may "
        f"{'write in' if write else 'read from'} ({'; '.join(allowed)}). openPASO's tools "
        + ("write only under its output roots" if write else
           "read only under its output roots, its own data and the solver trees it knows")
        + "; the operator sets them at server start (OPENPASO_OUTPUT_DIR, OPENPASO_CELL_WORKDIR).")


def model_writable(path) -> bool:
    """True when `path` lies under an output root, a folder the model's tools and sandboxed processes write: a file
    there may be the model's. openPASO never runs or probes such a file outside the sandbox (a binary a finder found,
    a tree whose build scripts a check would run, a repository whose git configuration git would read)."""
    try:
        real = _real(path)
    except (OSError, ValueError, TypeError):
        return True
    return any(_within(real, r) for r in output_roots())


def job_dir(job_name: str, default: str) -> Path:
    """The work folder of a run: <output root>/<job_name or default>, strictly below the output root after every link
    is followed; else PathRefused (job_name '../x', '/tmp/x', a name through a link that leaves the root)."""
    from core.output_paths import output_dir
    root = _real(output_dir("simulation_outputs"))
    name = job_name or default
    if not isinstance(name, str) or not name.strip() or "\x00" in name:
        raise PathRefused(f"job_name {name!r} is no folder name")
    if os.path.isabs(name):
        raise PathRefused(f"job_name {name!r} is an absolute path; a job's folder is a name under the output root "
                          f"{root}")
    real = _real(os.path.join(root, name))
    if real == root or not _within(real, root):
        raise PathRefused(f"job_name {name!r} resolves to {real}, outside the output root {root}; a job's folder is "
                          f"a name under it")
    return Path(real)
