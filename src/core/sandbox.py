"""THE ONE EXECUTOR FOR EVERY PROCESS openPASO STARTS FOR THE MODEL (security rule 1).

The model writes scripts, solver inputs and coupling participants, and the server runs them. The model's words can be
steered by text it reads (prompt injection), so whatever it writes is untrusted code. Until 1.4.0 that code ran as the
user, with the user's files, network and environment. Every such process now starts here, under bubblewrap:

  * the filesystem is read-only; the job's own work folder is the one writable place (a build also gets its build
    folder);
  * the user's home is hidden (an empty tmpfs), and so are /home, /root, /media, /mnt, /run, /tmp and /var/tmp; what a
    backend needs from them is bound back read-only, each bind DERIVED from the paths openPASO has discovered for that
    backend (its interpreter and what that interpreter reports as its prefix and import path, its solver binary with
    the binary's library run path, its install tree), from the search paths of the server's own environment (PATH,
    LD_LIBRARY_PATH, PYTHONPATH as the operator set them) and from openPASO's own package -- never from a list of
    names, never from a path the model supplies; every bind is named in the tool's result;
  * there is no network (a private network namespace with loopback only, so a single-host MPI run still works);
  * the process gets its own PID namespace, dies with the server (--die-with-parent) and has no controlling terminal
    (--new-session);
  * its environment is an allowlist of the server's variables plus the variables the backend (or the coupling
    participant) sets itself, so no token or key of the user's environment reaches it;
  * the caller's timeouts stay as they were.

Where bubblewrap is missing or cannot create its namespaces, or the platform has none (anything but Linux), nothing is
started: SandboxRefused says why and how to install bubblewrap. Only the operator can turn the sandbox off, with
OPENPASO_SANDBOX=off in the server's environment AT START (read once, when this module is imported by the server);
every result then says that its processes ran without a sandbox.

Processes with fixed content of openPASO's own are not the model's: the discovery and version probes (which find the
paths the binds are derived from) and the fetch of a source from the fixed catalogue (which needs the network) run
outside. docs/security.md lists every process site and which side of this line it is on.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger("openpaso.sandbox")

SWITCH = "OPENPASO_SANDBOX"
# READ ONCE, AT START. The model reaches no environment variable of the server's; reading the value when the server
# imports this module (src/server.py imports it before any tool exists) also keeps a later change of os.environ inside
# the process from switching the sandbox off.
_SWITCH_AT_START = (os.environ.get(SWITCH) or "").strip().lower()
if _SWITCH_AT_START not in ("", "on", "off", "bwrap", "bubblewrap"):
    logger.warning("%s=%r is not a known value; the sandbox stays on (only 'off' turns it off)", SWITCH,
                   _SWITCH_AT_START)

INSTALL_HINT = ("Install bubblewrap -- Debian/Ubuntu: sudo apt install bubblewrap; Fedora/RHEL: sudo dnf install "
                "bubblewrap; Arch: sudo pacman -S bubblewrap; openSUSE: sudo zypper install bubblewrap -- and restart "
                "the openPASO server.")
UNSANDBOXED = ("ran WITHOUT a sandbox: the operator started this openPASO server with OPENPASO_SANDBOX=off, so the "
               "process had the user's files, network and environment")


class SandboxRefused(OSError):
    """openPASO does not start a process for the model: no supported sandbox here. The message says why and how to
    install bubblewrap. An OSError, so a caller that reports a process that could not start reports this one too."""


def sandbox_off() -> bool:
    """True when the operator started the server with OPENPASO_SANDBOX=off."""
    return _SWITCH_AT_START == "off"


@functools.lru_cache(maxsize=1)
def _bwrap_ready() -> tuple:
    """(path of bwrap, "") when bubblewrap can build its sandbox on this host, else (None, why and how to fix it).
    One start of bwrap with fixed content answers whether the kernel lets it create its namespaces."""
    if not sys.platform.startswith("linux"):
        return None, (f"openPASO's sandbox is bubblewrap, which runs on Linux only; this platform ({sys.platform}) has "
                      f"no supported sandbox, so openPASO does not run model-written code or solver inputs on it")
    exe = shutil.which("bwrap")
    if not exe:
        return None, "bubblewrap (bwrap) is not installed or not on the server's PATH. " + INSTALL_HINT
    try:
        r = subprocess.run([exe, "--ro-bind", "/", "/", "--unshare-all", "--die-with-parent", "--", "true"],
                           capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"bubblewrap at {exe} could not start ({exc}). " + INSTALL_HINT
    if r.returncode != 0:
        said = " ".join((r.stderr or "").split())[-300:]
        return None, (f"bubblewrap at {exe} cannot create its namespaces on this host ({said}). Enable unprivileged "
                      f"user namespaces (sysctl kernel.unprivileged_userns_clone=1; on Ubuntu 24.04 and later an "
                      f"AppArmor profile that allows bwrap) or install bubblewrap setuid, then restart the server.")
    return exe, ""


def refusal() -> str:
    """Why openPASO would refuse to run model code now ("" when it would run it: sandboxed, or the sandbox is off)."""
    if sandbox_off():
        return ""
    exe, why = _bwrap_ready()
    return "" if exe else ("openPASO runs model-written code and solver inputs only inside its sandbox, and refused "
                           "this run: " + why)


def status() -> dict:
    """What the sandbox is on this server, for discover/setup replies and the docs."""
    if sandbox_off():
        return {"sandbox": "off", "why": "the operator started the server with OPENPASO_SANDBOX=off"}
    exe, why = _bwrap_ready()
    if not exe:
        return {"sandbox": "unavailable", "refuses_runs": True, "why": why}
    return {"sandbox": "bubblewrap", "binary": exe, "network": "none (loopback only)",
            "writable": "the job's own work folder", "hidden": _hidden_roots()}


# ── WHAT IS HIDDEN ────────────────────────────────────────────────────────────────────────────────────────────────
def _home_dirs() -> list:
    out = []
    for h in (os.environ.get("HOME") or "", os.path.expanduser("~")):
        if h:
            out.append(h)
    try:
        import pwd
        out.append(pwd.getpwuid(os.getuid()).pw_dir)
    except (ImportError, KeyError, OSError):
        pass
    return out


def _hidden_roots() -> list:
    """The directories the sandbox covers with an empty tmpfs: the user's home under every name it has, the other
    homes, removable media, the runtime directories (/run holds the D-Bus session bus, through which a process could
    ask the user's systemd to start a program outside any sandbox, and the agent sockets) and the shared temporary
    folders. Real paths, outermost first, none inside another."""
    cands = [*_home_dirs(), "/home", "/root", "/media", "/mnt", "/run", "/var/run", "/tmp", "/var/tmp"]
    real = []
    for c in cands:
        try:
            p = os.path.realpath(c)
        except OSError:
            continue
        if p != "/" and os.path.isdir(p) and p not in real:
            real.append(p)
    real.sort(key=lambda p: (p.count(os.sep), p))
    out = []
    for p in real:
        if not any(_within(p, q) for q in out):
            out.append(p)
    return out


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


# ── WHAT IS BOUND BACK, READ-ONLY: DERIVED, NEVER LISTED ──────────────────────────────────────────────────────────
# Each backend's own finder: the function that decides whether the backend is available and that its run uses. A
# Python backend's finder gives its interpreter, a compiled one its binary or install tree.
_FINDERS = {
    "fenics": ("backends.fenics.backend", "_find_fenics_python", "python", "FEniCSx interpreter"),
    "dune": ("backends.dune.backend", "_find_dune_python", "python", "DUNE-fem interpreter"),
    "ngsolve": ("backends.ngsolve.backend", "_find_ngsolve_python", "python", "NGSolve interpreter"),
    "kratos": ("backends.kratos.backend", "_find_kratos_python", "python", "Kratos interpreter"),
    "skfem": ("core.backend", "get_python_executable", "python", "scikit-fem interpreter (the server's)"),
    "fourc": ("backends.fourc.backend", "_find_fourc_binary", "binary", "4C binary"),
    "febio": ("backends.febio.backend", "_find_febio_binary", "binary", "FEBio binary"),
    "sparta": ("backends.sparta.backend", "_find_sparta_binary", "binary", "SPARTA binary"),
    "dealii": ("backends.dealii.backend", "_find_dealii", "tree", "deal.II install tree"),
    "openpaso": ("core.backend", "get_python_executable", "python", "openPASO's interpreter"),
}
# A source tree the operator names for a backend (core.backend.get_env_with_source_root and host_paths read these):
# the develop workflow runs a backend from its own build.
_SOURCE_ROOT_VARS = {"kratos": "KRATOS_ROOT", "fourc": "FOURC_ROOT", "dealii": "DEALII_ROOT", "sparta": "SPARTA_ROOT",
                     "ngsolve": "NGSOLVE_ROOT"}


# A coupling participant's command names no backend (a Python participant may itself start a solver binary): its
# process gets every discovered backend's paths, read-only.
ALL_BACKENDS = tuple(k for k in _FINDERS if k != "openpaso")
# A finder may start a probe; its answer is kept a few minutes, so a coupling's many processes do not each probe.
_FOUND_TTL_S = 300.0
_FOUND_CACHE: dict = {}


def _found(solver: str) -> list:
    """[(kind, path, why)] the backend's finder answers; [] for an unknown backend or a finder that finds nothing."""
    import time
    hit = _FOUND_CACHE.get(solver)
    if hit is not None and time.monotonic() - hit[0] < _FOUND_TTL_S:
        return hit[1]
    out = _found_now(solver)
    _FOUND_CACHE[solver] = (time.monotonic(), out)
    return out


def _found_now(solver: str) -> list:
    spec = _FINDERS.get(solver)
    out = []
    if spec is not None:
        mod, fn, kind, why = spec
        try:
            import importlib
            got = getattr(importlib.import_module(mod), fn)()
        except Exception as exc:                                  # noqa: BLE001 -- a finder that fails finds nothing
            logger.debug("finder %s.%s failed: %s", mod, fn, exc)
            got = None
        if got:
            out.append((kind, str(got), why))
    var = _SOURCE_ROOT_VARS.get(solver)
    if var and os.environ.get(var) and os.path.isdir(os.environ[var]):
        out.append(("tree", os.environ[var], f"{var} (the {solver} source tree the operator set)"))
    return out


@functools.lru_cache(maxsize=64)
def _interpreter_paths(python: str, stamp: float) -> tuple:
    """What `python` reports as its own: sys.prefix, sys.base_prefix, sys.exec_prefix and every sys.path entry (an
    editable install's source and the user's site-packages among them), asked with fixed content, from the root
    folder, with the server's environment. `stamp` (the interpreter's mtime) renews the answer after a reinstall."""
    code = ("import json, sys\n"
            "print(json.dumps([sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix] + sys.path))\n")
    try:
        r = subprocess.run([python, "-c", code], cwd="/", capture_output=True, text=True, timeout=120,
                           stdin=subprocess.DEVNULL)
        got = json.loads((r.stdout or "").strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else []
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        got = []
    return tuple(p for p in got if isinstance(p, str) and p)


def _install_roots(executable: str) -> list:
    """The folders an executable belongs to: <prefix> for <prefix>/bin/<exe>, else the executable's own folder -- for
    the path it was found by and for the file a symbolic link there points to (an install that links its binary from
    a build tree needs both)."""
    out = []
    for p in (os.path.abspath(executable), os.path.realpath(executable)):
        d = os.path.dirname(p)
        root = os.path.dirname(d) if os.path.basename(d) in ("bin", "sbin") else d
        if root not in out:
            out.append(root)
    return out


# ELF dynamic section tags (System V ABI)
_DT_NEEDED, _DT_STRTAB, _DT_RPATH, _DT_RUNPATH = 1, 5, 15, 29


def _elf_dynamic(path: str) -> tuple:
    """(run path folders, needed library names) of an ELF file, read from its dynamic section by this module (no
    process runs). ((), ()) for anything that is no readable ELF file."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
            if len(head) < 64 or head[:4] != b"\x7fELF":
                return (), ()
            is64, end = head[4] == 2, "<" if head[5] == 1 else ">"
            if is64:
                phoff, = struct.unpack_from(end + "Q", head, 32)
                phentsize, phnum = struct.unpack_from(end + "HH", head, 54)
            else:
                phoff, = struct.unpack_from(end + "I", head, 28)
                phentsize, phnum = struct.unpack_from(end + "HH", head, 42)
            if phnum > 4096:
                return (), ()
            fh.seek(phoff)
            ph = fh.read(phentsize * phnum)
            loads, dyn = [], None
            for i in range(phnum):
                o = i * phentsize
                if is64:
                    p_type, _f, p_off, p_vaddr, _pa, p_filesz = struct.unpack_from(end + "IIQQQQ", ph, o)
                else:
                    p_type, p_off, p_vaddr, _pa, p_filesz = struct.unpack_from(end + "IIIII", ph, o)
                if p_type == 1:
                    loads.append((p_vaddr, p_off, p_filesz))
                elif p_type == 2:
                    dyn = (p_off, p_filesz)
            if dyn is None or dyn[1] > 1 << 20:
                return (), ()
            fh.seek(dyn[0])
            raw = fh.read(dyn[1])
            fmt, step = (end + "qQ", 16) if is64 else (end + "iI", 8)
            entries = [struct.unpack_from(fmt, raw, o) for o in range(0, len(raw) - step + 1, step)]
            strtab = next((v for t, v in entries if t == _DT_STRTAB), None)
            if strtab is None:
                return (), ()
            base = next((off + strtab - va for va, off, sz in loads if va <= strtab < va + sz), None)
            if base is None:
                return (), ()

            def string(at):
                fh.seek(base + at)
                return fh.read(4096).split(b"\0", 1)[0].decode("utf-8", "replace")
            run = [string(v) for t, v in entries if t in (_DT_RPATH, _DT_RUNPATH)]
            need = [string(v) for t, v in entries if t == _DT_NEEDED]
    except (OSError, struct.error, ValueError):
        return (), ()
    origin = os.path.dirname(os.path.realpath(path))
    dirs = []
    for r in run:
        for d in r.split(":"):
            d = d.replace("${ORIGIN}", origin).replace("$ORIGIN", origin)
            if d and d not in dirs:
                dirs.append(os.path.normpath(d))
    return tuple(dirs), tuple(need)


def _library_dirs(binary: str, depth: int = 3) -> list:
    """The run path folders of a binary and, to `depth`, of the libraries it needs that lie in them."""
    seen, out, todo = set(), [], [(binary, 0)]
    while todo and len(seen) < 400:
        f, d = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        dirs, needed = _elf_dynamic(f)
        for dd in dirs:
            if dd not in out:
                out.append(dd)
        if d < depth:
            for name in needed:
                for dd in dirs:
                    cand = os.path.join(dd, name)
                    if os.path.isfile(cand):
                        todo.append((os.path.realpath(cand), d + 1))
                        break
    return out


def _derived_binds(solvers) -> list:
    """[(path, why)] the processes of these backends need from the hidden folders, derived as the module text says."""
    out = []

    def add(p, why):
        if p:
            out.append((str(p), why))
    for solver in dict.fromkeys(["openpaso", *solvers]):
        for kind, path, why in _found(solver):
            if kind == "python":
                for root in _install_roots(path):
                    add(root, why)
                try:
                    stamp = os.stat(path).st_mtime
                except OSError:
                    continue
                for p in _interpreter_paths(os.path.abspath(path), stamp):
                    add(p, f"{why}: its prefix or import path")
            elif kind == "binary":
                for root in _install_roots(path):
                    add(root, why)
                for p in _library_dirs(os.path.realpath(path)):
                    add(p, f"{why}: library run path")
            else:
                add(path, why)
    pkg = Path(__file__).resolve().parents[1]                  # src/ in a checkout, openpaso/ in a wheel
    add(pkg, "openPASO's own package")
    try:
        from core.paths import data_dir
        add(data_dir(), "openPASO's own data")
    except Exception:                                          # noqa: BLE001
        pass
    try:                       # the copy of the participant library a coupling participant imports, once one is made
        from core import coupling_driver as _cd
        if _cd._LIB_DIGEST:
            add(_cd._participant_lib_copy(), "openPASO's participant library (the copy participants import)")
    except Exception:                                          # noqa: BLE001
        pass
    for var in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH"):
        for p in (os.environ.get(var) or "").split(os.pathsep):
            add(p, f"{var} entry of the server's environment")
    return out


def _bind_plan(binds, hidden, writable) -> tuple:
    """(read-only binds [(path, why)], skipped [(path, why)], {path: the real path bound there}): the binds that lie
    in a hidden folder, outermost first, none inside another bind or a writable folder; a path reached through a
    symbolic link is bound both at its real place and at the name it was found by. A bind that would show a whole
    hidden folder or an ancestor of the home is skipped, whatever derived it."""
    homes = [os.path.realpath(h) for h in _home_dirs()]
    keep, skipped, links = {}, [], {}
    for p, why in binds:
        try:
            r = os.path.realpath(p)
            a = os.path.abspath(p)
        except (OSError, ValueError):
            continue
        if not os.path.exists(r):
            continue
        # the real place, and the name a path was found by when a symbolic link on the way leads elsewhere (that name
        # lies in a hidden folder, which holds no link, so the target is bound there too)
        for dest in dict.fromkeys([r, a]):
            if not any(_within(dest, h) for h in hidden):
                continue
            if dest in hidden or any(_within(h, dest) for h in homes):
                skipped.append((dest, why))
                continue
            keep.setdefault(dest, why)
            if dest != r:
                links[dest] = r
    order = sorted(keep, key=lambda p: (p.count(os.sep), p))
    plan = []
    for p in order:
        if any(_within(p, q) for q, _w in plan) or any(_within(p, w) for w in writable):
            continue
        plan.append((p, keep[p] if p not in links else f"{keep[p]} (a link to {links[p]})"))
    return plan, skipped, links


# ── THE ENVIRONMENT ───────────────────────────────────────────────────────────────────────────────────────────────
_ENV_EXACT = {"PATH", "LANG", "LANGUAGE", "TZ", "USER", "LOGNAME", "SHELL", "TERM", "LD_LIBRARY_PATH",
              "PYTHONPATH", "PYTHONUNBUFFERED", "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "PYTHONIOENCODING",
              "PYTHONWARNINGS", "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CMAKE_PREFIX_PATH",
              "PKG_CONFIG_PATH", "CPATH", "LIBRARY_PATH", "CC", "CXX", "FC", "CFLAGS", "CXXFLAGS", "LDFLAGS",
              "MPLBACKEND", "CUDA_VISIBLE_DEVICES", "Python3_ROOT_DIR"}
# The process's own home, in the sandbox's private /tmp: the user's home is read-only and empty in there, and the
# caches a backend writes (a JIT compiler's, matplotlib's) go here and end with the sandbox.
SANDBOX_HOME = "/tmp/home"
_SANDBOX_DIRS = {"HOME": SANDBOX_HOME, "TMPDIR": "/tmp", "XDG_CACHE_HOME": SANDBOX_HOME + "/.cache",
                 "XDG_CONFIG_HOME": SANDBOX_HOME + "/.config", "XDG_DATA_HOME": SANDBOX_HOME + "/.local/share",
                 "XDG_STATE_HOME": SANDBOX_HOME + "/.local/state",
                 # a process inside knows it is confined (the participant library then starts 4C -p as it is)
                 "OPENPASO_IN_SANDBOX": "1"}
_ENV_PREFIXES = ("LC_", "OMP_", "OMPI_", "PMIX_", "PRTE_", "HYDRA_", "MPICH_", "I_MPI_", "UCX_", "OPENBLAS_", "MKL_",
                 "NUMEXPR_", "FENICS_", "DOLFINX_", "DUNE_", "FOURC_", "FEBIO_", "DEALII_", "DEAL_II_", "KRATOS_",
                 "SPARTA_", "NGSOLVE_", "NETGEN_", "SKFEM_", "PETSC_", "SLEPC_", "PRECICE_", "OPENPASO_")
_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|API.?KEY|PRIVATE|AUTH|COOKIE|_KEY$|^KEY", re.I)


def _allowed(name: str) -> bool:
    return (name in _ENV_EXACT or name.startswith(_ENV_PREFIXES)) and not _SECRET_NAME.search(name)


def sandbox_env(env=None) -> dict:
    """The environment of a sandboxed process: the server's variables the allowlist names, plus every variable the
    caller sets or changes itself (`env` is the caller's full environment, as it would have passed it to subprocess;
    a variable whose value differs from the server's, or that the server lacks, is the backend's or the
    participant's own). A variable the caller removed stays removed. HOME, TMPDIR and the XDG folders are the
    sandbox's own (SANDBOX_HOME)."""
    base = os.environ
    src = dict(base) if env is None else dict(env)
    out = {}
    for k, v in src.items():
        if not isinstance(k, str) or not isinstance(v, str):
            continue
        own = env is not None and base.get(k) != v
        if own or _allowed(k):
            out[k] = v
    for k in ("TEMP", "TMP", "XDG_RUNTIME_DIR"):
        out.pop(k, None)
    out.update(_SANDBOX_DIRS)
    return out


# ── THE REPORT EACH RESULT CARRIES ────────────────────────────────────────────────────────────────────────────────
_CALL_NOTES: contextvars.ContextVar = contextvars.ContextVar("openpaso_sandbox_notes", default=None)


@dataclass
class Note:
    """How one process ran: sandboxed (with its writable folders and read-only binds) or without a sandbox."""
    sandboxed: bool
    purpose: str = ""
    writable: list = field(default_factory=list)
    binds: list = field(default_factory=list)          # [(path, why)]


def _record(note: Note) -> None:
    notes = _CALL_NOTES.get()
    if notes is not None:
        notes.append(note)
    if note.sandboxed:
        logger.info("sandboxed %s: writable %s; %d read-only binds", note.purpose or "process",
                    ", ".join(note.writable), len(note.binds))
    else:
        logger.warning("%s %s", note.purpose or "process", UNSANDBOXED)


def report(notes) -> dict:
    """One summary of the processes a tool call started: {"sandbox": ..., "writable": [...], "read_only_binds":
    [{"path", "why"}], "network": ...} or the unsandboxed notice."""
    if not notes:
        return {}
    if any(not n.sandboxed for n in notes):
        return {"sandbox": "off", "notice": UNSANDBOXED}
    writable, binds = [], {}
    for n in notes:
        writable += [w for w in n.writable if w not in writable]
        for p, why in n.binds:
            binds.setdefault(p, why)
    return {"sandbox": "bubblewrap", "processes": len(notes), "network": "none (loopback only)",
            "filesystem": "read-only except the writable folders; home, /tmp and /run hidden",
            "writable": writable, "read_only_binds": [{"path": p, "why": w} for p, w in binds.items()]}


def _with_report(result, notes):
    rep = report(notes)
    if not rep or not isinstance(result, str):
        return result
    s = result.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(result)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            obj["sandbox"] = rep
            return json.dumps(obj, indent=2 if "\n" in result else None, ensure_ascii=result.isascii())
    if rep.get("sandbox") == "off":
        line = "SANDBOX: the processes of this call " + UNSANDBOXED + "."
    else:
        line = ("SANDBOX: " + str(rep["processes"]) + " process(es) ran under bubblewrap: no network, filesystem "
                "read-only, home, /tmp and /run hidden. Writable: " + "; ".join(rep["writable"])
                + ". Read-only binds from the hidden folders: "
                + "; ".join(f"{b['path']} ({b['why']})" for b in rep["read_only_binds"]) + ".")
    return result.rstrip("\n") + "\n\n" + line


def _confirmed_var():
    """The flag of core.run_confirmation: a person's yes holds for one tool call, never the next."""
    from core.run_confirmation import _CONFIRMED
    return _CONFIRMED


def report_in_result(fn):
    """`fn` (a tool's body, sync or async) whose string result carries the report of the processes it started: a JSON
    object gains a "sandbox" key, a text a closing SANDBOX line. A call that started no process returns unchanged.
    The call is also the scope of a person's confirmation (core.run_confirmation)."""
    import inspect
    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def body(*args, **kwargs):
            notes = []
            token, asked = _CALL_NOTES.set(notes), _confirmed_var().set(False)
            try:
                return _with_report(await fn(*args, **kwargs), notes)
            finally:
                _CALL_NOTES.reset(token)
                _confirmed_var().reset(asked)
    else:
        @functools.wraps(fn)
        def body(*args, **kwargs):
            notes = []
            token, asked = _CALL_NOTES.set(notes), _confirmed_var().set(False)
            try:
                return _with_report(fn(*args, **kwargs), notes)
            finally:
                _CALL_NOTES.reset(token)
                _confirmed_var().reset(asked)
    body.__openpaso_sandbox_report__ = True
    return body


def report_tool_results(mcp) -> int:
    """Put report_in_result around every tool registered with `mcp` (FastMCP's registry); how many it wrapped."""
    n = 0
    for tool in mcp._tool_manager._tools.values():
        if getattr(tool.fn, "__openpaso_sandbox_report__", False):
            continue
        tool.fn = report_in_result(tool.fn)
        n += 1
    return n


# ── THE COMMAND ───────────────────────────────────────────────────────────────────────────────────────────────────
@dataclass
class Plan:
    argv: list
    env: dict
    note: Note


def plan(cmd, *, work_dir, solvers=(), writable=(), env=None, purpose: str = "") -> Plan:
    """The command line and environment that run `cmd` in the sandbox, or `cmd` unchanged when the operator turned
    the sandbox off. Raises SandboxRefused where no sandbox can run. `work_dir` (the job's folder, also the working
    directory) and `writable` (a build folder) are the only writable places; `solvers` names the backends whose
    discovered paths are bound read-only."""
    cmd = [str(c) for c in cmd]
    if not cmd:
        raise ValueError("empty command")
    if sandbox_off():
        return Plan(cmd, dict(os.environ) if env is None else dict(env), Note(False, purpose))
    exe, why = _bwrap_ready()
    if not exe:
        raise SandboxRefused("openPASO runs model-written code and solver inputs only inside its sandbox, and refused "
                             "this run: " + why)
    if work_dir is None:
        raise SandboxRefused("openPASO starts a process for the model only in a work folder of its own")
    hidden = _hidden_roots()
    homes = [os.path.realpath(h) for h in _home_dirs()]
    wd = os.path.realpath(str(work_dir))
    rw = [wd] + [os.path.realpath(str(w)) for w in writable if w]
    for w in rw:
        if w == "/" or w in hidden or any(_within(h, w) for h in homes) or not os.path.isdir(w):
            raise SandboxRefused(f"openPASO does not make {w} writable for a process: a work folder is one job's own "
                                 f"folder under the output root")
    rw = list(dict.fromkeys(rw))
    ro, _skipped, links = _bind_plan(_derived_binds(solvers), hidden, rw)
    run_env = sandbox_env(env)
    first = cmd[0]
    if os.sep not in first:                                    # resolved as the server resolves it
        found = shutil.which(first, path=run_env.get("PATH"))
        if found:
            cmd[0] = found
    # THE HIDDEN FOLDERS ARE EMPTY AND READ-ONLY: each gets a tmpfs, the binds go in, then the tmpfs is remounted
    # read-only, so a write anywhere outside the writable folders fails (it does not merely vanish). The two shared
    # temporary folders stay writable, private to this sandbox and gone when it ends: compilers and MPI need a /tmp.
    # The user's home is covered on its own even where it lies in one of those, and the process gets a private HOME
    # in its own /tmp (SANDBOX_HOME).
    scratch = {os.path.realpath(t) for t in ("/tmp", "/var/tmp")}
    tmpfs = list(hidden)
    for h in homes:
        if any(_within(h, s) for s in scratch) and h not in tmpfs and os.path.isdir(h):
            tmpfs.append(h)
    argv = [exe, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc"]
    for h in tmpfs:
        argv += ["--tmpfs", h]
    argv += ["--dir", SANDBOX_HOME]
    for p, _why in ro:
        argv += ["--ro-bind", links.get(p, p), p]
    for w in rw:
        argv += ["--bind", w, w]
    for h in tmpfs:
        if h not in scratch:
            argv += ["--remount-ro", h]
    argv += ["--chdir", wd, "--unshare-all", "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--", *cmd]
    return Plan(argv, run_env, Note(True, purpose, rw, ro))


def run(cmd, *, work_dir=None, solvers=(), writable=(), purpose: str = "", **kw) -> subprocess.CompletedProcess:
    """subprocess.run(cmd, **kw) in the sandbox (plan). `cwd` defaults to `work_dir` and `work_dir` to `cwd`."""
    work_dir = work_dir if work_dir is not None else kw.get("cwd")
    p = plan(cmd, work_dir=work_dir, solvers=solvers, writable=writable, env=kw.pop("env", None), purpose=purpose)
    kw.setdefault("cwd", str(work_dir) if work_dir is not None else None)
    _record(p.note)
    return subprocess.run(p.argv, env=p.env, **kw)


def popen(cmd, *, work_dir=None, solvers=(), writable=(), purpose: str = "", **kw) -> subprocess.Popen:
    """subprocess.Popen(cmd, **kw) in the sandbox (plan)."""
    work_dir = work_dir if work_dir is not None else kw.get("cwd")
    p = plan(cmd, work_dir=work_dir, solvers=solvers, writable=writable, env=kw.pop("env", None), purpose=purpose)
    kw.setdefault("cwd", str(work_dir) if work_dir is not None else None)
    _record(p.note)
    return subprocess.Popen(p.argv, env=p.env, **kw)


async def create_subprocess_exec(*cmd, work_dir=None, solvers=(), writable=(), purpose: str = "", **kw):
    """asyncio.create_subprocess_exec(*cmd, **kw) in the sandbox (plan)."""
    work_dir = work_dir if work_dir is not None else kw.get("cwd")
    p = plan(list(cmd), work_dir=work_dir, solvers=solvers, writable=writable, env=kw.pop("env", None),
             purpose=purpose)
    kw.setdefault("cwd", str(work_dir) if work_dir is not None else None)
    _record(p.note)
    return await asyncio.create_subprocess_exec(*p.argv, env=p.env, **kw)
