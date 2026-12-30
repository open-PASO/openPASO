"""Rules 1 and 2 as structure: no process starts and no text is evaluated anywhere in src/ but where it is named here.

A process openPASO starts for the model goes through core.sandbox; the sites below start processes with fixed content
of openPASO's own on paths openPASO discovered (they find the paths the sandbox's binds are derived from, or need the
network to fetch from the fixed catalogue), and each is named with its reason. An expression is read by
core.safe_expr; no eval, exec, sympify, parse_expr or lambdify call is left, except the one in the participant
library, which runs inside a sandboxed participant and never in the server. A new site fails this test until it is
routed or named here with its reason.
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
PROC_ATTRS = {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput", "system", "popen",
              "create_subprocess_exec", "create_subprocess_shell", "execv", "execvp", "execve", "spawnv", "spawnl"}
PROC_BASES = {"subprocess", "_sp", "sp", "asyncio", "_aio", "os", "_os"}

# (file, function): why it may start a process outside the sandbox
FIXED_CONTENT_SITES = {
    ("core/sandbox.py", "_bwrap_ready"): "bwrap itself, once, to learn whether it can build its namespaces",
    ("core/sandbox.py", "_interpreter_paths"): "a discovered interpreter reports its own prefix and import path",
    ("core/sandbox.py", "run"): "the executor",
    ("core/sandbox.py", "popen"): "the executor",
    ("core/sandbox.py", "create_subprocess_exec"): "the executor",
    ("backends/dealii/backend.py", "_find_dealii"): "discovery probe",
    ("backends/dealii/backend.py", "_check_via_compile"): "availability probe on a fixed program",
    ("backends/dune/backend.py", "_find_dune_python"): "discovery probe",
    ("backends/dune/backend.py", "_interpreter_prefix"): "discovery probe",
    ("backends/febio/backend.py", "_identifies_as_febio"): "discovery probe",
    ("backends/febio/backend.py", "get_version"): "version probe",
    ("backends/fenics/backend.py", "_installed_dolfinx_version"): "version probe",
    ("backends/fenics/backend.py", "_find_fenics_python"): "discovery probe",
    ("backends/fenics/backend.py", "check_availability"): "availability probe",
    ("backends/fenics/backend.py", "get_version"): "version probe",
    ("backends/fourc/backend.py", "_identifies_as_fourc"): "discovery probe",
    ("backends/fourc/backend.py", "get_version"): "version probe",
    ("backends/kratos/backend.py", "_find_kratos_python"): "discovery probe",
    ("backends/kratos/backend.py", "check_availability"): "availability probe",
    ("backends/ngsolve/backend.py", "_find_ngsolve_python"): "discovery probe",
    ("backends/ngsolve/backend.py", "check_availability"): "availability probe",
    ("backends/skfem/backend.py", "check_availability"): "availability probe",
    ("backends/sparta/backend.py", "check_availability"): "availability probe",
    ("cli.py", "_probe"): "the operator's command line, not a tool",
    ("cli.py", "install"): "the operator's command line, not a tool",
    ("core/autodiscovery.py", "_probe_pip_package"): "discovery probe",
    ("core/autodiscovery.py", "_probe_conda_env"): "discovery probe",
    ("core/autodiscovery.py", "_get_git_info._git"): "git metadata of a discovered source tree",
    ("core/backend_setup.py", "execute_setup"): "pip/conda commands of the fixed setup catalogue (network)",
    ("core/field_series.py", "_git_commit"): "git rev-parse of openPASO's own repository",
    ("core/precice_config.py", "check_precice_available"): "availability probe",
    ("core/smoke_tests.py", "smoke_fourc"): "version probe of the discovered 4C binary",
    ("core/source_discovery.py", "_check_binary"): "version probe",
    ("core/source_fetch.py", "_git_clone"): "git clone of a URL of the fixed catalogue (network)",
    ("participant_lib/openpaso_fourc_deck.py", "_dump_grammar"): "4C -p: the discovered binary's grammar",
    ("tools/fourc_deck_lint.py", "grammar"): "4C -p: the discovered binary's grammar",
    ("tools/participant_lint.py", "_can_import"): "an import probe of a fixed module in a known interpreter only",
}
EVAL_NAMES = {"eval", "exec", "sympify", "parse_expr", "lambdify"}
EVAL_ALLOWED = {
    ("participant_lib/openpaso_interface.py", "expression_fn.f"):
        "the participant library's reader, run inside a sandboxed participant; the server only builds it",
}


def _calls(match):
    out = []
    for f in sorted(SRC.rglob("*.py")):
        rel = str(f.relative_to(SRC))
        tree = ast.parse(f.read_text())

        def visit(node, fn):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit(ch, f"{fn}.{ch.name}" if fn else ch.name)
                    continue
                if isinstance(ch, ast.Call) and match(ch):
                    out.append((rel, fn, ch.lineno))
                visit(ch, fn)
        visit(tree, "")
    return out


def _is_process(call):
    f = call.func
    if isinstance(f, ast.Attribute) and f.attr in PROC_ATTRS:
        base = ast.unparse(f.value)
        return base in PROC_BASES and not (f.attr == "run" and base in ("asyncio", "_aio"))
    if isinstance(f, ast.Name) and f.id == "Popen":
        return True
    # a process function handed to a thread (asyncio.to_thread(subprocess.run, ...))
    return any(isinstance(a, ast.Attribute) and a.attr in PROC_ATTRS and ast.unparse(a.value) in PROC_BASES
               for a in call.args)


def _is_eval(call):
    f = call.func
    name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
    return name in EVAL_NAMES


def test_every_process_start_is_the_sandbox_or_named():
    stray = [(rel, fn, line) for rel, fn, line in _calls(_is_process)
             if (rel, fn.split(".<")[0]) not in FIXED_CONTENT_SITES
             and (rel, fn) not in FIXED_CONTENT_SITES]
    assert not stray, "processes started outside core.sandbox: " + "; ".join(f"{r}:{n} {f}" for r, f, n in stray)


def test_no_text_is_evaluated_in_the_server():
    stray = [(rel, fn, line) for rel, fn, line in _calls(_is_eval)
             if (rel, fn) not in EVAL_ALLOWED and rel != "core/safe_expr.py"]
    assert not stray, "eval-like calls left: " + "; ".join(f"{r}:{n} {f}" for r, f, n in stray)
