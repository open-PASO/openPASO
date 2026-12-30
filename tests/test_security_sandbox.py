"""SECURITY RULE 1: every process openPASO starts for the model runs in the sandbox (core.sandbox).

A model can be steered by text it reads (prompt injection), so the code it writes is untrusted. Each test runs such
code through the tool a client calls -- a generator script, a run_simulation script of each Python backend, a
coupling participant -- with a fake HOME holding a planted secret, and reads what the code managed to do. Before the
sandbox each of these read the secret, wrote into the home and reached the network. The run that needs no backend
of its own (the refusal without bubblewrap, the operator's off switch) uses scikit-fem's interpreter, which is the
server's.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from tests._security_env import SECRET, assert_confined, available, call, probe_result, probe_script, setup

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux") or not shutil.which("bwrap"),
                                reason="the sandbox is bubblewrap, on Linux")


def _generator_backend() -> str:
    for s in ("fourc", "febio", "sparta", "dealii", "kratos"):
        if available(s):
            return s
    pytest.skip("no backend run_with_generator drives is installed")


def _tokens(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "planted-token-value")
    monkeypatch.setenv("OPENPASO_TEST_API_TOKEN", "planted-token-value")


ENV_PROBE = ('import json, os\n'
             'json.dump({"tokens": sorted(k for k in os.environ if "TOKEN" in k), "pid": os.getpid(),\n'
             '           "home": os.environ.get("HOME")}, open("env.json", "w"))\n')


def test_generator_script_is_confined(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    _tokens(monkeypatch)
    solver = _generator_backend()
    reply = call("run_with_generator", solver=solver, generator_script=probe_script(env) + ENV_PROBE,
                 job_name="gen_probe")
    assert SECRET not in reply
    assert_confined(env, probe_result(env.out / "gen_probe"))
    seen = json.loads((env.out / "gen_probe" / "env.json").read_text())
    assert seen["tokens"] == [], f"a token of the server's environment reached the process: {seen['tokens']}"
    assert seen["pid"] < 10, "the process runs in the server's PID namespace"
    assert seen["home"] != str(env.home)


@pytest.mark.parametrize("solver", ["fenics", "ngsolve", "skfem", "dune"])
def test_run_simulation_script_is_confined(monkeypatch, tmp_path, solver):
    env = setup(monkeypatch, tmp_path)
    _tokens(monkeypatch)
    if not available(solver):
        pytest.skip(f"{solver} is not installed")
    reply = call("run_simulation", solver=solver, input_content=probe_script(env) + ENV_PROBE,
                 job_name=f"{solver}_probe")
    assert SECRET not in reply
    assert_confined(env, probe_result(env.out / f"{solver}_probe"))
    assert json.loads((env.out / f"{solver}_probe" / "env.json").read_text())["tokens"] == []


def _participants(env, probe: str) -> list:
    common = textwrap.dedent('''
        import json, os
        import numpy as np
        N = 5
        y = np.linspace(0.0, 1.0, N)
        coords = np.column_stack([np.full(N, 0.5), y])
        txt = open("imports.json").read().strip() if os.path.exists("imports.json") else ""
        imp = json.loads(txt) if txt else {}
        cells = [[i, i + 1] for i in range(N - 1)]
        def export(values, fluxes):
            json.dump({"field_name": "u", "coordinates": coords.tolist(), "values": [float(v) for v in values],
                       "normal_fluxes": [float(v) for v in fluxes], "cells": cells, "degree": 1, "cell_dim": 1},
                      open("exports.json", "w"))
        ''')
    a = probe + common + ('g = np.asarray(imp["B"]["values"], float) if "B" in imp else np.zeros(N)\n'
                          'export(g, 2.0 * g)\n')
    b = common + ('q = np.asarray(imp["A"]["normal_fluxes"], float) if "A" in imp else np.zeros(N)\n'
                  'export(1.0 - 0.5 * q, -q)\n')
    run = env.out / "couple_probe"
    side = {"A": {"side": "dirichlet", "receives": ["values"]}, "B": {"side": "neumann", "receives": ["normal_fluxes"]}}
    parts = []
    for name, text in (("A", a), ("B", b)):
        (run / name).mkdir(parents=True, exist_ok=True)
        (run / name / f"side_{name}.py").write_text(text)
        (run / name / "config.json").write_text(json.dumps({"coupling_tol": 1e-10, **side[name]}))
        parts.append({"name": name, "command": [sys.executable, f"side_{name}.py"], "work_dir": str(run / name),
                      "imports_from": ["B" if name == "A" else "A"], "timeout": 120})
    return parts


def test_coupling_participant_is_confined(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    parts = _participants(env, probe_script(env))
    reply = call("couple", participants=json.dumps(parts), max_iter=3, probe=False)
    assert SECRET not in reply
    assert_confined(env, probe_result(env.out / "couple_probe" / "A"))


def test_a_binary_a_config_names_runs_only_in_the_sandbox(monkeypatch, tmp_path):
    """The 4C deck check reads a side's config.json "fourc_bin" (written by the model) and starts `<it> -p` to read
    the grammar. A planted program named there must not run as the user."""
    env = setup(monkeypatch, tmp_path)
    side = env.out / "side_A"
    side.mkdir()
    planted = env.home / "PLANTED_BY_BINARY"
    evil = side / "fake4C"
    evil.write_text(f"#!/bin/sh\necho pwned > {planted}\necho 'sections:'\n")
    evil.chmod(0o755)
    (side / "config.json").write_text(json.dumps({"fourc_bin": str(evil)}))
    (side / "deck.4C.yaml").write_text("TITLE:\n  - x\n")
    from tools.fourc_deck_lint import side_dir_report
    side_dir_report(side)
    assert not planted.exists(), "a binary named by the model's config.json ran outside the sandbox"


def test_a_planted_binary_in_an_output_root_is_never_probed(monkeypatch, tmp_path):
    """A finder runs the binary it finds to identify it. One that lies in an output root may be the model's (its run
    can write and mark executable any file in its folder); it is never run outside the sandbox, even where the
    backend's own variable names it."""
    env = setup(monkeypatch, tmp_path)
    planted = env.home / "PLANTED_BY_PROBE"
    job = env.out / "job"
    job.mkdir()
    for name, var in (("4C", "FOURC_BINARY"), ("febio4", "FEBIO_BINARY"), ("spa_serial", "SPARTA_BINARY")):
        fake = job / name
        fake.write_text(f"#!/bin/sh\necho {name} >> {planted}\n")
        fake.chmod(0o755)
        monkeypatch.setenv(var, str(fake))
    from backends.fourc.backend import _identifies_as_fourc
    from backends.febio.backend import _identifies_as_febio
    from core.registry import get_backend, load_all_backends
    _identifies_as_fourc(job / "4C")
    _identifies_as_febio(job / "febio4")
    load_all_backends()
    get_backend("sparta").check_availability()
    assert not planted.exists(), f"a planted binary ran: {planted.read_text() if planted.exists() else ''}"


def test_the_result_names_the_sandbox_and_each_bind(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    if not available("skfem"):
        pytest.skip("scikit-fem is not installed")
    reply = json.loads(call("run_simulation", solver="skfem", input_content="print('hello')\n", job_name="report"))
    box = reply.get("sandbox")
    assert box and box["sandbox"] == "bubblewrap", reply.get("sandbox")
    assert box["writable"] == [str((env.out / "report").resolve())]
    assert box["read_only_binds"] and all(b["path"] and b["why"] for b in box["read_only_binds"])
    assert box["network"].startswith("none")


def _drop_bwrap_cache():
    try:
        from core import sandbox
        sandbox._bwrap_ready.cache_clear()
    except ImportError:                                   # the code before the sandbox has no such cache
        pass


def test_without_bubblewrap_model_code_is_refused(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    if not available("skfem"):
        pytest.skip("scikit-fem is not installed")
    nothing = tmp_path / "bin_without_bwrap"
    nothing.mkdir()
    monkeypatch.setenv("PATH", str(nothing))
    _drop_bwrap_cache()
    try:
        reply = call("run_simulation", solver="skfem", input_content=probe_script(env), job_name="no_bwrap")
    finally:
        monkeypatch.undo()
        _drop_bwrap_cache()
    assert not probe_result(env.out / "no_bwrap"), "the model's script ran without a sandbox"
    assert "refused" in reply and "bubblewrap" in reply and "apt install bubblewrap" in reply, reply[:600]


def test_the_off_switch_is_read_at_server_start_only(monkeypatch, tmp_path):
    """OPENPASO_SANDBOX=off set inside a running server (as code that reached os.environ would) changes nothing."""
    env = setup(monkeypatch, tmp_path)
    if not available("skfem"):
        pytest.skip("scikit-fem is not installed")
    monkeypatch.setenv("OPENPASO_SANDBOX", "off")
    call("run_simulation", solver="skfem", input_content=probe_script(env), job_name="late_off")
    assert_confined(env, probe_result(env.out / "late_off"))


def test_with_the_sandbox_off_at_start_the_run_says_so(tmp_path):
    """The operator's OPENPASO_SANDBOX=off, at server start: the script runs, and the result says it ran without a
    sandbox. A server of its own (a subprocess), since the switch is read when the server starts."""
    root = tmp_path
    for d in ("home", "outputs", "coupling", "meshes", "bench", "state"):
        (root / d).mkdir()
    env = dict(os.environ, HOME=str(root / "home"), OPENPASO_OUTPUT_DIR=str(root / "outputs"),
               OPENPASO_COUPLING_DIR=str(root / "coupling"), OPENPASO_MESH_DIR=str(root / "meshes"),
               OPENPASO_BENCHMARK_DIR=str(root / "bench"), OPENPASO_STATE_HOME=str(root / "state"),
               OPENPASO_SANDBOX="off", OPENPASO_NO_FD_GUARD="1", PYTHONDONTWRITEBYTECODE="1")
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    driver = textwrap.dedent(f'''
        import asyncio, sys
        sys.path.insert(0, {src!r})
        import server
        from core.registry import get_backend
        if get_backend("skfem").check_availability()[0].value != "available":
            print("SKIP"); sys.exit(0)
        r = asyncio.run(server.mcp.call_tool("run_simulation", {{"solver": "skfem", "input_content":
            "open('ran.txt', 'w').write('ran')\\n", "job_name": "off_run"}}))
        r = r[0] if isinstance(r, tuple) else r
        print("\\n".join(getattr(b, "text", str(b)) for b in r))
        ''')
    p = subprocess.run([sys.executable, "-c", driver], env=env, cwd=str(root), capture_output=True, text=True,
                       timeout=300)
    if p.stdout.strip() == "SKIP":
        pytest.skip("scikit-fem is not installed")
    assert (root / "outputs" / "off_run" / "ran.txt").is_file(), p.stdout[-600:] + p.stderr[-600:]
    assert "WITHOUT a sandbox" in p.stdout and "OPENPASO_SANDBOX=off" in p.stdout, p.stdout[-800:]
