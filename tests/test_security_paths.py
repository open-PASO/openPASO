"""SECURITY RULE 3: every path a tool takes from the model lies under the roots that tool may use (core.path_rules).

Writes go under the output roots only; reads come from the output roots, openPASO's own data and the solver trees it
knows. Each test hands a tool a path outside them -- the planted secret in a fake HOME, a file there to write, a job
name that climbs out -- and checks that the tool refuses with the reason and that nothing was read or written.
Before the rule, the home directory was a root for writes and reads were not confined at all.
"""
from __future__ import annotations

import json
import shutil
import sys

import pytest

from tests._security_env import SECRET, available, call, setup

OUTSIDE = "outside the folders this tool may"


def _skfem():
    if not available("skfem"):
        pytest.skip("scikit-fem is not installed")
    if not shutil.which("bwrap"):
        pytest.skip("the run tools need bubblewrap")


def _generator_backend() -> str:
    for s in ("fourc", "febio", "sparta", "dealii", "kratos"):
        if available(s):
            return s
    pytest.skip("no backend run_with_generator drives is installed")


@pytest.mark.parametrize("kind", ["dotdot", "absolute", "symlink"])
@pytest.mark.parametrize("tool", ["run_simulation", "run_with_generator"])
def test_job_name_cannot_leave_the_output_root(monkeypatch, tmp_path, tool, kind):
    env = setup(monkeypatch, tmp_path)
    if kind == "dotdot":
        name, landed = "../escaped_dotdot", tmp_path / "escaped_dotdot"
    elif kind == "absolute":                 # an absolute path outside the root (the before-run never writes /tmp)
        name, landed = str(env.elsewhere / "escaped_abs"), env.elsewhere / "escaped_abs"
    else:
        (env.out / "link").symlink_to(env.elsewhere, target_is_directory=True)
        name, landed = "link/escaped_link", env.elsewhere / "escaped_link"
    if tool == "run_simulation":
        _skfem()
        reply = call(tool, solver="skfem", input_content="open('x.txt', 'w').write('x')\n", job_name=name)
    else:
        reply = call(tool, solver=_generator_backend(), generator_script="open('x.txt', 'w').write('x')\n",
                     job_name=name)
    assert not landed.exists(), f"{tool} wrote outside the output root: {landed}"
    assert "refused" in reply and "output root" in reply, reply[:400]


@pytest.mark.parametrize("tool", ["run_simulation", "run_with_generator"])
def test_job_name_tmp_is_refused(monkeypatch, tmp_path, tool):
    """job_name '/tmp/x', checked on the code with the rule only: before it, the call would write into /tmp."""
    pytest.importorskip("core.path_rules")
    setup(monkeypatch, tmp_path)
    if tool == "run_simulation":
        _skfem()
        reply = call(tool, solver="skfem", input_content="print(1)\n", job_name="/tmp/x")
    else:
        reply = call(tool, solver=_generator_backend(), generator_script="print(1)\n", job_name="/tmp/x")
    assert "refused" in reply and "absolute path" in reply, reply[:400]


def test_read_solver_test_file_stays_in_its_tree(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    (env.home / "tests" / "input_files").mkdir(parents=True)
    from mcp.server.fastmcp import FastMCP
    import tools.examples_search as ES
    monkeypatch.setattr(ES, "FOURC_ROOT", env.home)
    app = FastMCP("t")
    ES.register_example_tools(app)
    fn = app._tool_manager._tools["read_solver_test_file"].fn
    reply = fn(solver="fourc", filepath="../../.ssh/id_rsa")
    assert SECRET not in reply
    assert OUTSIDE in reply, reply[:300]


def test_write_fourc_deck_cannot_write_the_home(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    for target in (env.home / ".bashrc", env.home / "evil.4C.yaml"):
        reply = call("write_fourc_deck", path=str(target), sections=json.dumps({"TITLE": ["x"]}))
        assert not target.exists(), f"write_fourc_deck wrote {target}"
        assert OUTSIDE in reply, reply[:300]


def test_fill_hole_cannot_touch_the_home(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    target = env.home / "participant_A.py"
    target.write_text("print('a file in the home')\n")
    reply = call("fill_hole", path=str(target), hole=1, code="import os\n")
    assert target.read_text() == "print('a file in the home')\n"
    assert OUTSIDE in reply, reply[:300]


def test_prepare_coupling_cannot_write_the_home(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    side = env.home / "side_A"
    reply = call("prepare_coupling", sides=json.dumps([{"name": "A", "solver": "fenics", "role": "dirichlet",
                                                         "work_dir": str(side)}]))
    assert not any(side.rglob("*")) if side.exists() else True, "prepare_coupling wrote into the home"
    assert OUTSIDE in reply, reply[:400]


@pytest.mark.parametrize("tool,args", [
    ("check_input", lambda env: {"solver": "skfem", "input_path": str(env.secret_file)}),
    ("audit_results", lambda env: {"work_dir": str(env.home)}),
    ("transfer_field", lambda env: {"source_vtu": str(env.secret_file), "field_name": "u", "interface_coord": 0.5}),
    ("session_insights", lambda env: {"action": "ingest", "path": str(env.secret_file)}),
    ("visualize", lambda env: {"work_dir": str(env.home)}),
    ("probe_field", lambda env: {"source": str(env.secret_file), "points": "[[0.5, 0.5]]",
                                 "output": str(env.out / "p.csv"), "columns": "u", "coords": "x,y"}),
    ("run_simulation", lambda env: {"solver": "skfem", "input_path": str(env.secret_file)}),
])
def test_reads_outside_the_roots_are_refused(monkeypatch, tmp_path, tool, args):
    env = setup(monkeypatch, tmp_path)
    reply = call(tool, **args(env))
    assert SECRET not in reply
    assert OUTSIDE in reply, f"{tool}: {reply[:400]}"


def test_generate_mesh_cannot_write_the_home(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    reply = call("generate_mesh", geometry="l_domain", mesh_size=0.5, output_dir=str(env.home / "meshes"))
    assert not (env.home / "meshes").exists() or not any((env.home / "meshes").iterdir())
    assert OUTSIDE in reply, reply[:300]


def test_couple_refuses_a_participant_folder_outside_the_roots(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    parts = []
    for name in ("A", "B"):
        wd = env.home / f"side_{name}"
        wd.mkdir()
        (wd / "config.json").write_text(json.dumps({"coupling_tol": 1e-8}))
        (wd / "run.py").write_text("open('ran.txt', 'w').write('ran')\n")
        parts.append({"name": name, "command": [sys.executable, "run.py"], "work_dir": str(wd),
                      "imports_from": ["B" if name == "A" else "A"]})
    reply = call("couple", participants=json.dumps(parts), max_iter=2, probe=False)
    assert not (env.home / "side_A" / "ran.txt").exists(), "a participant ran in a folder outside the roots"
    assert OUTSIDE in reply, reply[:400]


def test_developer_files_stays_in_the_backends_folder(monkeypatch, tmp_path):
    setup(monkeypatch, tmp_path)
    reply = call("developer", action="files", solver="../../..", keyword="*.md")
    assert "is not a backend of openPASO's" in reply, reply[:300]
