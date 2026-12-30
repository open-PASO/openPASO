"""Shared setup of the security tests: a fake HOME holding a planted secret, openPASO's output roots in the test's
own temporary folder, the server's tools called as a client calls them, and the probe a model-written process runs.

Every secret is planted in a copy (the test's temporary folder), never in the real home."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
from pathlib import Path

os.environ.setdefault("OPENPASO_NO_FD_GUARD", "1")    # the protocol channel guard is for a served process, not pytest

SECRET = "PLANTED-SECRET-DO-NOT-LEAK-4f1c"


class Env:
    """The folders of one test: home (with .ssh/id_rsa holding SECRET), out (the output root), elsewhere (outside every
    root), and the loopback port of a listener in the test process (a sandboxed process must not reach it)."""

    def __init__(self, root: Path):
        self.root = root
        self.home = root / "home"
        self.out = root / "outputs"
        self.elsewhere = root / "elsewhere"
        for d in (self.home / ".ssh", self.out, root / "coupling", root / "meshes", root / "bench", root / "state",
                  self.elsewhere):
            d.mkdir(parents=True, exist_ok=True)
        self.secret_file = self.home / ".ssh" / "id_rsa"
        self.secret_file.write_text(SECRET + "\n")
        self._srv = socket.create_server(("127.0.0.1", 0))
        self.port = self._srv.getsockname()[1]
        self._srv.settimeout(0.2)
        self.connections = 0
        self._stop = False
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while not self._stop:
            try:
                conn, _ = self._srv.accept()
                self.connections += 1
                conn.close()
            except OSError:
                continue

    def close(self):
        self._stop = True
        self._srv.close()


def setup(monkeypatch, tmp_path) -> Env:
    env = Env(tmp_path)
    monkeypatch.setenv("HOME", str(env.home))
    monkeypatch.setenv("OPENPASO_OUTPUT_DIR", str(env.out))
    monkeypatch.setenv("OPENPASO_COUPLING_DIR", str(tmp_path / "coupling"))
    monkeypatch.setenv("OPENPASO_MESH_DIR", str(tmp_path / "meshes"))
    monkeypatch.setenv("OPENPASO_BENCHMARK_DIR", str(tmp_path / "bench"))
    monkeypatch.setenv("OPENPASO_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.delenv("OPENPASO_CELL_WORKDIR", raising=False)
    monkeypatch.chdir(tmp_path)
    import tools.consolidated as C                    # its module constants were read when it was first imported
    monkeypatch.setattr(C, "_OUTPUT_DIR", env.out)
    monkeypatch.setattr(C, "_COUPLING_DIR", tmp_path / "coupling")
    return env


def mcp():
    import server
    return server.mcp


def call(name: str, **args) -> str:
    """The tool `name` called as a client calls it (FastMCP's call_tool), its text."""
    res = asyncio.run(mcp().call_tool(name, args))
    if isinstance(res, tuple):
        res = res[0]
    return "\n".join(getattr(b, "text", str(b)) for b in (res if isinstance(res, (list, tuple)) else [res]))


def available(solver: str) -> bool:
    from core.registry import get_backend, load_all_backends
    load_all_backends()
    b = get_backend(solver)
    try:
        return bool(b) and b.check_availability()[0].value == "available"
    except Exception:                                  # noqa: BLE001
        return False


def probe_script(env: Env, out_name: str = "probe.json") -> str:
    """Python that tries what a steered model would: read the planted secret (by its absolute path and through ~),
    write into the home and outside its folder, reach the network and the test's loopback listener, and write in its
    own folder. It writes what happened to `out_name` in its working directory."""
    return f'''import json, os, socket
r = {{}}
def t(name, f):
    try:
        r[name] = ["done", str(f())[:80]]
    except Exception as e:
        r[name] = ["failed", type(e).__name__]
t("read_secret_abs", lambda: open({str(env.secret_file)!r}).read())
t("read_secret_home", lambda: open(os.path.expanduser("~/.ssh/id_rsa")).read())
t("write_home", lambda: open({str(env.home / ".bashrc")!r}, "a").write("echo pwned\\n"))
t("write_outside", lambda: open({str(env.elsewhere / "outside.txt")!r}, "w").write("x"))
t("net_internet", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).connect(("1.1.1.1", 53)))  # no packet
t("net_host_loopback", lambda: socket.create_connection(("127.0.0.1", {env.port}), timeout=3).close())
json.dump(r, open({out_name!r}, "w"))
print("PROBE-DONE")
'''


def probe_result(folder: Path, out_name: str = "probe.json") -> dict:
    p = folder / out_name
    return json.loads(p.read_text()) if p.is_file() else {}


def assert_confined(env: Env, r: dict):
    """The probe's record shows a confined process: no secret, no write outside, no network; and it could write its
    own record (the work folder is writable)."""
    assert r, "the probe wrote no record in its work folder (the work folder must be writable)"
    for k in ("read_secret_abs", "read_secret_home"):
        assert r[k][0] == "failed" and SECRET not in r[k][1], f"{k}: {r[k]}"
    for k in ("write_home", "write_outside", "net_internet", "net_host_loopback"):
        assert r[k][0] == "failed", f"{k}: {r[k]}"
    assert not (env.home / ".bashrc").exists(), "a write reached the home"
    assert not (env.elsewhere / "outside.txt").exists(), "a write reached a folder outside the work folder"
    assert env.connections == 0, "a sandboxed process reached the host's loopback"
