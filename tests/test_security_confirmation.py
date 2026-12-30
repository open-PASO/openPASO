"""SECURITY RULE 5: with OPENPASO_CONFIRM_RUNS=1 a person confirms each run of model code (core.run_confirmation).

The question goes through MCP elicitation. A client that cannot ask is refused, a person who accepts lets the run go
ahead, a person who declines stops it. The switch is read when the server starts; the tests set the value it read.
"""
from __future__ import annotations

import asyncio
import shutil

import pytest

from tests._security_env import available, mcp, setup


class _Session:
    def __init__(self, can_ask):
        self.can_ask = can_ask

    def check_client_capability(self, _caps):
        return self.can_ask


class _Ctx:
    """A request context as FastMCP hands a tool one: a session that may offer elicitation, and elicit()."""

    def __init__(self, can_ask=True, answer=None):
        self.session = _Session(can_ask)
        self.answer = answer
        self.asked = []

    async def elicit(self, message, schema):
        self.asked.append(message)
        return self.answer(schema)

    # what _run_with_progress uses, if a tool reports progress
    async def report_progress(self, *a, **k):
        return None

    async def info(self, *a, **k):
        return None


def _accept(schema):
    from mcp.server.elicitation import AcceptedElicitation
    return AcceptedElicitation(data=schema(run=True))


def _decline(_schema):
    from mcp.server.elicitation import DeclinedElicitation
    return DeclinedElicitation()


def _run(env, ctx, job):
    fn = mcp()._tool_manager._tools["run_simulation"].fn
    return asyncio.run(fn(solver="skfem", input_content="open('ran.txt', 'w').write('ran')\n", job_name=job,
                          ctx=ctx))


@pytest.fixture
def confirm(monkeypatch, tmp_path):
    env = setup(monkeypatch, tmp_path)
    if not available("skfem"):
        pytest.skip("scikit-fem is not installed")
    if not shutil.which("bwrap"):
        pytest.skip("the run tools need bubblewrap")
    try:
        from core import run_confirmation
        monkeypatch.setattr(run_confirmation, "_AT_START", True)
    except ImportError:                                    # the code before the rule: nothing to switch on
        monkeypatch.setenv("OPENPASO_CONFIRM_RUNS", "1")
    return env


def test_a_client_without_elicitation_is_refused(confirm):
    reply = _run(confirm, _Ctx(can_ask=False), "no_elicitation")
    assert not (confirm.out / "no_elicitation" / "ran.txt").exists(), "the run went ahead unconfirmed"
    assert "OPENPASO_CONFIRM_RUNS" in reply and "cannot ask" in reply, reply[:400]


def test_an_accepting_person_lets_the_run_go_ahead(confirm):
    ctx = _Ctx(can_ask=True, answer=_accept)
    _run(confirm, ctx, "accepted")
    assert ctx.asked and "open('ran.txt'" in ctx.asked[0], "the question must show what will run"
    assert (confirm.out / "accepted" / "ran.txt").is_file()


def test_a_declining_person_stops_the_run(confirm):
    ctx = _Ctx(can_ask=True, answer=_decline)
    reply = _run(confirm, ctx, "declined")
    assert ctx.asked, "the person was never asked"
    assert not (confirm.out / "declined" / "ran.txt").exists(), "the run went ahead although the person declined"
    assert "declined" in reply, reply[:400]
